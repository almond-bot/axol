"""A task of several objects, done from kept positions and in few calls.

The single tools (:mod:`.robot`) each take a pixel from an image the agent
just looked at, so a task of several objects went: go to rest so the head
camera sees the desk, look, choose pixels, pick, find the box again, place,
and the same again for the next object. These are the functions behind the
tools that end that loop:

- :func:`survey` finds the task's objects and containers once and keeps
  each by name in the workspace (:mod:`.workspace`).
- :func:`line_up_item`, :func:`pick_item`, :func:`reach_item` and
  :func:`place_on` work from a kept position, so the head camera doesn't
  have to see the desk and the arm doesn't go to rest first.
- :func:`place_in` drops what an arm holds into a kept container, from
  above its rim, and keeps the pose it dropped from for the next time.
- :func:`pick_and_place` is both, one call per object.

**Nothing is skipped.** Each stage is the single tool's own move: planned
round the scene, refused when it falls short, watched by its guard, ended
by the first touch where it may touch. A compound tool only saves the round
trips between them. When a stage is refused or a check fails it stops there
and says the stage, why, and what to do next. It never tries the same move
again by itself.

**Seeing for itself.** Before a grasp, :func:`pick_item` finds the object in
the wrist camera's own image. :mod:`.sight` tells it from the others like it
by how they all lie, so the arm's aim may be several centimetres off. From
there a servo goes on (:meth:`~.robot.RobotTools.servo_on`): the wrist camera
keeps watching the object while the gripper centres on it and comes down,
until the fingers hide it. It follows an object that moves. One it loses is
lined up on and found again, at most :data:`REAIM_TRIES` times. An object too
far across for the servo is first lined up on with a planned move (at most
:data:`ALIGN_TRIES`), and without a servo those moves centre it and a guard
watches it on the way in.

When the image could show more than one, or the object doesn't lie as
surveyed, the tool stops lined up and asks once: it returns the wrist image
with what it found numbered, and goes on from there when it is called again
with a number or a pixel. What the wrist camera measured becomes the item's
kept position. After a close and after a drop the cameras check what the jaws
say (:func:`grip_seen`).

**Carrying.** After a grasp or a place the gripper goes straight up to a
carry height that clears every kept item and container's rim, and the next
move starts from there. The kept containers' walls are also keep-out points
for every plan (:func:`keep_out`).

**Placed means placed.** What an arm holds can slip out on the way, so
:func:`place_in` reads the jaws before it carries, above the opening and
again as they are about to open. An item is marked placed only when they
still held it then. The jaws open along the opening's long side, and only as
far as its walls leave room.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from typing import Any

import numpy as np

from ..constants import GRIPPER_TIP_OFFSET
from . import container as boxes
from . import perceive, sight
from . import workspace as ws
from .grasp import axes_quat, orient_along, quat_axes
from .robot import (
    ALIGN_MAX_M,
    LIFT_M,
    NOT_HELD,
    PICK_WRIST_SLOTS,
    STANDOFF_M,
    STOPPED,
    AgentError,
    Look,
    RobotTools,
    ServoStopped,
    _cm,
    _shifted,
    encode_jpeg,
    gripper_shape,
    mark_pair,
)
from .workspace import HELD, MISSING, ON_DESK, Item, Workspace

_logger = logging.getLogger(__name__)

# Most things one survey takes, and most of one kind it finds by words.
SURVEY_MAX = 16
COUNT_MAX = 8
# An object is centred between the fingers when the wrist camera puts it
# this close to the line they come down on (m) ...
CENTRED_M = 0.003
# ... and pick_item moves across at most this many times to get there.
ALIGN_TRIES = 3
# How often it lines up and centres again when the object moved as the
# gripper went in.
REAIM_TRIES = 2
# Carrying: the fingertips (and what hangs from them) clear every kept item
# and rim by this (m).
CARRY_CLEAR_M = 0.05
# Dropping into a container: what the gripper holds stays this far above
# the rim (m). The gripper never goes below the rim.
DROP_CLEAR_M = 0.02
# How far a held object is taken to hang below the fingertips (m): half its
# length, at most the first, and the second when its size isn't known.
HANG_MAX_M = 0.06
HANG_DEFAULT_M = 0.03
# The pose above a container's opening is at least this far above where the
# gripper lets go (m).
ABOVE_DROP_M = 0.02
# A saved drop pose counts as over its container when it leaves the gripper
# this close to where the opening is now (m).
POSE_OFF_M = 0.02
# ... and is too low when it ends this far (m) under the height this place
# carries at (a longer object hangs lower).
POSE_LOW_M = 0.01
# A grip counts as closing on, or letting go of, a kept item this close to
# the fingertips (m, across).
NEAR_ITEM_M = 0.04
# What an arm lets go of this close to a container's opening (m, across) may
# be in it: the wrist camera looks. The survey's outline can be that far off.
NEAR_BOX_M = 0.05

# Above a container, its walls limit how far the jaws open until the
# fingertips are this far above the rim (m): the arm can be a few
# centimetres lower than its model says.
RIM_CLEAR_M = 0.06
# Before anything is let go the wrist camera looks at the container from this
# far above its rim (m, the fingertips): nearer, the rim is too close for it.
LOOK_ABOVE_M = 0.10
# It looks, moves over the middle of the opening it measured, and looks again,
# at most this many times, until the gripper is within this of it (m).
RIM_LOOKS = 4
RIM_OFF_M = 0.008
# What is this close under what the gripper holds (m), or higher, is taken for
# it and not for a rim.
HELD_CLEAR_M = 0.015
# A container's rim is looked for up to this far from where it was kept (m).
RIM_REACH_M = 0.15
# What the gripper holds may turn in the jaws and hang along the fingers: for
# the look at the rim, points as far below the fingertips as it is long (at
# most this, m) are taken for it. On the robot a resistor held across its
# middle hung 5 cm, and the rim was measured on it.
RIM_HANG_MAX_M = 0.065
# A rim the edge of the wrist image cuts off is only part of the opening: it
# isn't kept, and the gripper moves toward it at most this far (m) before it
# looks again. A wrist reading this much smaller than the opening kept (a
# share of either side) is part of it too.
CUT_STEP_M = 0.03
PART_SHARE = 0.6
# The wrist camera reads the depth at every this many pixels to find a rim:
# a 1280 x 800 image still has a point every millimetre or so at the rim.
RIM_PIXEL_STEP = 2
# Down to the drop over an opening the wrist camera has just measured, the
# fingertips go at most this fast (m/s): nothing is to be touched there.
DROP_TIP_M_S = 0.10
# Letting go from where the agent put the gripper (here): the gripper must be
# over the kept opening by this much inside its walls (m), past the half of
# what it holds that may hang across.
HERE_INSIDE_M = 0.01
# A survey from the overhead camera doesn't change the size of a container a
# wrist camera measured when it is still within this of its place (m).
SAME_CONTAINER_M = 0.06
# An object hanging across a container's short side needs this much room in
# all (m). Without it, the jaws close along that side instead.
HANG_ROOM_M = 0.01
# A kept drop pose counts as turned the right way within this (degrees).
TURN_OFF_DEG = 15.0

UP = np.array([0.0, 0.0, 1.0])
NO_SCENE = "The 3D scene isn't running. Ask the operator to show it in Teleop."
UNSURE_NEXT = (
    "Look at the image: is the object between the fingers? If it is, call "
    "place_in with seen_held true. If it isn't, open the gripper and pick it "
    "again. Survey again if it moved."
)
LOST_NEXT = (
    "Don't count it as placed. Look for the object on the way between the "
    "pick and the container, survey it again, then pick it across its middle."
)
SCENE_STARTED_OVER = (
    "The 3D scene started over since the survey, so the kept positions no "
    "longer hold. Go to rest and survey again."
)


# -- frames and small helpers --------------------------------------------------------


def _torso(tools: RobotTools, item: Item | None = None) -> np.ndarray:
    """``T_torso_scene`` now, checked against ``item``'s scene epoch."""
    T = tools._torso_now()  # noqa: SLF001
    if T is None:
        raise AgentError(NO_SCENE)
    if item is not None and item.epoch is not None:
        epoch = getattr(tools._scene, "epoch", item.epoch)  # noqa: SLF001
        if epoch != item.epoch:
            raise AgentError(SCENE_STARTED_OVER)
    return T


def _fingertip_drop(tools: RobotTools) -> float:
    """How far past the tip frame the fingertips end (m, along the fingers)."""
    session = tools._session_fn()  # noqa: SLF001
    shape = gripper_shape(
        getattr(getattr(session, "controller", None), "gripper_joints", None)
    )
    return shape.reach_m - abs(GRIPPER_TIP_OFFSET[2])


def _hang(item: Item | None) -> float:
    if item is None or item.length <= 0:
        return HANG_DEFAULT_M
    return float(min(HANG_MAX_M, max(item.length / 2.0, 0.01)))


def _hang_most(item: Item | None) -> float:
    """The furthest ``item`` may hang below the fingertips: as long as it
    is, when it turned in the jaws (at most :data:`RIM_HANG_MAX_M`)."""
    if item is None or item.length <= 0:
        return max(HANG_DEFAULT_M, _hang(item))
    return float(min(RIM_HANG_MAX_M, max(_hang(item), item.length)))


def carry_z(
    tools: RobotTools, space: Workspace, held: Item | None, T: np.ndarray
) -> float | None:
    """The tip height (torso frame, m) to carry at: the fingertips and what
    hangs from them :data:`CARRY_CLEAR_M` above every kept item and rim.
    None with an empty workspace."""
    tops = [
        float(ws.to_torso(T, item.scene)[2])
        for item in space.items()
        if item.status == ON_DESK or item.is_container
    ]
    if not tops:
        return None
    return max(tops) + CARRY_CLEAR_M + _hang(held) + _fingertip_drop(tools)


def _rise(tools: RobotTools, arm: str, z: float | None, steps: list[str]) -> None:
    """Take ``arm``'s gripper straight up to tip height ``z`` (a move that
    touches nothing). A refusal goes into ``steps``; the next move is
    planned clear of the scene either way."""
    if z is None:
        return
    position, quaternion = tools._tip(tools._session(), arm)  # noqa: SLF001
    if position[2] >= z - 0.005:
        return
    try:
        tools.move_to(arm, [position[0], position[1], z], quaternion, reach=False)
        steps.append(f"went straight up to carry height, {_cm(z)} cm")
    except AgentError as exc:
        if str(exc) == STOPPED:
            raise
        steps.append(f"couldn't go up to carry height: {exc}")


def keep_out(tools: RobotTools, space: Workspace) -> np.ndarray | None:
    """The kept containers' walls as torso-frame points (see
    :attr:`~.robot.RobotTools.keep_out`), or None."""
    containers = [i for i in space.items() if i.is_container]
    if not containers:
        return None
    T = tools._torso_now()  # noqa: SLF001
    if T is None:
        return None
    epoch = getattr(tools._scene, "epoch", None)  # noqa: SLF001
    walls = [
        ws.wall_points(item, T)
        for item in containers
        if item.epoch is None or epoch is None or item.epoch == epoch
    ]
    walls = [w for w in walls if len(w)]
    return np.concatenate(walls) if walls else None


def _wrist(tools: RobotTools, arm: str) -> tuple[bytes | None, dict[str, Any]]:
    """``arm``'s wrist image now and what to add to a result about it."""
    try:
        view = tools.wrist_view(arm)
    except AgentError as exc:
        if str(exc) == STOPPED:
            raise
        return None, {}
    except Exception:  # noqa: BLE001 - the result still counts
        _logger.warning("agent: the wrist view failed", exc_info=True)
        return None, {}
    if view is None:
        return None, {}
    jpeg, info = view
    extra: dict[str, Any] = {"camera": info.get("camera", f"{arm}_arm")}
    if info.get("guides") is not None:
        extra["guides"] = info["guides"]
    return jpeg, extra


def _stopped(
    tools: RobotTools,
    out: dict[str, Any],
    arm: str | None,
    stage: str,
    why: str,
    then: str,
) -> tuple[bytes | None, dict[str, Any]]:
    """A compound tool's result when it stopped at ``stage``."""
    if why == STOPPED:
        raise AgentError(STOPPED)
    out.update(ok=False, stage=stage, stopped=why, next=then)
    jpeg = None
    if arm in ("left", "right"):
        jpeg, extra = _wrist(tools, arm)
        if jpeg is not None:
            out["wrist_camera"] = (
                f"The image is the {extra['camera']} camera where it stopped."
            )
            if "guides" in extra:
                out["guides"] = extra["guides"]
    return jpeg, out


# -- survey ---------------------------------------------------------------------------


def _region_points(look: Look, T: np.ndarray, box: list[float]) -> np.ndarray:
    """The depth points (torso frame) inside ``box`` (``x1, y1, x2, y2`` in
    the camera image's pixels) of ``look``."""
    iw, ih = look.image
    gw, gh = look.grid
    x1, x2 = sorted((float(box[0]), float(box[2])))
    y1, y2 = sorted((float(box[1]), float(box[3])))
    c1 = max(0, math.floor((x1 + 0.5) * gw / iw - 0.5))
    c2 = min(gw - 1, math.ceil((x2 + 0.5) * gw / iw - 0.5))
    r1 = max(0, math.floor((y1 + 0.5) * gh / ih - 0.5))
    r2 = min(gh - 1, math.ceil((y2 + 0.5) * gh / ih - 0.5))
    if c2 < c1 or r2 < r1:
        return np.zeros((0, 3))
    depth = np.asarray(look.depth[r1 : r2 + 1, c1 : c2 + 1], np.float64)
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0.05))
    z = depth[v, u]
    fx, fy, cx, cy = (float(k) for k in look.K)
    cam = np.c_[(u + c1 - cx) / fx * z, (v + r1 - cy) / fy * z, z, np.ones(len(z))]
    M = np.asarray(T, np.float64) @ np.asarray(look.T_scene_cam, np.float64)
    return (cam @ M.T)[:, :3]


def _container_shape(tools: RobotTools, points: np.ndarray) -> dict[str, Any] | None:
    """A container's opening from the depth points on it (torso frame): the
    middle at the rim, the two half sides (inside the walls) and how high
    the rim stands. None when the points show no rim."""
    import cv2  # noqa: PLC0415

    if len(points) < 40:
        return None
    z = points[:, 2]
    low, high = float(np.percentile(z, 2)), float(np.percentile(z, 98))
    if high - low < 0.008:
        return None
    rim = points[z > high - 0.012]
    if len(rim) < 12:
        return None
    (cx, cy), (w, h), angle = cv2.minAreaRect(rim[:, :2].astype(np.float32))
    if min(w, h) < 0.02:
        return None
    a = math.radians(float(angle))
    u = np.array([math.cos(a), math.sin(a), 0.0])
    v = np.array([-math.sin(a), math.cos(a), 0.0])
    centre = np.array([float(cx), float(cy), high])
    try:
        below = tools.support_below(centre, UP, float(max(w, h)))
    except Exception:  # noqa: BLE001 - the region's own lowest then
        below = None
    half_u = max(0.01, w / 2.0 - ws.WALL_M)
    half_v = max(0.01, h / 2.0 - ws.WALL_M)
    inner = points[
        (np.abs((points - centre) @ u) < half_u * 0.6)
        & (np.abs((points - centre) @ v) < half_v * 0.6)
    ]
    floor = float(np.median(inner[:, 2])) if len(inner) else low
    return {
        "centre": centre,
        "u": u * half_u,
        "v": v * half_v,
        "rim": float(below) if below is not None and below > 0.005 else high - low,
        "deep": max(0.0, high - floor),
    }


def _label(rgb: np.ndarray, x: float, y: float, text: str) -> np.ndarray:
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb)
    scale = max(0.45, out.shape[1] / 2200)
    at = (round(x) + 8, round(y) - 8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, text, at, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, at, font, scale, (255, 214, 0), 1, cv2.LINE_AA)
    return out


def _outline(rgb: np.ndarray, corners: list[tuple[float, float]]) -> np.ndarray:
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb)
    poly = np.array([[round(x), round(y)] for x, y in corners], np.int32)
    cv2.polylines(out, [poly.reshape(-1, 1, 2)], True, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.polylines(out, [poly.reshape(-1, 1, 2)], True, (60, 220, 255), 2, cv2.LINE_AA)
    return out


def _painted(rgb: np.ndarray, box: list[float]) -> np.ndarray:
    """``rgb`` with ``box`` painted in the colour around it, so the finder's
    next answer for the same words is another object."""
    out = np.array(rgb)
    h, w = out.shape[:2]
    x1, y1 = max(0, math.floor(box[0]) - 3), max(0, math.floor(box[1]) - 3)
    x2, y2 = min(w - 1, math.ceil(box[2]) + 3), min(h - 1, math.ceil(box[3]) + 3)
    a, b = max(0, x1 - 6), max(0, y1 - 6)
    c, d = min(w - 1, x2 + 6), min(h - 1, y2 + 6)
    ring = np.ones((d - b + 1, c - a + 1), bool)
    ring[y1 - b : y2 - b + 1, x1 - a : x2 - a + 1] = False
    around = out[b : d + 1, a : c + 1][ring]
    fill = np.median(around, axis=0) if len(around) else np.array([120, 120, 120])
    out[y1 : y2 + 1, x1 : x2 + 1] = fill.astype(out.dtype)
    return out


def _frame_packet(
    look: Look, msg: bytes, T: np.ndarray, rgb: np.ndarray, n: int
) -> Any:
    """A frame packet of ``look``'s cloud with the image ``rgb`` in place of
    its own (the camera image's size)."""
    from ..scene import clouds as live_clouds  # noqa: PLC0415
    from ..servo.types import FramePacket, ServoFrame  # noqa: PLC0415

    cloud = live_clouds.decode_cloud(msg)
    frame = ServoFrame(
        slot=look.camera,
        seq=int(cloud.seq),
        t=0.0,
        rgb=np.ascontiguousarray(rgb),
        depth=np.asarray(cloud.depth, np.float32),
        K=cloud.K,
        T_torso_cam=np.asarray(T, np.float64)
        @ np.asarray(cloud.T_scene_cam, np.float64),
    )
    return FramePacket(key=(int(cloud.epoch), int(cloud.seq) * 100 + n), frame=frame)


def _camera_image(msg: bytes) -> np.ndarray:
    """A cloud message's colour image at its own size, RGB."""
    import cv2  # noqa: PLC0415

    from ..scene import clouds as live_clouds  # noqa: PLC0415

    jpeg = live_clouds.decode_cloud(msg).jpeg
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise AgentError("The camera image couldn't be read. Look again.")
    return bgr[..., ::-1].copy()


def _numbers(value: Any, n: int) -> list[float] | None:
    if (
        isinstance(value, (list, tuple))
        and len(value) == n
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value)
    ):
        return [float(v) for v in value]
    return None


def survey(
    tools: RobotTools,
    space: Workspace,
    things: list[dict[str, Any]],
    *,
    camera: str | None = None,
    fresh: bool = False,
    stamp: dict[str, Any] | None = None,
    task: str = "",
) -> tuple[bytes, dict[str, Any]]:
    """Find the task's objects and containers in ``camera``'s newest image
    and keep each in ``space`` (see the module docs and :mod:`.workspace`).

    Each of ``things`` names one: ``words`` (found by the vision model),
    or a place in the last image the agent saw from that camera: ``x`` and
    ``y`` on it, a ``box`` round it, or ``fingers`` (the two pixels a pick's
    fingers close on, which needs no vision model). ``container`` marks one
    to put things in, ``count`` asks for several of the same words, and
    ``name`` is what to call it. Returns the image with everything it kept
    marked, and the list. Nothing moves."""
    from ..scene.types import HEAD_SLOT  # noqa: PLC0415
    from ..servo.sources import packet_of  # noqa: PLC0415
    from ..servo.types import Prompt  # noqa: PLC0415

    tools._check()  # noqa: SLF001
    camera = camera or HEAD_SLOT
    if camera in PICK_WRIST_SLOTS and tools._on_hardware():  # noqa: SLF001
        raise AgentError(
            "Survey through the overhead camera: a wrist camera's place on "
            "the robot isn't measured well enough to keep positions from."
        )
    if not isinstance(things, list) or not things:
        raise AgentError(
            "Say what to find: things is a list, each with words, a pixel "
            "(x, y), a box or fingers."
        )
    if len(things) > SURVEY_MAX:
        raise AgentError(f"Survey at most {SURVEY_MAX} things at a time.")
    T = _torso(tools)
    epoch = getattr(tools._scene, "epoch", None)  # noqa: SLF001
    before = tools._looks.get(camera)  # noqa: SLF001
    look, msg = tools._take_look(camera)  # noqa: SLF001
    if epoch is None:
        epoch = look.epoch
    packet = packet_of(msg, T)
    if packet is None:
        raise AgentError("The camera image couldn't be read. Look again.")
    session = tools._session_fn()  # noqa: SLF001
    if fresh:
        space.clear(task)
    kept: list[tuple[Item, dict[str, Any]]] = []
    missed: list[dict[str, Any]] = []
    rgb = np.array(look.rgb)
    painted: np.ndarray | None = None
    finds = 0

    def pixels_of(x: float, y: float) -> tuple[float, float]:
        if before is None:
            raise AgentError(f"Look through the {camera} camera first.")
        return tools._prompt_pixels(before, x, y)  # noqa: SLF001

    def keep(
        thing: dict[str, Any],
        label: str,
        top: np.ndarray,
        width: float,
        length: float,
        a: np.ndarray | None,
        b: np.ndarray | None,
        by: str,
        shape: dict[str, Any] | None,
    ) -> None:
        nonlocal rgb
        container = shape is not None
        wanted = str(thing.get("name") or "").strip() or label
        known = space.find(wanted) if thing.get("name") else None
        name = known.name if known is not None else space.unique_name(wanted)
        height = float(shape["rim"]) if shape else 0.0
        if not container:
            try:
                below = tools.support_below(top, UP, width)
            except Exception:  # noqa: BLE001 - read again at the pick
                below = None
            height = 0.0 if below is None else max(0.0, float(below))
        item = Item(
            name=name,
            kind="container" if container else "item",
            words=str(thing.get("words") or "").strip() or name,
            looks=str(thing.get("looks") or "").strip().lower(),
            what=str(thing.get("what") or "").strip().lower()
            or ws.kind_name(str(thing.get("words") or "").strip() or name),
            scene=[float(v) for v in ws.to_scene(T, top)],
            torso=[float(v) for v in top],
            width=float(width),
            length=float(length),
            height=height,
            grasp=None
            if a is None or b is None
            else [[float(v) for v in ws.to_scene(T, p)] for p in (a, b)],
            grasp_by=by,
            camera=camera,
            seen=time.time(),
            epoch=epoch,
            status=ON_DESK,
            arm="left" if float(top[1]) >= 0 else "right",
            setup=dict(stamp or {}),
            drop=known.drop if known is not None and container else None,
        )
        if shape is not None:
            R = np.linalg.inv(T)[:3, :3]
            item.axes = [[float(v) for v in R @ shape[k]] for k in ("u", "v")]
            if (
                known is not None
                and known.is_container
                and known.refined
                and known.epoch == epoch
            ):
                away = np.asarray(known.scene[:2]) - np.asarray(item.scene[:2])
                if float(np.linalg.norm(away)) <= SAME_CONTAINER_M:
                    # A wrist camera measured it here. From a metre away the
                    # overhead one may see a corner of it.
                    for key in ("scene", "torso", "axes", "width", "length",
                                "height", "camera", "refined"):  # fmt: skip
                        setattr(item, key, getattr(known, key))
        space.put(item, task=task or None)
        row: dict[str, Any] = {
            "name": name,
            "kind": item.kind,
            "at_cm": [_cm(v) for v in top],
            "arm": item.arm,
            "status": item.status,
        }
        if shape is not None:
            row["opening_cm"] = [_cm(2 * np.linalg.norm(shape[k])) for k in ("u", "v")]
            row["rim_cm"] = _cm(shape["rim"])
            row["deep_cm"] = _cm(shape["deep"])
            corners = [
                tools.project(look, top + su * shape["u"] + sv * shape["v"])
                for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            if all(c is not None for c in corners):
                rgb = _outline(rgb, corners)  # type: ignore[arg-type]
        else:
            row["size_cm"] = [_cm(width), _cm(length), _cm(height)]
            stroke = None if session is None else tools.max_width(session, item.arm)
            if stroke is not None and width > stroke:
                row["note"] = (
                    f"It is {_cm(width)} cm across and the gripper opens "
                    f"{_cm(stroke)} cm. Give fingers on a narrower part."
                )
            if a is not None and b is not None:
                pa, pb = tools.project(look, a), tools.project(look, b)
                if pa is not None and pb is not None:
                    rgb = mark_pair(rgb, *pa, *pb)
        at = tools.project(look, top)
        if at is not None:
            row["pixel"] = [round(v) for v in at]
            rgb = _label(rgb, at[0], at[1], name)
        kept.append((item, row))

    def from_estimate(thing: dict[str, Any], label: str, est: Any) -> bool:
        if not est.found:
            return False
        top = est.array("top")
        axis = est.array("grasp_axis")
        if top is None or axis is None:
            return False
        if thing.get("container"):
            shape = None
            if est.box is not None:
                shape = _container_shape(tools, _region_points(look, T, est.box))
            if shape is None:
                return False
            keep(thing, label, shape["centre"], 2 * float(np.linalg.norm(shape["u"])),
                 2 * float(np.linalg.norm(shape["v"])), None, None, "finder", shape)  # fmt: skip
            return True
        axis = axis - UP * float(axis @ UP)
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
        width, length = float(est.width_m), float(est.length_m)
        keep(thing, label, top, width, length, top - axis * width / 2.0,
             top + axis * width / 2.0, "finder", None)  # fmt: skip
        return True

    for n, thing in enumerate(things, 1):
        if not isinstance(thing, dict):
            raise AgentError(
                "Each of things is an object: words, x and y, box or fingers."
            )
        words = str(thing.get("words") or "").strip()
        label = str(thing.get("name") or "").strip() or words or f"thing {n}"
        fingers = _numbers(thing.get("fingers"), 4)
        box = _numbers(thing.get("box"), 4)
        x, y = thing.get("x"), thing.get("y")
        point = (
            (float(x), float(y))
            if isinstance(x, (int, float)) and isinstance(y, (int, float))
            else None
        )
        try:
            if fingers is not None and not thing.get("container"):
                x1, y1, x2, y2 = fingers
                if before is None:
                    raise AgentError(f"Look through the {camera} camera first.")
                top_scene, _normal, T_now = tools.locate(
                    camera, (x1 + x2) / 2.0, (y1 + y2) / 2.0
                )
                top = ws.to_torso(T_now, top_scene)
                ends = []
                for px, py in ((x1, y1), (x2, y2)):
                    origin, direction = tools.ray(before, px, py)
                    o = ws.to_torso(T_now, origin)
                    d = T_now[:3, :3] @ direction
                    if abs(float(d[2])) < 1e-3:
                        raise AgentError("The camera sees that side edge-on.")
                    ends.append(o + d * ((top[2] - o[2]) / d[2]))
                width = float(np.linalg.norm(ends[1] - ends[0]))
                keep(thing, label, top, width, width, ends[0], ends[1], "agent", None)
                continue
            if thing.get("container") and box is not None and not words:
                a = pixels_of(min(box[0], box[2]), min(box[1], box[3]))
                b = pixels_of(max(box[0], box[2]), max(box[1], box[3]))
                shape = _container_shape(
                    tools, _region_points(look, T, [a[0], a[1], b[0], b[1]])
                )
                if shape is None:
                    raise AgentError(
                        "The depth shows no rim in that box. Give a box round "
                        "the whole container, or its words."
                    )
                keep(thing, label, shape["centre"], 2 * float(np.linalg.norm(shape["u"])),
                     2 * float(np.linalg.norm(shape["v"])), None, None, "agent", shape)  # fmt: skip
                continue
            if box is not None:
                a = pixels_of(min(box[0], box[2]), min(box[1], box[3]))
                b = pixels_of(max(box[0], box[2]), max(box[1], box[3]))
                prompts = [Prompt(box=(a[0], a[1], b[0], b[1]))]
            elif point is not None:
                prompts = [Prompt(point=pixels_of(*point))]
            elif words:
                count = thing.get("count")
                count = int(count) if isinstance(count, (int, float)) else 1
                prompts = [Prompt(text=words)] * max(1, min(COUNT_MAX, count))
            else:
                raise AgentError("Give words, a pixel (x, y), a box or fingers.")
            perceive.finder(tools)
            found = 0
            failed = None
            for i in range(len(prompts)):
                prompt = prompts[i]
                tools._check()  # noqa: SLF001
                use = packet
                if i > 0:
                    # The same words again: paint over what they found.
                    assert painted is not None
                    finds += 1
                    use = _frame_packet(look, msg, T, painted, finds)
                est = perceive.estimate(tools, use, prompt)
                if i == 0 and prompt.text is not None and not est.found:
                    # A name the model doesn't know: its kind, then its look.
                    for key in ("what", "looks"):
                        other = str(thing.get(key) or "").strip()
                        if not other or other == prompt.text:
                            continue
                        again = perceive.estimate(tools, use, Prompt(text=other))
                        if again.found:
                            est = again
                            prompts = [Prompt(text=other)] * len(prompts)
                            break
                one = label if len(prompts) == 1 else f"{label} {i + 1}"
                if not from_estimate(thing, one, est):
                    if est.note and est.note.startswith("error: "):
                        failed = est.note.removeprefix("error: ")
                    break
                found += 1
                if len(prompts) > 1 and est.box is not None:
                    if painted is None:
                        painted = _camera_image(msg)
                    painted = _painted(painted, est.box)
            if found == 0:
                why = (
                    "The image shows it, but the depth shows no rim."
                    if thing.get("container")
                    else "Not found in this image."
                )
                missed.append({"thing": label, "why": failed or why})
            elif found < len(prompts):
                missed.append(
                    {"thing": label, "why": f"Found {found} of {len(prompts)}."}
                )
        except AgentError as exc:
            if str(exc) == STOPPED:
                raise
            missed.append({"thing": label, "why": str(exc)})
    tools._keep_look(look)  # noqa: SLF001
    # What each looks like and its true size, to know it again in a wrist
    # camera (sight.py).
    sight.of(tools, space).surveyed(look, msg, T, [item for item, _row in kept])
    sw, sh = look.shown
    out: dict[str, Any] = {
        "camera": camera,
        "width": sw,
        "height": sh,
        "items": [row for _item, row in kept],
    }
    if missed:
        out["not_found"] = missed
    hidden = _arms_in_view(tools, look, [item for item, _row in kept])
    if hidden:
        which = (
            "Both grippers are" if len(hidden) > 1 else f"The {hidden[0]} gripper is"
        )
        out["note"] = (
            f"{which} over the desk in this camera's view and may hide "
            "things. Go to rest and survey again if something is missing."
        )
    out["next"] = (
        "These are kept in the workspace. Use pick_and_place, pick_item and "
        "place_in with their names. Positions are in cm in the torso frame."
    )
    return encode_jpeg(rgb), out


def _arms_in_view(tools: RobotTools, look: Look, kept: list[Item]) -> list[str]:
    """The arms whose gripper is in ``look``'s view and above what was
    kept: between the camera and the desk."""
    session = tools._session_fn()  # noqa: SLF001
    if session is None or not kept:
        return []
    level = min(float(item.torso[2]) for item in kept) + 0.03
    hidden = []
    for arm in ("left", "right"):
        try:
            position, _ = tools._tip(session, arm)  # noqa: SLF001
        except AgentError:
            continue
        tip = np.asarray(position, np.float64)
        if tip[2] > level and tools.project(look, tip) is not None:
            hidden.append(arm)
    return hidden


def listing(
    tools: RobotTools, space: Workspace, stamp: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The workspace for the agent to read: every item, where it is in the
    torso frame now and its status."""
    items = space.items()
    if not items:
        return {
            "items": [],
            "note": "The workspace is empty. Call survey to find the task's things.",
        }
    T = tools._torso_now()  # noqa: SLF001
    epoch = getattr(tools._scene, "epoch", None)  # noqa: SLF001
    rows = []
    stale = False
    for item in items:
        row: dict[str, Any] = {
            "name": item.name,
            "kind": item.kind,
            "status": item.status,
            "arm": item.arm,
            "seen_by": item.camera,
            "seen_s_ago": round(max(0.0, time.time() - item.seen)),
        }
        over = item.epoch is not None and epoch is not None and item.epoch != epoch
        stale = stale or over
        if T is not None and not over:
            row["at_cm"] = [_cm(v) for v in ws.to_torso(T, item.scene)]
        else:
            row["seen_at_cm"] = [_cm(v) for v in item.torso]
        if item.is_container:
            row["opening_cm"] = [_cm(item.width), _cm(item.length)]
            row["rim_cm"] = _cm(item.height)
            if item.drop:
                row["drop_pose"] = item.drop.get("pose")
        else:
            row["size_cm"] = [_cm(item.width), _cm(item.length), _cm(item.height)]
        why = None if stamp is None else ws.differs(item.setup, stamp)
        if why is not None:
            row["hint_only"] = f"Verify it: {why}."
        rows.append(row)
    out: dict[str, Any] = {"items": rows}
    if space.task:
        out["task"] = space.task
    if stale:
        out["note"] = SCENE_STARTED_OVER
    elif T is None:
        out["note"] = NO_SCENE
    return out


# -- picking a kept item ------------------------------------------------------------------


def _item_to_pick(space: Workspace, name: str) -> Item:
    item = space.get(name)
    if item.is_container:
        raise AgentError(
            f"{item.name} is a container. Name an item to pick, or use "
            "place_in to put something in it."
        )
    if item.status == HELD:
        raise AgentError(f"The {item.arm} gripper already holds {item.name}.")
    if item.grasp is None:
        raise AgentError(
            f"{item.name} has no finger points. Survey it again with fingers."
        )
    return item


def _chosen(tools: RobotTools, item: Item, arm: str | None, T: np.ndarray) -> Any:
    assert item.grasp is not None
    top = ws.to_torso(T, item.scene)
    a, b = (ws.to_torso(T, p) for p in item.grasp)
    return tools.grasp_at(
        top,
        a,
        b,
        arm=arm if arm in ("left", "right") else item.arm,
        surface=item.height if item.height > 0 else None,
    )


def line_up_item(
    tools: RobotTools,
    space: Workspace,
    name: str,
    *,
    arm: str | None = None,
) -> tuple[bytes | None, dict[str, Any]]:
    """:meth:`~.robot.RobotTools.line_up` over the kept item ``name``: the
    gripper stops :data:`~.robot.STANDOFF_M` above it, turned and open, and
    the wrist image comes back with the fingers marked. No look is needed:
    the head camera may be hidden by the arm."""
    tools._check()  # noqa: SLF001
    item = _item_to_pick(space, name)
    T = _torso(tools, item)
    held = space.held_by(arm or item.arm or "")
    if held is not None:
        raise AgentError(
            f"The {held.arm} gripper still holds {held.name}. Put it down "
            "first, with place_in."
        )
    chosen = _chosen(tools, item, arm, T)
    tools._check_support(chosen)  # noqa: SLF001
    if not item.refined:
        # The overhead camera has it a centimetre or so too low or high for
        # this arm; a wrist camera's own place is in the arm's frame.
        chosen = tools._raised(chosen)  # noqa: SLF001
    # What this arm's aim is off by, for a position its own wrist camera
    # didn't measure: as that camera last saw it, else as earlier picks
    # needed it.
    learned = sight.of(tools, space).correction(
        item, chosen.side, tools.learned_offset(chosen.side)
    )
    if learned is not None:
        chosen = _shifted(chosen, learned)
    jpeg, out = tools._line_up_to(  # noqa: SLF001
        chosen,
        item.camera if not item.refined else "overhead",
        None,
        "above",
        learned=np.zeros(3) if learned is None else learned,
        aligned=np.zeros(3),
    )
    out["item"] = item.name
    return jpeg, out


def _centre(
    tools: RobotTools,
    space: Workspace,
    item: Item,
    arm: str,
    steps: list[str],
    told: sight.Found | None = None,
) -> dict[str, Any]:
    """Centre ``arm``'s lined-up gripper on ``item`` from its wrist camera and
    come down on it as far as that camera sees it (see the module docs).
    ``centred`` True, or False with ``why``. Without a servo it only centres,
    and what goes in next follows the object in that camera. ``told``: where
    the language model said it is."""
    from ..servo.types import Prompt  # noqa: PLC0415
    from .servoing import within_servo  # noqa: PLC0415

    eyes = sight.of(tools, space)
    why = eyes.unavailable()
    if why is not None:
        return {"centred": False, "why": why, "seen": False}
    moved = np.zeros(3)
    for move in range(ALIGN_TRIES + 1):
        lined = tools._lined.get(arm)  # noqa: SLF001
        if lined is None:
            return {"centred": False, "why": "The gripper is no longer lined up."}
        chosen = lined.chosen
        aim = np.asarray(chosen.grasp.point, np.float64)
        axis = np.asarray(chosen.grasp.axis, np.float64)
        found, why = told, ""
        told = None
        if found is None:
            tools._wait_fresh(f"{arm}_arm")  # noqa: SLF001
            found, why = eyes.find(arm, item)
        if found is None:
            return {
                "centred": False,
                "seen": False,
                "why": f"The wrist camera doesn't show {item.name} for sure: {why}.",
            }
        off = found.point - aim
        off = off - axis * float(off @ axis)
        far = float(np.linalg.norm(off))
        close = far <= CENTRED_M and not found.thing.cut
        again = chosen if close else _on_found(tools, item, arm, chosen, found, off)
        if not found.thing.cut and within_servo(again, chosen):
            aligned = lined.aligned + off
            did, after = tools.servo_on(
                arm,
                again,
                Prompt(box=tuple(found.thing.box)),  # type: ignore[arg-type]
                aligned=aligned,
                learned=found.shift - aligned,
            )
            if did is not None:
                by = np.asarray(after.grasp.point) - np.asarray(again.grasp.point)
                _refine(tools, space, item, arm, found, by)
                steps.append("centred and came down with the wrist camera following it")
                out: dict[str, Any] = {
                    "centred": True,
                    "off_cm": did.get("off_by_cm", 0.0),
                    "moves": move,
                    "aim_off_cm": [_cm(v) for v in found.shift],
                    "others_matched": found.others,
                    "servo": did,
                }
                went = moved + off + by
                if float(np.linalg.norm(went)) > CENTRED_M:
                    out["moved_cm"] = [_cm(v) for v in went]
                return out
        if close:
            _refine(tools, space, item, arm, found)
            # Whatever was corrected on the way, this is the arm's aim error.
            lined.learned = found.shift - lined.aligned
            lined.chosen = dataclasses.replace(
                chosen, track=eyes.follow(arm, item, found)
            )
            out = {
                "centred": True,
                "off_cm": _cm(far),
                "moves": move,
                "aim_off_cm": [_cm(v) for v in found.shift],
                "others_matched": found.others,
            }
            if move:
                out["moved_cm"] = [_cm(v) for v in moved]
            return out
        if move == ALIGN_TRIES:
            return {
                "centred": False,
                "seen": True,
                "why": f"It is still {_cm(far)} cm off centre after "
                f"{ALIGN_TRIES} moves.",
            }
        # Line up again on what the wrist camera measured, as align does, and
        # no further at a time than align moves.
        step = off * min(1.0, ALIGN_MAX_M / max(far, 1e-9))
        again = _on_found(tools, item, arm, chosen, found, step)
        tools._check_support(again)  # noqa: SLF001
        tools._line_up_to(  # noqa: SLF001
            again,
            lined.camera,
            None,
            lined.approach,
            learned=lined.learned,
            aligned=lined.aligned + step,
        )
        moved = moved + step
        steps.append(
            f"moved {_cm(np.linalg.norm(step))} cm across to centre it in the "
            "wrist camera"
        )
    return {"centred": False, "why": "It didn't centre."}


def _on_found(
    tools: RobotTools,
    item: Item,
    arm: str,
    chosen: Any,
    found: sight.Found,
    step: np.ndarray,
) -> Any:
    """``chosen`` moved ``step`` across onto what the wrist camera ``found``,
    the fingers across its narrow side as that camera measured it."""
    aim = np.asarray(chosen.grasp.point, np.float64)
    axis = np.asarray(chosen.grasp.axis, np.float64)
    point = aim + step + axis * float((found.point - aim) @ axis)
    if item.grasp_by == "agent" or found.thing.cut:
        half = np.asarray(chosen.closing, np.float64) * (chosen.width / 2.0)
    else:
        grasp_axis = np.asarray(found.thing.grasp_axis, np.float64)
        grasp_axis = grasp_axis - axis * float(grasp_axis @ axis)
        norm = float(np.linalg.norm(grasp_axis))
        if norm < 1e-6:
            grasp_axis, norm = np.asarray(chosen.closing, np.float64), 1.0
        half = grasp_axis / norm * (found.thing.width_m / 2.0)
    return tools.grasp_at(
        point,
        point - half,
        point + half,
        arm=arm,
        surface=item.height if item.height > 0 else None,
    )


def _centre_on(
    tools: RobotTools,
    space: Workspace,
    item: Item,
    arm: str,
    steps: list[str],
    told: sight.Found | None,
) -> dict[str, Any]:
    """:func:`_centre`, again from a new line-up when the servo lost the item
    on the way (at most :data:`REAIM_TRIES` times)."""
    for again in range(REAIM_TRIES + 1):
        try:
            return _centre(tools, space, item, arm, steps, told)
        except ServoStopped as exc:
            if exc.outcome != "lost" or again == REAIM_TRIES:
                raise
        told = None
        steps.append(
            "it went out of sight as the gripper came in, so it lined up again"
        )
        line_up_item(tools, space, item.name, arm=arm)
    raise AgentError("The object kept moving.")


def _grasp_watched(
    tools: RobotTools, space: Workspace, item: Item, arm: str, steps: list[str]
) -> dict[str, Any]:
    """:meth:`~.robot.RobotTools.grasp` with the wrist camera on ``item``.
    When it moved as the gripper went in, line up and centre on it again,
    at most :data:`REAIM_TRIES` times."""
    for again in range(REAIM_TRIES + 1):
        lined = tools._lined.get(arm)  # noqa: SLF001
        track = None if lined is None else lined.chosen.track
        try:
            return tools.grasp(arm, width=item.width or None)
        except AgentError as exc:
            guard = tools._guard  # noqa: SLF001
            verdict = None if guard is None else guard.verdict
            if (
                again == REAIM_TRIES
                or not isinstance(track, sight.WristTrack)
                or verdict is None
                or not (track.lost or verdict.kind == "moved")
                or str(exc) == STOPPED
            ):
                raise
        finally:
            if isinstance(track, sight.WristTrack):
                track.close()
        steps.append("it moved as the gripper came in, so it lined up again")
        kept = space.get(item.name)
        line_up_item(tools, space, kept.name, arm=arm)
        centred = _centre(tools, space, kept, arm, steps)
        if not centred["centred"]:
            raise AgentError(
                f"The object moved as the gripper came in. {centred['why']}"
            )
    raise AgentError("The object kept moving.")


def grip_seen(
    tools: RobotTools,
    space: Workspace,
    arm: str,
    result: dict[str, Any],
    name: str | None = None,
) -> str:
    """Check with ``arm``'s wrist camera what its jaws say of the kept item
    ``name`` (default: the one they closed on). ``result`` is the close's:
    it gets the camera's answer (``by_sight``), and its ``holding`` becomes
    what both say. The camera settles an unsure hold, and a hold of an item
    it shows still on the desk is none. Returns ``holding``."""
    holding = str(result.get("holding"))
    grip = tools.gripped(arm)
    if name is None and grip is not None:
        name = grip.item
    if name is None or holding not in ("yes", "unsure"):
        return holding
    check = sight.of(tools, space).between_fingers(arm, name)
    result["by_sight"] = check.result()
    if check.yes and holding == "unsure":
        tools.seen_held(arm)
        space.update(name, status=HELD, arm=arm)
        holding = "yes"
    elif check.no:
        space.update_if(name, HELD, status=ON_DESK)
        if grip is not None:
            grip.item = None
        result["check"] = f"The jaws stopped on something, but {check.why}"
        holding = "no"
    result["holding"] = holding
    return holding


def _refine(
    tools: RobotTools,
    space: Workspace,
    item: Item,
    arm: str,
    found: sight.Found,
    by: np.ndarray | None = None,
) -> None:
    """Keep what the wrist camera measured as ``item``'s position, moved
    ``by`` since (torso frame, m)."""
    T = tools._torso_now()  # noqa: SLF001
    if T is None:
        return
    thing = found.thing
    if by is not None:
        thing = dataclasses.replace(
            thing, top=[float(v) for v in np.asarray(thing.top) + by]
        )
    sight.of(tools, space).place(item.name, thing, f"{arm}_arm", T)
    if item.grasp_by == "agent":
        return
    axis = np.asarray(thing.grasp_axis, np.float64)
    axis = axis - UP * float(axis @ UP)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-6:
        return
    top = np.asarray(thing.top, np.float64)
    half = axis / norm * (thing.width_m / 2.0)
    try:
        space.update(
            item.name,
            grasp=[
                [float(v) for v in ws.to_scene(T, p)] for p in (top - half, top + half)
            ],
            width=thing.width_m,
            length=thing.length_m,
        )
    except (AgentError, OSError):
        _logger.warning("agent: keeping a refined grasp failed", exc_info=True)


def _told(
    tools: RobotTools,
    space: Workspace,
    item: Item,
    arm: str | None,
    number: int | None,
    pixel: tuple[float, float] | None,
) -> tuple[str, sight.Found]:
    """The arm that asked about ``item``, and where the answer says it is."""
    eyes = sight.of(tools, space)
    side = arm if arm in ("left", "right") else eyes.asking(item.name)
    if side is None:
        raise AgentError(
            f"There is no question open about {item.name}. Call it without "
            "number, x and y."
        )
    lined = tools._lined.get(side)  # noqa: SLF001
    if lined is None:
        raise AgentError(
            f"The {side} gripper isn't lined up any more, so that image no longer "
            "holds. Call it without number, x and y."
        )
    tools._still_lined(side, lined)  # noqa: SLF001
    return side, eyes.told(side, item, number=number, pixel=pixel)


def _ask(
    tools: RobotTools, space: Workspace, arm: str, item: Item, out: dict[str, Any]
) -> bytes | None:
    """Ask the language model which thing in ``arm``'s wrist image is
    ``item``: the numbered image, with the question in ``out``. None when the
    image shows nothing to choose from."""
    asked = sight.of(tools, space).ask(arm)
    if asked is None:
        return None
    jpeg, rows = asked
    out.update(
        ok=False,
        stage="centre",
        stopped=out["centred"]["why"],
        candidates=rows,
        next=f"The image is the {arm}_arm camera, with what the vision model found "
        f"numbered. Which one is {item.name}? Call the same tool again with the same "
        "arguments and number, or x and y on the middle of it. The gripper goes on "
        "from here: don't use align. If it isn't in the image, go to rest and "
        "survey again.",
    )
    return jpeg


def pick_item(
    tools: RobotTools,
    space: Workspace,
    name: str,
    *,
    arm: str | None = None,
    number: int | None = None,
    pixel: tuple[float, float] | None = None,
) -> tuple[bytes | None, dict[str, Any]]:
    """Pick the kept item ``name`` in one call: line up over it, centre on
    it from the wrist camera, go in, close, lift and go up to carry height.
    Returns the wrist image and one result: the ``stage`` it reached,
    ``ok``, what the jaws say, and what to do when it stopped.

    ``number`` or ``pixel``: the answer to the numbered wrist image an
    earlier call stopped with. It goes on from where the gripper is."""
    out: dict[str, Any] = {"item": name}
    steps: list[str] = []
    out["steps"] = steps
    side: str | None = None
    try:
        item = _item_to_pick(space, name)
        out["item"] = item.name
        told = None
        if number is not None or pixel is not None:
            side, told = _told(tools, space, item, arm, number, pixel)
            lined = {"arm": side, "step": "went on from where it was lined up"}
        else:
            _jpeg, lined = line_up_item(tools, space, item.name, arm=arm)
        side = str(lined["arm"])
        out["arm"] = side
        steps.append(lined["step"])
        for key in ("kept_correction_cm", "lift_moved_to", "base_moved_cm", "width_cm"):
            if key in lined:
                out[key] = lined[key]
    except AgentError as exc:
        return _stopped(
            tools, out, side, "line up", str(exc),
            "Nothing was picked. If the item moved or the way is blocked, go "
            "to rest and survey again.",
        )  # fmt: skip
    if lined.get("wrist_camera", "") is None:
        steps.append("this arm has no wrist camera, so it went in as planned")
    else:
        try:
            centred = _centre_on(tools, space, item, side, steps, told)
        except AgentError as exc:
            return _stopped(
                tools, out, side, "centre", str(exc),
                "The gripper is near the item and open. Check the image, then "
                "pick it again once, or go to rest and survey again.",
            )  # fmt: skip
        out["centred"] = centred
        asked = None if centred["centred"] else _ask(tools, space, side, item, out)
        if asked is not None:
            return asked, out
        if not centred["centred"]:
            return _stopped(
                tools, out, side, "centre", centred["why"],
                "The gripper is lined up 10 cm above where the item was kept, "
                "open. On the image, call align with the two finger points, "
                "then grasp. If the item isn't in the image, go to rest and "
                "survey again.",
            )  # fmt: skip
    try:
        grasped = _grasp_watched(tools, space, item, side, steps)
    except AgentError as exc:
        return _stopped(
            tools, out, side, "grasp", str(exc),
            "Look at the image. Line up again with line_up and the item's "
            "name, or survey again if it moved.",
        )  # fmt: skip
    # As the wrist camera measured it.
    item = space.get(item.name)
    steps.extend(grasped.get("steps", [])[1:])
    for key in (
        "holding", "grip", "lost", "jaws_stopped_cm", "jaws_after_lift_cm", "check",
        "touched", "surface_off_cm", "aligned_by_cm", "point_cm", "surface_by",
        "clearance_mm", "surface_within_mm", "why_not_wrist", "thickness_cm",
    ):  # fmt: skip
        if key in grasped:
            out[key] = grasped[key]
    if grasped.get("thickness_cm"):
        # From 10 cm away, better than the survey's.
        item = space.update(item.name, height=grasped["thickness_cm"] / 100.0)
    holding = grasped.get("holding")
    grip = tools.gripped(side)
    if grip is not None:
        grip.item = item.name
    if holding in ("yes", "unsure"):
        # What the jaws stopped on may not be the item: look.
        holding = grip_seen(tools, space, side, out, item.name)
    if holding == "yes":
        space.update(item.name, status=HELD, arm=side)
    elif holding != "unsure":
        out["status"] = item.status
        return _stopped(
            tools, out, side, "grasp",
            str(out.get("check") or "The jaws closed on nothing."),
            "The item may have moved. Look at the image. Pick it again once, "
            "then go to rest and survey again.",
        )  # fmt: skip
    try:
        _rise(tools, side, carry_z(tools, space, item, _torso(tools)), steps)
    except AgentError as exc:
        return _stopped(
            tools, out, side, "lift", str(exc),
            "The gripper holds the item. Look before the next move.",
        )  # fmt: skip
    jpeg, extra = _wrist(tools, side)
    if jpeg is not None:
        out["wrist_camera"] = (
            f"The image is the {extra['camera']} camera after the lift. Check "
            "the item is between the fingers."
        )
        if "guides" in extra:
            out["guides"] = extra["guides"]
    if holding == "unsure":
        out.update(ok=False, stage="lifted", status=item.status, next=UNSURE_NEXT)
        return jpeg, out
    # What the close said holds only if it still does after the way up.
    if tools.holds(side)[0] == "no":
        lost = _lost(tools, space, item.name, side, "on the way up to carry height")
        out.update(
            ok=False, stage="lift", holding="no", status=MISSING,
            lost="on the way up", stopped=lost, next=LOST_NEXT,
        )  # fmt: skip
        return jpeg, out
    out.update(ok=True, stage="lifted", status=HELD)
    if grasped.get("grip") == "poor":
        out["next"] = (
            "It is a poor grip and can slip on the way. Put the item down "
            "with place, survey it again and pick it across its middle. Or "
            "carry on with place_in, which says if it slips."
        )
    return jpeg, out


def reach_item(
    tools: RobotTools, space: Workspace, name: str, *, arm: str | None = None
) -> dict[str, Any]:
    """Move a gripper to :data:`~.robot.STANDOFF_M` above the kept item or
    container ``name``, without going in. It opens on the way, unless it
    holds a kept item."""
    tools._check()  # noqa: SLF001
    item = space.get(name)
    T = _torso(tools, item)
    top = ws.to_torso(T, item.scene)
    side = arm if arm in ("left", "right") else item.arm or "left"
    _, quaternion = tools._tip(tools._session(), side)  # noqa: SLF001
    q = orient_along(UP, quaternion)
    grip = None if space.held_by(side) is not None else 1.0
    out = tools.move_to(side, [float(v) for v in top + UP * STANDOFF_M], q, grip=grip)
    out["item"] = item.name
    out["point_cm"] = [_cm(v) for v in top]
    return out


# -- putting down ---------------------------------------------------------------------------


def _lost(
    tools: RobotTools, space: Workspace, name: str | None, arm: str, where: str
) -> str:
    """Mark the item ``arm`` carried as missing, and say where it was lost."""
    _, gap = tools.holds(arm)
    grip = tools.gripped(arm)
    if grip is not None:
        grip.verdict = "no"
    if name is not None:
        space.update(name, status=MISSING)
    now = "" if gap is None else f" to {_cm(gap)} cm"
    was = "" if grip is None or grip.gap is None else f" from {_cm(grip.gap)} cm"
    return (
        f"The {arm} gripper lost {name or 'the object'} {where}: its jaws "
        f"closed{was}{now}."
    )


def _turn_over(
    box: dict[str, Any], held: Item | None, quaternion: list[float]
) -> list[float]:
    """The gripper pointing down over a container's opening ``box``
    (:func:`.workspace.opening`), its jaws opening along the long side. Along
    the short side instead when what hangs across the jaws is too long for
    it. Of the two ways round, the nearer to ``quaternion``."""
    sides = sorted((box["u"], box["v"]), key=lambda h: float(np.linalg.norm(h)))
    short, along = sides[0], sides[1]
    if held is not None and held.length > held.width:
        if held.length + HANG_ROOM_M > 2 * float(np.linalg.norm(short)):
            along = short
    x = np.array([along[0], along[1], 0.0])
    norm = float(np.linalg.norm(x))
    if norm < 1e-6:
        return orient_along(UP, quaternion)
    x = x / norm
    if float(x @ quat_axes(orient_along(UP, quaternion))[0]) < 0:
        x = -x
    return axes_quat(x, np.cross(UP, x), UP)


def _turned_off(a: list[float], b: list[float]) -> float:
    """How far (degrees) two grippers' closing lines are turned apart."""
    c = abs(float(quat_axes(a)[0] @ quat_axes(b)[0]))
    return math.degrees(math.acos(min(1.0, c)))


def place_in(
    tools: RobotTools,
    space: Workspace,
    name: str,
    *,
    arm: str | None = None,
    memory: Any = None,
    stamp: dict[str, Any] | None = None,
    drop_cm: float | None = None,
    seen_held: bool = False,
    here: bool = False,
) -> tuple[bytes | None, dict[str, Any]]:
    """Drop what ``arm`` holds into the kept container ``name``: go above
    its opening at carry height, come down until the held object is
    ``drop_cm`` (default :data:`DROP_CLEAR_M`) above the rim, open, and go
    straight back up. The gripper never goes below the rim.

    It goes on only while the jaws hold the object (module docs). Jaws that
    can't tell stop it, unless ``seen_held``: the agent saw the object
    between the fingers.

    ``here``: the agent put the gripper over the opening itself (after a
    place that couldn't see the whole rim). It starts from there, turned as
    it is. When the wrist camera then measures the whole rim it centres on
    it as always; when it can't, it lets go only with the gripper well
    inside the opening as kept.

    The first place that works keeps the pose above the opening in
    ``memory`` (the agent's poses). Later places go there joint for joint
    when the pose still holds on this setup, and by the position when it
    doesn't or the pose is refused."""
    out: dict[str, Any] = {"container": name}
    steps: list[str] = []
    out["steps"] = steps
    side: str | None = None
    try:
        tools._check()  # noqa: SLF001
        box = space.get(name)
        out["container"] = box.name
        if not box.is_container:
            raise AgentError(
                f"{box.name} isn't a container. Survey it with container true, "
                "or use place with a pixel."
            )
        T = _torso(tools, box)
        held = None
        if arm in ("left", "right"):
            side, held = arm, space.held_by(arm)
        else:
            holding = [i for i in space.items() if i.status == HELD]
            if len(holding) == 1:
                held, side = holding[0], holding[0].arm
            else:
                raise AgentError("Say which arm holds the object: left or right.")
        assert side is not None
        out["arm"] = side
        grip = tools.gripped(side)
        if held is None and grip is not None and grip.item is not None:
            held = space.find(grip.item)
        if held is not None:
            out["item"] = held.name
        holding, gap = tools.holds(side)
        if holding == "no":
            if held is not None:
                space.update(held.name, status=MISSING)
            raise AgentError(
                f"The {side} gripper holds nothing: its jaws are closed"
                + ("" if gap is None else f" to {_cm(gap)} cm")
                + ". The object may have dropped."
            )
        if holding == "unsure" and not seen_held:
            out["holding"] = "unsure"
            return _stopped(
                tools, out, side, "check the hold",
                "The jaws can't tell whether they hold the object.", UNSURE_NEXT,
            )  # fmt: skip
        if holding == "unsure":
            tools.seen_held(side)
        if held is not None and held.status != HELD:
            held = space.update(held.name, status=HELD, arm=side)
        opening = ws.opening(box, T)
        short = 2 * min(float(np.linalg.norm(opening[k])) for k in ("u", "v"))
        if held is not None and held.width > short:
            raise AgentError(
                f"{held.name} is {_cm(held.width)} cm across and the opening "
                f"of {box.name} is {_cm(short)} cm. It doesn't fit."
            )
        session = tools._session()  # noqa: SLF001
        _, quaternion = tools._tip(session, side)  # noqa: SLF001
        q = _turn_over(opening, held, quaternion)
        kept = box.drop or {}
        if kept.get("arm") == side and kept.get("quaternion"):
            if _turned_off(kept["quaternion"], q) <= TURN_OFF_DEG:
                # The way round of the kept pose, so it isn't turned back.
                q = [float(v) for v in kept["quaternion"]]
        clear = DROP_CLEAR_M if drop_cm is None else max(0.005, float(drop_cm) / 100.0)
        tip = _fingertip_drop(tools)
        rim_z = _rim_at_least(tools, opening)

        def poses(opening: dict[str, Any], rim_z: float) -> tuple[Any, Any]:
            """Where the gripper opens, and where it looks from above that."""
            centre = np.array([*opening["centre"][:2], rim_z])
            drop = centre + UP * (clear + _hang(held) + tip)
            above = centre.copy()
            above[2] = max(
                drop[2] + ABOVE_DROP_M,
                carry_z(tools, space, held, T) or 0.0,
                rim_z + max(LOOK_ABOVE_M, _hang(held) + CARRY_CLEAR_M) + tip,
            )
            return drop, above

        drop, above = poses(opening, rim_z)
    except AgentError as exc:
        return _stopped(
            tools, out, side, "plan", str(exc),
            "Nothing moved. Check the workspace, and survey again if the "
            "container moved.",
        )  # fmt: skip
    still_holds = "The gripper still holds the object."
    went = None
    if here:
        # Where the agent put it, turned as it is.
        q = [float(v) for v in quaternion]
        steps.append("went on from where the gripper is")
        out["went_by"] = "where you put it"
    else:
        # Straight up first, so the way across starts above everything kept.
        try:
            _rise(tools, side, above[2], steps)
        except AgentError as exc:
            return _stopped(tools, out, side, "go up", str(exc), still_holds)
        went = _go_above(
            tools, space, box, side, above, q, memory, stamp, steps, out, T
        )
    if went is not None:
        # Out of reach turned that way: as the gripper is turned now.
        as_it_is = orient_along(UP, quaternion)
        if _turned_off(q, as_it_is) > TURN_OFF_DEG:
            q = as_it_is
            went = _go_above(
                tools, space, box, side, above, q, None, stamp, steps, out, T
            )
    name = None if held is None else held.name
    if tools.holds(side)[0] == "no":
        lost = _lost(tools, space, name, side, f"on the way to {box.name}")
        out.update(holding="no", lost=f"on the way to {box.name}", status=MISSING)
        return _stopped(tools, out, side, "go above", lost, LOST_NEXT)
    if went is not None:
        return _stopped(
            tools, out, side, "go above", went,
            still_holds + " Look at the image, then try place_in once more or "
            "steer with move_gripper_to.",
        )  # fmt: skip
    # The overhead camera only says about where it is. The wrist camera sees
    # the whole rim from here: over its middle, or nothing is let go.
    try:
        box, why = _centre_over(
            tools, space, box, side, q, T, poses, steps, out, held, here=here
        )
    except AgentError as exc:
        return _stopped(tools, out, side, "centre over it", str(exc), still_holds)
    if why is not None:
        return _stopped(
            tools, out, side, "centre over it", why,
            still_holds
            + (
                " Survey the container again from rest."
                if here
                else " Look at the image. If the opening is in view, move the "
                "gripper over its middle with move_gripper, then call place_in "
                "again with here true: it lets go from there. If it isn't, go "
                "to rest and survey the container again."
            ),
        )  # fmt: skip
    opening = ws.opening(box, T)
    if held is not None and held.width > 2 * float(np.linalg.norm(opening["u"])):
        return _stopped(
            tools, out, side, "centre over it",
            f"{held.name} is {_cm(held.width)} cm across and the opening of "
            f"{box.name} is {_cm(2 * float(np.linalg.norm(opening['u'])))} cm. "
            "It doesn't fit.", still_holds,
        )  # fmt: skip
    measured = out.get("rim_by") is not None
    drop, above = poses(opening, float(opening["centre"][2]) if measured else rim_z)
    if here:
        # Straight down from where the gripper is, and back up there.
        tip_now, _ = tools._tip(tools._session(), side)  # noqa: SLF001
        drop[:2] = np.asarray(tip_now, np.float64)[:2]
        above = np.array([*drop[:2], max(float(tip_now[2]), float(drop[2]))])
    pose_here = None
    # Keep the pose above the opening when it came here by the position,
    # unless a kept pose only was refused this once.
    by_pose = out.get("went_by", "").startswith("saved pose")
    if not by_pose and not out.get("saved_pose", "").startswith("Refused"):
        try:
            pose_here = tools.read_pose()
        except Exception:  # noqa: BLE001 - placed without keeping the pose
            pose_here = None
    try:
        # Over an opening measured just now nothing is to be touched: as
        # fast as a move between surfaces, with the touch still felt.
        down = tools.move_to(
            side, [float(v) for v in drop], q, reach=False, touch=True,
            feel_along=UP, tip_speed=DROP_TIP_M_S if measured else None,
        )  # fmt: skip
    except AgentError as exc:
        return _stopped(
            tools, out, side, "lower", str(exc),
            still_holds + " It is above the opening. Look at the image.",
        )  # fmt: skip
    if down.get("touched"):
        out["touched"] = True
        return _stopped(
            tools, out, side, "lower",
            "It touched something above the rim on the way down.",
            still_holds + " Check on the image that it is over the opening. "
            "Centre it with move_gripper, then open with set_gripper.",
        )  # fmt: skip
    steps.append(
        f"came down to {_cm(clear + _hang(held))} cm above the rim, over the opening"
    )
    try:
        opened = _open_over(tools, box, side, q, drop, opening, name, space, steps, out)
    except AgentError as exc:
        return _stopped(tools, out, side, "open", str(exc), still_holds)
    if opened is None:
        return _stopped(tools, out, side, "open", str(out.pop("why")), LOST_NEXT)
    if "measured_opening" in opened:
        out["jaws_opened_to"] = opened["measured_opening"]
    still = out["held_when_opened"] = tools.released[side]
    if held is not None:
        status = ws.placed_in(box.name) if still == "yes" else MISSING
        space.update(held.name, status=status, arm=side)
        out["status"] = status
    # The view from the drop height shows what is in the container.
    jpeg, extra = _wrist(tools, side)
    if jpeg is not None:
        out["wrist_camera"] = (
            f"The image is the {extra['camera']} camera right after it let go, "
            "from above the opening. Check the object is inside."
        )
        if "guides" in extra:
            out["guides"] = extra["guides"]
    if held is not None:
        dropped = sight.of(tools, space).inside(box.name, held.name, arm=side)
        out["by_sight"] = dropped.result()
        if dropped.yes and still != "yes":
            still = "yes"
            space.update(held.name, status=ws.placed_in(box.name))
            out["status"] = ws.placed_in(box.name)
        elif dropped.no:
            still = "no"
            space.update(held.name, status=ON_DESK)
            out["status"] = ON_DESK
    if pose_here is not None and memory is not None:
        _keep_drop_pose(
            tools, space, box, side, above, q, pose_here, memory, stamp, out
        )
    try:
        tools.move_to(side, [float(v) for v in above], q, reach=False)
        steps.append("went straight back up to carry height")
    except AgentError as exc:
        if str(exc) == STOPPED:
            raise
        steps.append(f"couldn't go back up: {exc}")
    out.update(ok=still == "yes", stage="placed")
    if still != "yes":
        out.update(stage="open", stopped=NOT_HELD[still], next=LOST_NEXT)
    return jpeg, out


def _rim_at_least(tools: RobotTools, opening: dict[str, Any]) -> float:
    """How high the rim is taken to be (torso frame z) until a wrist camera
    measures it: as kept, or as high as the scene has anything there. An
    overhead camera reads it centimetres low."""
    z = float(opening["centre"][2])
    scene = tools._obstacles()  # noqa: SLF001
    points = getattr(scene, "points", None)
    if points is None or not len(points):
        return z
    points = np.asarray(points, np.float64)
    wide = math.hypot(*(float(np.linalg.norm(opening[k])) for k in ("u", "v"))) + 0.03
    off = np.linalg.norm(points[:, :2] - opening["centre"][:2], axis=1)
    there = points[(off < wide) & (np.abs(points[:, 2] - z) < 0.08), 2]
    return max(z, float(np.percentile(there, 98))) if len(there) >= 8 else z


def _see_rim(
    tools: RobotTools, box: Item, arm: str, T: np.ndarray, hang: float = 0.0
) -> tuple[boxes.Rim | None, str]:
    """``box``'s rim as ``arm``'s wrist camera sees it now (torso frame),
    or None and why not. ``hang``: how far what it holds reaches past the
    fingertips (m)."""
    camera = f"{arm}_arm"
    tools._wait_fresh(camera)  # noqa: SLF001
    look, _msg = tools._take_look(camera)  # noqa: SLF001
    points = boxes.points_of(look.depth, look.K, np.asarray(T) @ look.T_scene_cam)
    points = points[::RIM_PIXEL_STEP, ::RIM_PIXEL_STEP]
    tip, _ = tools._tip(tools._session(), arm)  # noqa: SLF001
    held = float(tip[2]) - _fingertip_drop(tools) - hang
    return boxes.measure(
        points, ws.opening(box, T)["centre"], RIM_REACH_M, below=held - HELD_CLEAR_M
    )


def _centre_over(
    tools: RobotTools,
    space: Workspace,
    box: Item,
    arm: str,
    q: list[float],
    T: np.ndarray,
    poses: Any,
    steps: list[str],
    out: dict[str, Any],
    held: Item | None = None,
    *,
    here: bool = False,
) -> tuple[Item, str | None]:
    """Bring ``arm``'s gripper over the middle of ``box``'s opening as its
    wrist camera measures it, and keep the box as measured. Returns the box,
    and why nothing may be let go (None when the gripper is over it).

    Only the whole rim is kept. Part of it (cut off by the edge of the image,
    or much smaller than the opening kept) only says which way more of the
    box lies: the gripper moves at most :data:`CUT_STEP_M` that way and
    looks again. ``here``: the agent put the gripper there; it doesn't move
    toward part of a rim, and without the whole rim it lets go only well
    inside the opening as kept (:func:`_over_kept`).

    Only on the robot does it have to be seen: a simulated or test robot
    without such a camera goes by the place kept."""
    must = tools._on_hardware()  # noqa: SLF001
    why_not = f"The gripper isn't over the middle of {box.name}'s opening for sure."
    for look in range(RIM_LOOKS):
        tools._check()  # noqa: SLF001
        try:
            rim, why = _see_rim(tools, box, arm, T, _hang_most(held))
        except AgentError as exc:
            if str(exc) == STOPPED:
                raise
            rim, why = None, str(exc).rstrip(".")
        if rim is None:
            if not must:
                return box, None
            why_not = f"The wrist camera doesn't show the rim of {box.name}: {why}."
            break
        tip, _ = tools._tip(tools._session(), arm)  # noqa: SLF001
        tip = np.asarray(tip, np.float64)
        if not (rim.cut or _part_of(rim, box, T)):
            box = _keep_rim(space, box, rim, arm, T)
            out["rim_by"] = f"{arm}_arm camera"
            out["opening_cm"] = [_cm(v) for v in rim.size]
            out["rim_cm"] = _cm(rim.height)
            _drop, above = poses(ws.opening(box, T), float(rim.centre[2]))
            off = float(np.linalg.norm(tip[:2] - above[:2]))
            if off <= RIM_OFF_M:
                out["over_middle_cm"] = _cm(off)
                return box, None
            moved = f"moved {_cm(off)} cm to be over the middle of the opening the wrist camera measured"
        else:
            why_not = f"The wrist camera shows only part of {box.name}'s rim."
            if here:
                break
            # Toward the part it sees, a step at a time: nothing is kept.
            _drop, above = poses({"centre": rim.centre}, float(rim.centre[2]))
            way = above[:2] - tip[:2]
            off = float(np.linalg.norm(way))
            if off > CUT_STEP_M:
                above[:2] = tip[:2] + way * (CUT_STEP_M / off)
                off = CUT_STEP_M
            moved = (
                f"moved {_cm(off)} cm toward the part of the rim the wrist camera saw"
            )
        if look == RIM_LOOKS - 1:
            break
        tools.move_to(arm, [float(v) for v in above], q, reach=False)
        steps.append(moved)
    if here:
        return box, _over_kept(tools, box, arm, T, held, out)
    return box, why_not


def _part_of(rim: boxes.Rim, box: Item, T: np.ndarray) -> bool:
    """Whether a whole-looking ``rim`` is much smaller than ``box``'s opening
    as kept (:data:`PART_SHARE`): part of it, seen past what hides the rest."""
    opening = ws.opening(box, T)
    kept = sorted(2 * float(np.linalg.norm(opening[k])) for k in ("u", "v"))
    seen = sorted(rim.size)
    return any(s < PART_SHARE * k for s, k in zip(seen, kept, strict=True))


def _over_kept(
    tools: RobotTools,
    box: Item,
    arm: str,
    T: np.ndarray,
    held: Item | None,
    out: dict[str, Any],
) -> str | None:
    """Why ``arm``'s gripper, where the agent put it, may not let go over
    ``box``'s opening as kept, or None: it is :data:`HERE_INSIDE_M` inside
    the walls, past half of what it holds."""
    tip, _ = tools._tip(tools._session(), arm)  # noqa: SLF001
    tip = np.asarray(tip, np.float64)
    opening = ws.opening(box, T)
    room = HERE_INSIDE_M + (0.0 if held is None else held.width / 2.0)
    off = float(np.linalg.norm((tip - opening["centre"])[:2]))
    out["off_middle_cm"] = _cm(off)
    if ws.inside(box, T, np.r_[tip[:2], opening["centre"][2]], -room):
        return None
    return (
        f"The gripper is {_cm(off)} cm from the middle of {box.name}'s opening "
        "as kept, too near its walls or past them to let go."
    )


def _keep_rim(
    space: Workspace, box: Item, rim: boxes.Rim, arm: str, T: np.ndarray
) -> Item:
    """Keep ``box`` as a wrist camera measured it."""
    R = np.asarray(T, np.float64)[:3, :3].T
    short, long = rim.size
    return space.update(
        box.name,
        scene=[float(v) for v in ws.to_scene(T, rim.centre)],
        torso=[float(v) for v in rim.centre],
        axes=[[float(v) for v in R @ rim.u], [float(v) for v in R @ rim.v]],
        width=float(short),
        length=float(long),
        height=float(rim.height),
        camera=f"{arm}_arm",
        seen=time.time(),
        refined=True,
    )


def _open_over(
    tools: RobotTools,
    box: Item,
    arm: str,
    q: list[float],
    drop: np.ndarray,
    opening: dict[str, Any],
    name: str | None,
    space: Workspace,
    steps: list[str],
    out: dict[str, Any],
) -> dict[str, Any] | None:
    """Let go over ``box``'s opening, from ``drop``: as wide as the walls
    leave room for, or from higher when that isn't enough. None when the jaws
    no longer held the object as they were about to open (``out["why"]``)."""

    def still() -> bool:
        if tools.holds(arm)[0] != "no":
            return True
        where = f"above {box.name}, before the jaws opened"
        out["why"] = _lost(tools, space, name, arm, where)
        out.update(holding="no", lost=where, status=MISSING, held_when_opened="no")
        return False

    if not still():
        return None
    try:
        opened = tools.release(arm, wall_below=RIM_CLEAR_M)
    except AgentError as exc:
        if str(exc) == STOPPED:
            raise
        tip = _fingertip_drop(tools)
        high = float(opening["centre"][2]) + RIM_CLEAR_M + 0.005 + tip
        up = [float(drop[0]), float(drop[1]), max(high, float(drop[2]) + 0.01)]
        tools.move_to(arm, up, q, reach=False)
        steps.append("rose, for room to open the jaws above the rim")
        if not still():
            return None
        opened = tools.release(arm)
    steps.append(
        "opened the gripper as far as the walls leave room"
        if "limited" in opened
        else "opened the gripper"
    )
    return opened


def _go_above(
    tools: RobotTools,
    space: Workspace,
    box: Item,
    arm: str,
    above: np.ndarray,
    q: list[float],
    memory: Any,
    stamp: dict[str, Any] | None,
    steps: list[str],
    out: dict[str, Any],
    T: np.ndarray,
) -> str | None:
    """Take ``arm`` above ``box``'s opening: by its saved drop pose when
    that holds now, else by the position. Returns why it couldn't, or None."""
    target = [float(v) for v in above]
    drop = box.drop or {}
    pose = None
    why_not = None
    if drop.get("pose") and memory is not None:
        if drop.get("arm") != arm:
            why_not = "it was kept for the other arm"
        else:
            try:
                pose = memory.pose(str(drop["pose"]))
            except Exception:  # noqa: BLE001 - deleted since: by position
                pose, why_not = None, "it was deleted"
        if pose is not None and stamp is not None:
            why_not = ws.differs(pose.get("setup"), stamp)
        if pose is not None and why_not is None:
            kept_at = drop.get("tip_scene")
            off = None if kept_at is None else ws.to_torso(T, kept_at) - above
            if off is None or float(np.linalg.norm(off[:2])) > POSE_OFF_M:
                why_not = "the container isn't where the pose was kept for"
            elif float(off[2]) < -POSE_LOW_M:
                why_not = "it is too low for what the gripper holds"
            elif (
                drop.get("quaternion")
                and _turned_off(drop["quaternion"], q) > TURN_OFF_DEG
            ):
                why_not = "it turns the jaws across the opening"
        if why_not is not None:
            pose = None
            out["saved_pose"] = (
                f"Not used: {why_not}. It went by the kept position instead."
            )
    if pose is not None:
        try:
            tools.go_to_pose(pose, arms=arm)
            position, _ = tools._tip(tools._session(), arm)  # noqa: SLF001
            off = float(np.linalg.norm(np.asarray(position) - above))
            if off > POSE_OFF_M:
                tools.move_to(arm, target, q, reach=False)
                steps.append(
                    f"went to the saved pose {pose['name']}, {_cm(off)} cm off, "
                    "and corrected it"
                )
            else:
                steps.append(f"went above the opening by the saved pose {pose['name']}")
            out["went_by"] = f"saved pose {pose['name']}"
            return None
        except AgentError as exc:
            if str(exc) == STOPPED:
                raise
            out["saved_pose"] = f"Refused: {exc} It went by the kept position instead."
    try:
        moved = tools.move_to(arm, target, q)
    except AgentError as exc:
        if str(exc) == STOPPED:
            raise
        return str(exc)
    for key in ("lift_moved_to", "base_moved_cm"):
        if key in moved:
            out[key] = moved[key]
    steps.append("went above the opening at carry height")
    out["went_by"] = "kept position"
    return None


def _keep_drop_pose(
    tools: RobotTools,
    space: Workspace,
    box: Item,
    arm: str,
    above: np.ndarray,
    q: list[float],
    pose: dict[str, Any],
    memory: Any,
    stamp: dict[str, Any] | None,
    out: dict[str, Any],
) -> None:
    """Keep the pose above ``box``'s opening for later places. Never raises."""
    try:
        T = tools._torso_now()  # noqa: SLF001
        if T is None:
            return
        name = f"above {box.name}"[:40]
        tip_scene = [float(v) for v in ws.to_scene(T, above)]
        memory.save_pose(
            name,
            {
                **pose,
                "setup": dict(stamp or {}),
                "for": {"container": box.name, "arm": arm, "tip_scene": tip_scene},
            },
        )
        space.update(
            box.name,
            drop={
                "pose": name,
                "arm": arm,
                "tip_scene": tip_scene,
                "quaternion": [float(v) for v in q],
            },
        )
        out["saved_pose"] = " ".join(
            [
                *([out["saved_pose"]] if out.get("saved_pose") else []),
                f"Kept the pose above the opening as {name!r}. The next "
                "place_in goes there by it.",
            ]
        )
    except Exception:  # noqa: BLE001 - the place itself worked
        _logger.warning("agent: keeping the drop pose failed", exc_info=True)


def place_on(
    tools: RobotTools,
    space: Workspace,
    name: str,
    *,
    arm: str,
    height_cm: float = 2.0,
) -> dict[str, Any]:
    """Put down what ``arm`` holds on top of the kept item ``name``: come
    down from above until it is ``height_cm`` over it (or touches), open and
    back off, as :meth:`~.robot.RobotTools.place` does at a pixel."""
    tools._check()  # noqa: SLF001
    item = space.get(name)
    T = _torso(tools, item)
    held = space.held_by(arm)
    top = ws.to_torso(T, item.scene)
    if not item.refined:
        top = top + UP * tools.head_offset(arm)
    session = tools._session()  # noqa: SLF001
    _, quaternion = tools._tip(session, arm)  # noqa: SLF001
    q = orient_along(UP, quaternion)
    up_by = max(0.0, float(height_cm)) / 100.0
    steps: list[str] = []
    first = tools.move_to(arm, [float(v) for v in top + UP * (STANDOFF_M + up_by)], q)
    steps.append("lined up above it")
    # Its top from the wrist camera, when that shows it there.
    surface, height = tools.surface_under(arm, top)
    top = top if surface is None else surface
    try:
        went = tools.move_to(
            arm, [float(v) for v in top + UP * up_by], q, reach=False, touch=True,
            feel_along=UP,
        )  # fmt: skip
    except AgentError as exc:
        raise AgentError(
            f"{exc} The gripper stopped on its way down and still holds the object."
        ) from None
    steps.append(
        "went down until what it holds touched something"
        if went.get("touched")
        else "went down"
    )
    tools.let_go(arm, steps)
    still = tools.released[arm]
    if held is not None:
        _let_go(tools, space, held, arm)
    tip, _ = tools._tip(session, arm)  # noqa: SLF001
    try:
        tools.move_to(arm, [tip[0], tip[1], tip[2] + LIFT_M], q, reach=False)
        steps.append(f"backed off {round(LIFT_M * 100)} cm")
    except AgentError as exc:
        steps.append(f"couldn't back off: {exc}")
    out: dict[str, Any] = {"arm": arm, "on": item.name, "steps": steps, **height}
    if still != "yes":
        out["held_when_opened"] = still
        out["check"] = NOT_HELD[still]
    for key in ("lift_moved_to", "base_moved_cm"):
        if key in first:
            out[key] = first[key]
    return out


def pick_and_place(
    tools: RobotTools,
    space: Workspace,
    name: str,
    container: str,
    *,
    arm: str | None = None,
    memory: Any = None,
    stamp: dict[str, Any] | None = None,
    number: int | None = None,
    pixel: tuple[float, float] | None = None,
) -> tuple[bytes | None, dict[str, Any]]:
    """:func:`pick_item` then :func:`place_in`, one result. It goes on to
    the place only when the jaws say they hold the item, and well."""
    box = space.get(container)
    if not box.is_container:
        raise AgentError(
            f"{box.name} isn't a container. Survey it with container true."
        )
    jpeg, picked = pick_item(tools, space, name, arm=arm, number=number, pixel=pixel)
    out: dict[str, Any] = {
        "item": picked.get("item", name),
        "container": box.name,
        "pick": picked,
    }
    poor = picked.get("grip") == "poor"
    if not picked.get("ok") or poor:
        why = picked.get("stopped") or picked.get("check")
        out.update(
            ok=False,
            stage=f"pick: {picked.get('stage')}",
            stopped=why or "The jaws can't tell whether they hold the item.",
            next=picked.get("next"),
        )
        if "candidates" in picked:
            out["candidates"] = picked.pop("candidates")
        return jpeg, out
    side = str(picked["arm"])
    placed_jpeg, placed = place_in(
        tools, space, box.name, arm=side, memory=memory, stamp=stamp
    )
    out["place"] = placed
    out["arm"] = side
    if not placed.get("ok"):
        out.update(
            ok=False,
            stage=f"place: {placed.get('stage')}",
            stopped=placed.get("stopped"),
            next=placed.get("next"),
        )
        return placed_jpeg or jpeg, out
    if placed_jpeg is not None:
        # One image comes back, the place's: the pick's own is left out.
        for key in ("wrist_camera", "guides"):
            picked.pop(key, None)
    out.update(ok=True, stage="placed", status=ws.placed_in(box.name))
    return placed_jpeg or jpeg, out


# -- statuses from the single tools -----------------------------------------------------


def _fingertips(tools: RobotTools, arm: str) -> np.ndarray | None:
    session = tools._session_fn()  # noqa: SLF001
    if session is None:
        return None
    try:
        position, _ = tools._tip(session, arm)  # noqa: SLF001
    except AgentError:
        return None
    return np.asarray(position, np.float64)


def _let_go(tools: RobotTools, space: Workspace, held: Item, arm: str) -> str:
    """Set ``held``'s status after ``arm`` opened: in the container it is
    over, else on the desk where the gripper is. Missing unless the jaws
    still held it when they opened. Over or near a container that arm's wrist
    camera looks where it went, as after :func:`place_in`."""
    said = _let_go_there(tools, space, held, arm)
    T, tip = tools._torso_now(), _fingertips(tools, arm)  # noqa: SLF001
    if said == MISSING or T is None or tip is None:
        return said
    for box in space.items():
        if not box.is_container or not ws.inside(box, T, tip, NEAR_BOX_M):
            continue
        seen = sight.of(tools, space).inside(box.name, held.name, arm=arm)
        if seen.yes:
            said = ws.placed_in(box.name)
        elif seen.no:
            said = ON_DESK
        else:
            return said
        space.update(held.name, status=said, arm=arm)
        return said
    return said


def _let_go_there(tools: RobotTools, space: Workspace, held: Item, arm: str) -> str:
    """:func:`_let_go` by where the gripper is alone."""
    if tools.released.get(arm, "yes") != "yes":
        space.update(held.name, status=MISSING)
        return MISSING
    T = tools._torso_now()  # noqa: SLF001
    tip = _fingertips(tools, arm)
    if T is None or tip is None:
        space.update(held.name, status=ON_DESK)
        return ON_DESK
    for box in space.items():
        if box.is_container and ws.inside(box, T, tip):
            space.update(held.name, status=ws.placed_in(box.name))
            return ws.placed_in(box.name)
    # On the desk under the gripper: its height isn't known until a look.
    was = ws.to_torso(T, held.scene)
    at = np.array([tip[0], tip[1], was[2]])
    shift = at - was
    changes: dict[str, Any] = {
        "status": ON_DESK,
        "scene": [float(v) for v in ws.to_scene(T, at)],
        "torso": [float(v) for v in at],
        "refined": False,
        "aim": None,
        "seen": time.time(),
    }
    if held.middle is not None:
        middle = ws.to_torso(T, held.middle) + shift
        changes["middle"] = [float(v) for v in ws.to_scene(T, middle)]
    if held.grasp is not None:
        changes["grasp"] = [
            [float(v) for v in ws.to_scene(T, ws.to_torso(T, p) + shift)]
            for p in held.grasp
        ]
    space.update(held.name, **changes)
    return ON_DESK


def note_grip(
    tools: RobotTools, space: Workspace, arm: str, *, closed: bool, holding: Any = None
) -> str | None:
    """Keep the workspace's statuses right when a single tool closes or
    opens ``arm``'s gripper: a close that holds takes the kept item under
    the fingers, and an open lets go of the item the arm held. Returns what
    changed, for the tool's result, or None. Never raises."""
    try:
        if arm not in ("left", "right") or not space.items():
            return None
        held = space.held_by(arm)
        if not closed:
            if held is None:
                return None
            return f"{held.name}: {_let_go(tools, space, held, arm)}"
        if held is not None or holding not in ("yes", "unsure"):
            return None
        T = tools._torso_now()  # noqa: SLF001
        tip = _fingertips(tools, arm)
        if T is None or tip is None:
            return None
        epoch = getattr(tools._scene, "epoch", None)  # noqa: SLF001
        best: tuple[float, Item] | None = None
        for item in space.items():
            if item.is_container or item.status != ON_DESK:
                continue
            if item.epoch is not None and epoch is not None and item.epoch != epoch:
                continue
            far = float(np.linalg.norm((ws.to_torso(T, item.scene) - tip)[:2]))
            if far <= NEAR_ITEM_M and (best is None or far < best[0]):
                best = (far, item)
        if best is None:
            return None
        grip = tools.gripped(arm)
        if grip is not None:
            grip.item, grip.width = best[1].name, best[1].width or None
        if holding == "unsure":
            return f"{best[1].name}: maybe held. Look at the image to tell."
        space.update(best[1].name, status=HELD, arm=arm)
        return f"{best[1].name}: {HELD}"
    except Exception:  # noqa: BLE001 - a status never stops a tool
        _logger.warning("agent: keeping an item's status failed", exc_info=True)
        return None
