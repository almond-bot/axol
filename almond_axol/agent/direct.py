"""The robot agent's direct control of the arms, and learning by watching.

The pick and place tools (:mod:`.robot`) decide a whole move from a pixel
and the depth under it. These are the smaller moves under them, for when
the agent wants to steer itself: step by step with a camera, joint by
joint, or back to a pose it kept. They are the functions behind
:class:`~.robot.RobotTools`' ``move_gripper``, ``move_gripper_to``,
``move_joints``, ``read_pose``, ``go_to_pose`` and ``watch``.

Every move here is still planned and guarded as the others are (the scene
kept clear, the arm's push and the path watched, Stop stops it). What is
direct is what the agent chooses: the frame, the pose, the joint.

**Frames.** :func:`move_gripper` moves a gripper by centimetres in one of
three frames. ``torso``: x forward, y left, z up. ``gripper``: x along the
line the fingers close on, y across it, z the way the fingers point.
``wrist_camera``: the gripper's axes again, each matched to the wrist
image's axis it shows as best (right, down, into the image) and signed to
point that way (:func:`_wrist_frame`). The camera sits on a tilted mount (35
degrees on the ZED X Nano), so its own "down the image" mixes in the way the
fingers point; these axes don't: a step across the image never moves along
the fingers, and a step along the fingers (into the image) is a step along
the approach line drawn on the wrist image. It can turn the gripper in the
same call: ``twist``
about the way the fingers point (clockwise seen from behind the gripper,
so what the wrist image shows turns the other way), ``tilt`` about the
fingers' closing line, ``roll`` about the third axis.

**Poses.** :func:`read_pose` is both arms' joint angles, the grippers and
the lift now; :func:`go_to_pose` goes back to them joint for joint (the
lift first), by the route the arms take to rest. A pose is the robot's
own, so it is the same pose wherever the base stands.

**Watching.** :func:`watch` records the arms while the operator moves them
(in VR or on the page): each time a gripper closes or opens, where it was
and how far the jaws stopped apart, and the path between. The overhead
image from before shows where each grip closed and the one from after
where each opened, so the agent sees what was picked up and where it went,
and can write the task down as a skill.
"""

from __future__ import annotations

import itertools
import logging
import math
from typing import Any

import numpy as np

from .grasp import axes_quat, orient_along, orient_at, quat_axes
from .guard import MoveGuard, Watch
from .robot import (
    AgentError,
    Look,
    RobotTools,
    _cm,
    _unit,
    _Guarded,
    encode_jpeg,
    gripper_shape,
)

_logger = logging.getLogger(__name__)

ARM_JOINTS = 7
FRAMES = ("torso", "wrist_camera", "gripper")
# Tip +Z (from the object back toward the wrist) for each way the fingers
# can point, torso frame.
POINTING = {
    "down": (0.0, 0.0, 1.0),
    "up": (0.0, 0.0, -1.0),
    "forward": (-1.0, 0.0, 0.0),
    "back": (1.0, 0.0, 0.0),
    "left": (0.0, -1.0, 0.0),
    "right": (0.0, 1.0, 0.0),
}
# The furthest one move_gripper call moves (m) and turns (degrees).
MAX_STEP_M = 0.5
MAX_TURN_DEG = 90.0
# Watching: how often the arms are read (s), how far a gripper moves to
# count as moving (m), how far apart kept path points are (m) and how many
# are kept per arm, how much a gripper's opening changes to count as a
# grip (0..1), and how long it must then hold still (s).
WATCH_TICK_S = 0.1
WATCH_MOVED_M = 0.01
WATCH_PATH_M = 0.03
WATCH_PATH_KEPT = 40
WATCH_GRIP = 0.25
WATCH_GRIP_STILL_S = 0.4
WATCH_MAX_S = 300.0
WATCH_EVENTS = 20


def _rot(axis: np.ndarray, degrees: float) -> np.ndarray:
    """The rotation by ``degrees`` about ``axis`` (right-handed)."""
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    t = math.radians(degrees)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(t) * K + (1.0 - math.cos(t)) * (K @ K)


def _pose_now(tools: RobotTools, session: Any, arm: str) -> dict[str, Any]:
    """Where ``arm``'s gripper is and points now, for a move's result."""
    position, quaternion = tools._tip(session, arm)  # noqa: SLF001
    xa, _ya, za = quat_axes(quaternion)
    return {
        "gripper_cm": [_cm(v) for v in position],
        "fingers_point": _unit(-za),
        "fingers_close_along": _unit(xa),
    }


# What each of the gripper's axes is, for a wrist_camera move's result:
# (named when it points its own way, named when it points the other way).
_GRIPPER_AXES = (
    ("along the line the fingers close on", "along the line the fingers close on"),
    ("across the fingers' closing line", "across the fingers' closing line"),
    ("back toward the wrist", "the way the fingers point"),
)


def _wrist_frame(
    camera: np.ndarray, gripper: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """The wrist_camera frame: the gripper's axes (columns of ``gripper``:
    closing line, across it, back toward the wrist), each given to the
    camera axis (columns of ``camera``: right in its image, down it, into
    it) it lines up with, in the pairing that lines up best overall, and
    signed to point the camera axis's way. Columns: dx, dy, dz in the torso
    frame; and what each is."""
    best: tuple[float, tuple[int, ...]] | None = None
    for order in itertools.permutations(range(3)):
        score = sum(
            abs(float(camera[:, i] @ gripper[:, j])) for i, j in enumerate(order)
        )
        if best is None or score > best[0] + 1e-9:
            best = (score, order)
    assert best is not None
    columns, names = [], []
    for i, j in enumerate(best[1]):
        axis = gripper[:, j]
        sign = 1.0 if float(camera[:, i] @ axis) >= 0.0 else -1.0
        columns.append(sign * axis)
        names.append(_GRIPPER_AXES[j][0 if sign > 0 else 1])
    return np.column_stack(columns), names


def _camera_axes(tools: RobotTools, arm: str) -> np.ndarray:
    """``arm``'s wrist camera's axes in the torso frame now (columns: right
    in its image, down it, into it)."""
    from ..scene import clouds as live_clouds  # noqa: PLC0415

    wrist = f"{arm}_arm"
    msg = tools._scene.latest_cloud(wrist)  # noqa: SLF001
    if msg is None:
        raise AgentError(
            f"The {arm} wrist camera isn't in the scene, so a move can't follow "
            "its image. Use the torso or gripper frame."
        )
    frame = live_clouds.decode_cloud(msg)
    R = np.asarray(frame.T_scene_cam, np.float64)[:3, :3]
    T = tools._torso_now()  # noqa: SLF001
    return R if T is None else T[:3, :3] @ R


def move_gripper(
    tools: RobotTools,
    arm: str,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
    *,
    frame: str = "torso",
    twist_deg: float = 0.0,
    tilt_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> dict[str, Any]:
    """Move ``arm``'s gripper by ``(dx, dy, dz)`` m in ``frame`` and turn it
    (see the module docs), the point between its fingertips staying on the
    straight line there. It may touch what is there: a contact ends it
    (``touched``). Only the arm moves."""
    if frame not in FRAMES:
        raise AgentError(f"frame is one of {', '.join(FRAMES)}.")
    step = np.array([float(dx), float(dy), float(dz)])
    turns = [float(twist_deg), float(tilt_deg), float(roll_deg)]
    if not np.all(np.isfinite(step)) or not all(math.isfinite(v) for v in turns):
        raise AgentError("The move must be finite numbers.")
    if float(np.max(np.abs(step))) > MAX_STEP_M:
        raise AgentError(f"Move at most {round(MAX_STEP_M * 100)} cm at a time.")
    if max(abs(v) for v in turns) > MAX_TURN_DEG:
        raise AgentError(f"Turn at most {round(MAX_TURN_DEG)} degrees at a time.")
    if not np.any(step) and not any(turns):
        raise AgentError("Give a distance to move or an angle to turn.")
    session = tools._session()  # noqa: SLF001
    position, quaternion = tools._tip(session, arm)  # noqa: SLF001
    xa, ya, za = quat_axes(quaternion)
    R = np.column_stack([xa, ya, za])
    axes: list[str] | None = None
    if frame == "torso":
        d = step
    elif frame == "gripper":
        d = xa * step[0] + ya * step[1] - za * step[2]
    else:
        steer, axes = _wrist_frame(_camera_axes(tools, arm), R)
        d = steer @ step
    if any(turns):
        R = _rot(-za, turns[0]) @ _rot(xa, turns[1]) @ _rot(ya, turns[2]) @ R
        quaternion = axes_quat(R[:, 0], R[:, 1], R[:, 2])
    target = [float(v) for v in np.asarray(position, np.float64) + d]
    out = tools.move_to(arm, target, quaternion, reach=False, touch=True)
    out["moved_cm"] = [_cm(v) for v in d]
    if axes is not None:
        out["wrist_camera_axes"] = dict(zip(("dx", "dy", "dz"), axes))
    out.update(_pose_now(tools, session, arm))
    return out


def move_gripper_to(
    tools: RobotTools,
    arm: str,
    position: tuple[float, float, float],
    *,
    pointing: str = "keep",
    fingers_deg: float | None = None,
    opening: float | None = None,
) -> dict[str, Any]:
    """Move ``arm``'s gripper to ``position`` (m, torso frame), its fingers
    pointing ``pointing`` (``keep``: as they point now) and their closing
    line turned ``fingers_deg`` about that (0: along the torso's forward
    axis, or its up axis for a gripper that points forward or back; None:
    as close to now as it can be). Keeps clear of the scene on the way and
    at the end. Only the arm moves: a pose out of its reach is refused."""
    p = np.array([float(v) for v in position])
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise AgentError("Give the position as x, y and z in cm.")
    session = tools._session()  # noqa: SLF001
    _, quaternion = tools._tip(session, arm)  # noqa: SLF001
    if pointing == "keep":
        axis = quat_axes(quaternion)[2]
    elif pointing in POINTING:
        axis = np.array(POINTING[pointing])
    else:
        raise AgentError(f"pointing is keep or one of {', '.join(POINTING)}.")
    if fingers_deg is not None:
        quaternion = orient_at(axis, math.radians(float(fingers_deg)), quaternion)
    elif pointing != "keep":
        quaternion = orient_along(axis, quaternion)
    grip = None if opening is None else min(1.0, max(0.0, float(opening)))
    out = tools.move_to(arm, [float(v) for v in p], quaternion, grip=grip, reach=False)
    out.update(_pose_now(tools, session, arm))
    return out


def _joint_move(tools: RobotTools, session: Any, goal: np.ndarray) -> dict[str, Any]:
    """Run both arms to the joint configuration ``goal``, guarded, as the
    move to rest runs."""
    from ..jog.session import JogError  # noqa: PLC0415

    tools._check()  # noqa: SLF001
    tools._check_scene()  # noqa: SLF001
    go = getattr(session, "go_to_joints", None)
    if go is None:
        raise AgentError("This robot's arms can't be moved joint by joint.")
    try:
        move = go(goal, obstacles=tools._obstacles())  # noqa: SLF001
    except JogError as exc:
        raise AgentError(str(exc)) from exc
    if move.get("id") is None:
        return {"done": True, "note": "The arms were already there."}
    guard = MoveGuard(session, tools._scene, Watch(arm="both"))  # noqa: SLF001
    tools._guard = guard  # noqa: SLF001
    try:
        with guard:
            tools._wait(session, int(move["id"]), reach=False, guard=guard)  # noqa: SLF001
    except _Guarded as stop:
        raise AgentError(stop.verdict.message) from None
    out: dict[str, Any] = {"done": True}
    if move.get("reached") is False:
        out["reached"] = False
        out["note"] = "Something was in the way, so the arms stopped short of there."
    return out


def _joints_deg(session: Any, arm: str) -> list[float]:
    q = np.asarray(session.current_q(), np.float64)
    base = 0 if arm == "left" else ARM_JOINTS
    return [round(math.degrees(float(v)), 1) for v in q[base : base + ARM_JOINTS]]


def move_joints(
    tools: RobotTools,
    arm: str,
    joints_deg: dict[int, float],
    *,
    relative: bool = False,
) -> dict[str, Any]:
    """Turn ``arm``'s joints (1 at the shoulder to 7 at the wrist) to the
    angles in ``joints_deg`` (degrees), or by them with ``relative``. The
    joints not named stay. The arm keeps clear of the body, the other arm
    and the scene on the way; a joint past its limit is refused."""
    if arm not in ("left", "right"):
        raise AgentError("Say which arm: left or right.")
    if not joints_deg:
        raise AgentError("Name at least one joint, 1 to 7, and its angle.")
    session = tools._session()  # noqa: SLF001
    q = np.asarray(session.current_q(), np.float64).copy()
    if q.shape != (2 * ARM_JOINTS,):
        raise AgentError("The arms are still starting. Try again in a moment.")
    base = 0 if arm == "left" else ARM_JOINTS
    for joint, degrees in joints_deg.items():
        try:
            j, value = int(joint), float(degrees)
        except (TypeError, ValueError):
            raise AgentError("Joints are numbered 1 to 7, angles in degrees.") from None
        if not 1 <= j <= ARM_JOINTS or not math.isfinite(value):
            raise AgentError("Joints are numbered 1 to 7, angles in degrees.")
        at = base + j - 1
        q[at] = q[at] + math.radians(value) if relative else math.radians(value)
    out = _joint_move(tools, session, q)
    out["arm"] = arm
    out["joints_deg"] = _joints_deg(session, arm)
    out.update(_pose_now(tools, session, arm))
    return out


def read_pose(tools: RobotTools) -> dict[str, Any]:
    """Both arms' joint angles (radians), the grippers' openings and the
    lift's height now, as :func:`go_to_pose` takes them."""
    session = tools._session()  # noqa: SLF001
    q = np.asarray(session.current_q(), np.float64)
    if q.shape != (2 * ARM_JOINTS,):
        raise AgentError("The arms are still starting. Try again in a moment.")
    st = session.state()
    grip = st.get("grip") or [None, None]
    raised = session.lift_raised()
    return {
        "arms": {
            "left": [round(float(v), 5) for v in q[:ARM_JOINTS]],
            "right": [round(float(v), 5) for v in q[ARM_JOINTS:]],
        },
        "grip": {
            "left": None if grip[0] is None else round(float(grip[0]), 3),
            "right": None if grip[1] is None else round(float(grip[1]), 3),
        },
        "lift": None if raised is None else round(float(raised), 4),
    }


def go_to_pose(
    tools: RobotTools, pose: dict[str, Any], *, arms: str = "both"
) -> dict[str, Any]:
    """Go back to a pose :func:`read_pose` read: the lift first, then
    ``arms`` (``both``, ``left`` or ``right``) joint for joint. The grippers
    stay as they are, so a held object stays held."""
    if arms not in ("both", "left", "right"):
        raise AgentError("arms is both, left or right.")
    session = tools._session()  # noqa: SLF001
    kept = pose.get("arms") or {}
    q = np.asarray(session.current_q(), np.float64).copy()
    if q.shape != (2 * ARM_JOINTS,):
        raise AgentError("The arms are still starting. Try again in a moment.")
    for side, base in (("left", 0), ("right", ARM_JOINTS)):
        if arms not in ("both", side):
            continue
        values = kept.get(side)
        if (
            not isinstance(values, list)
            or len(values) != ARM_JOINTS
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
        ):
            raise AgentError(f"That pose has no {side} arm. Save it again.")
        q[base : base + ARM_JOINTS] = [float(v) for v in values]
    out: dict[str, Any] = {}
    lift, raised = pose.get("lift"), session.lift_raised()
    if (
        isinstance(lift, (int, float))
        and raised is not None
        and abs(float(lift) - float(raised)) > 0.02
    ):
        tools.set_lift(float(lift) * 100.0)
        out["lift_percent"] = round(float(lift) * 100.0, 1)
    out.update(_joint_move(tools, session, q))
    out["arms"] = {
        side: _pose_now(tools, session, side)
        for side in ("left", "right")
        if arms in ("both", side)
    }
    return out


# -- watching the operator ------------------------------------------------------------


def _numbered(rgb: np.ndarray, x: float, y: float, n: int) -> np.ndarray:
    """A copy of ``rgb`` with mark ``n`` at pixel ``(x, y)``."""
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb.copy())
    c = (round(x), round(y))
    r = max(10, round(out.shape[1] / 70))
    cv2.circle(out, c, r + 2, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(out, c, r, (255, 214, 0), 2, cv2.LINE_AA)
    scale = max(0.6, out.shape[1] / 1100)
    at = (c[0] + r + 4, c[1] + r // 2)
    cv2.putText(out, str(n), at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(out, str(n), at, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 214, 0), 2)
    return out


def _mark_events(
    tools: RobotTools, look: Look | None, events: list[dict[str, Any]], did: str
) -> bytes | None:
    """``look``'s image with each ``did`` event numbered where it happened
    (its pixel goes into the event), or None without an image."""
    if look is None:
        return None
    rgb = look.rgb
    for event in events:
        if event["did"] != did:
            continue
        pixel = tools.project_scene(look, event["_scene"])
        if pixel is None:
            continue
        event["pixel"] = [round(v) for v in pixel]
        rgb = _numbered(rgb, pixel[0], pixel[1], event["n"])
    return encode_jpeg(rgb)


def watch(
    tools: RobotTools, *, seconds: float = 60.0, still_s: float = 6.0
) -> tuple[list[bytes], dict[str, Any]]:
    """Watch the operator move the arms, for at most ``seconds``, or until
    they have been still for ``still_s`` after moving. Returns the overhead
    image from before with each place a gripper closed numbered, the one
    from after with each place one opened, and what happened: every close
    and open (arm, where, how the fingers pointed, how far apart the jaws
    stopped) and each arm's path. Nothing is commanded."""
    from ..scene.types import HEAD_SLOT  # noqa: PLC0415

    tools._check()  # noqa: SLF001
    session = tools._session()  # noqa: SLF001
    seconds = min(WATCH_MAX_S, max(5.0, float(seconds)))
    still_s = min(30.0, max(2.0, float(still_s)))
    cameras = tools.cameras()
    camera = HEAD_SLOT if HEAD_SLOT in cameras else None
    before = tools._take_look(camera)[0] if camera else None  # noqa: SLF001
    controller = getattr(session, "controller", None)
    shape = gripper_shape(getattr(controller, "gripper_joints", None))
    clock, sleep = tools._clock, tools._sleep  # noqa: SLF001
    start = clock()
    sides = ("left", "right")

    def read() -> tuple[dict[str, Any], list[Any]]:
        refresh = getattr(controller, "refresh_tips", None)
        if refresh is not None:
            refresh()
        st = session.state()
        return st.get("tips") or {}, st.get("grip") or [None, None]

    def to_scene(p: np.ndarray) -> np.ndarray:
        T = tools._torso_now()  # noqa: SLF001
        if T is None:
            return p
        inv = np.linalg.inv(T)
        return inv[:3, :3] @ p + inv[:3, 3]

    tips, grips = read()
    anchor: dict[str, np.ndarray] = {}
    path: dict[str, list[np.ndarray]] = {s: [] for s in sides}
    ref: dict[str, float] = {}
    pending: dict[str, tuple[float, float]] = {}
    for i, side in enumerate(sides):
        tip = tips.get(side)
        if tip:
            anchor[side] = np.asarray(tip["position"], np.float64)
            path[side].append(anchor[side])
        if grips[i] is not None:
            ref[side] = float(grips[i])
    lift0 = session.lift_raised()
    events: list[dict[str, Any]] = []
    last_active: float | None = None
    ended = "time"
    while True:
        tools._check()  # noqa: SLF001
        now = clock()
        tips, grips = read()
        for i, side in enumerate(sides):
            tip = tips.get(side)
            if not tip:
                continue
            p = np.asarray(tip["position"], np.float64)
            if side not in anchor:
                anchor[side] = p
                path[side].append(p)
            if float(np.linalg.norm(p - anchor[side])) > WATCH_MOVED_M:
                anchor[side] = p
                last_active = now
            if (
                float(np.linalg.norm(p - path[side][-1])) > WATCH_PATH_M
                and len(path[side]) < WATCH_PATH_KEPT
            ):
                path[side].append(p)
            g = grips[i]
            if g is None:
                continue
            g = float(g)
            if side not in ref:
                ref[side] = g
            held = pending.get(side)
            if held is not None and abs(g - held[0]) > 0.01:
                pending[side] = (g, now)
                last_active = now
            elif held is None and abs(g - ref[side]) >= WATCH_GRIP:
                pending[side] = (g, now)
                last_active = now
            held = pending.get(side)
            if held is not None and now - held[1] >= WATCH_GRIP_STILL_S:
                del pending[side]
                if abs(g - ref[side]) < WATCH_GRIP:
                    continue
                did = "closed" if g < ref[side] else "opened"
                ref[side] = g
                if len(events) >= WATCH_EVENTS:
                    continue
                xa, _ya, za = quat_axes(tip["quaternion"])
                event: dict[str, Any] = {
                    "n": len(events) + 1,
                    "at_s": round(now - start, 1),
                    "arm": side,
                    "did": did,
                    "gripper_cm": [_cm(v) for v in p],
                    "fingers_point": _unit(-za),
                    "fingers_close_along": _unit(xa),
                    "opening": round(g, 2),
                    "_scene": to_scene(p),
                }
                measured = session.measured_grip()[i]
                if measured is not None:
                    event["jaws_cm"] = _cm(max(0.0, float(measured)) * shape.gap_m)
                events.append(event)
        if last_active is not None and now - last_active >= still_s and not pending:
            ended = "still"
            break
        if now - start >= seconds:
            break
        sleep(WATCH_TICK_S)
    after = None
    if camera:
        try:
            tools._wait_fresh(camera)  # noqa: SLF001
            after = tools._take_look(camera)[0]  # noqa: SLF001
            tools._keep_look(after)  # noqa: SLF001
        except AgentError:
            after = None
    images = [
        jpeg
        for jpeg in (
            _mark_events(tools, before, events, "closed"),
            _mark_events(tools, after, events, "opened"),
        )
        if jpeg is not None
    ]
    for event in events:
        event.pop("_scene", None)
    out: dict[str, Any] = {
        "watched_s": round(clock() - start, 1),
        "ended": ("the arms were still" if ended == "still" else "the time ran out"),
        "events": events,
        "paths_cm": {
            side: [[_cm(v) for v in p] for p in points]
            for side, points in path.items()
            if len(points) > 1
        },
    }
    lift1 = session.lift_raised()
    if lift0 is not None and lift1 is not None and abs(lift1 - lift0) > 0.02:
        out["lift_percent"] = [round(lift0 * 100.0, 1), round(lift1 * 100.0, 1)]
    if last_active is None:
        out["note"] = (
            "Nothing moved. Ask the operator to move the arms in VR or on the "
            "page while you watch, then watch again."
        )
    elif camera is None:
        out["note"] = "No overhead camera, so there are no images of it."
    else:
        out["note"] = (
            "The first image is the overhead camera before, with a number "
            "where each gripper closed: what it took hold of. The second is "
            "after, with a number where each opened: where it let go. Each "
            "event's pixel is in its image. jaws_cm is how far apart the jaws "
            "stopped: the width of what they held."
        )
    return images, out
