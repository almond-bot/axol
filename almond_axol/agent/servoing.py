"""Holding a point of a gripper at a place relative to what a camera sees.

That is all a servo does (:mod:`almond_axol.servo`), for any thing and any
direction, through the head camera or a wrist camera. :class:`Hold` says it:
which point of the gripper, or of what it holds; how far back from the thing's
near face, along which way in; and how the gripper is turned. An end condition
says until when. Lining up to pick something up is one use. A held part over
the hole it goes in, a fingertip on a button, a gripper round a handle from the
front, or staying with something a person moves are others.

:func:`servo_to` does it for the agent, in three parts:

1. **A planned move**, round everything in the 3D scene, to
   :data:`~.robot.STANDOFF_M` or more back from the thing. The servo moves in a
   straight line and knows nothing of what stands between, so it never goes
   far. Skipped when the gripper is there already.
2. **The servo**, with the camera that sees best: the arm's own wrist camera
   when the robot's camera calibration is in use and that camera shows the
   thing, with depth and without another like it. Else the camera the agent
   named.
3. With ``until="contact"``, **the last way in**, slowly along the approach
   until a light push is felt at the fingertips (:mod:`.feel`).

**Which one.** Words can fit several things, and a thing seen by one camera has
to be found again in another. A thing is told from others like it by its size,
its look and where it is (:func:`nearest`), a surveyed item also by how the
kept items lie (:mod:`.sight`). When words fit several, :func:`servo_to` asks:
it returns the image with each numbered, and goes on when it is called again
with a number.

A pick's own servo is :meth:`~.robot.RobotTools.servo_on`, which follows what
:mod:`.sight` found or what is at the agent's finger points (:func:`at_point`).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..constants import GRIPPER_TIP_OFFSET
from ..scene.types import HEAD_SLOT
from ..servo.things import Thing, ThingsRequest
from . import feel, perceive
from .grasp import axes_quat, orient_along, quat_axes
from .match import STRAY_CLEAR, SURE_WORDS, Kept, alike
from .robot import (
    MIN_WIDTH_M,
    PICK_MAX_IN_M,
    PICK_WRIST_SLOTS,
    STANDOFF_M,
    STOPPED,
    AgentError,
    RobotTools,
    _Chosen,
    _cm,
    _LinedUp,
    _shifted,
    encode_jpeg,
    gripper_shape,
)

_logger = logging.getLogger(__name__)

# The servo brings the gripper across at most this far (m), and turns it at
# most this far (degrees). Anything more is a planned move.
SERVO_ACROSS_M = 0.04
SERVO_LEAN_DEG = 5.0
# A wrist camera's servo counts as centred this close to the goal (m), and
# comes down only while the gripper is within FUNNEL_M of it across.
CENTRED_M = 0.003
FUNNEL_M = 0.008
# A wrist camera's pick servo goes at the page jog's full speed (m/s) with
# this gain (1/s): it stops well above the object, and the arm's own model
# places the gripper between looks. Against a 0.1 s late arm and a look every
# 0.33 s, a 5 cm way down took 3.9 s at 4 cm/s and 1.5/s, 2.7 s at these.
WRIST_SPEED_M_S = 0.06
WRIST_GAIN = 2.5
# How far above an object's top the fingertips begin to hide it from the wrist
# camera (m). There the servo ends and the touch-down goes on.
HIDES_M = 0.04
# What a wrist camera shows at the agent's finger points is the object they
# are on within this (m), and at most this many times as wide.
AT_POINT_M = 0.03
WIDER = 3.0
# Another thing like it counts as elsewhere from this much further away (m),
# on top of STRAY_CLEAR.
APART_M = 0.01
# A thing less than this many times as long as wide has no narrow side.
SQUARE = 1.2
# The servo turns the gripper at most this far (degrees); more is planned.
SERVO_TURN_DEG = 20.0
# Going in until it touches: this far past the thing's near face (m) when no
# surface shows behind it, and never further than a pick's fingers go in.
PRESS_M = 0.04
# Following something that moves: for at most this long (s), and this far from
# where it was first seen (m).
FOLLOW_MAX_S = 120.0
FOLLOW_REACH_M = 0.30
# The most things a question to the language model numbers.
ASK_MAX = 8
# Where a tool's result carries its own image (chat.py shows it).
IMAGE = "_image"
UP = np.array([0.0, 0.0, 1.0])
NO_FEEL = (
    "This robot can't feel contact through its arms, so the gripper can't go "
    'in until it touches. Use until "aligned".'
)


def across(chosen: _Chosen, lined: _Chosen) -> float:
    """How far (m) ``chosen`` is from ``lined`` across the way in."""
    axis = np.asarray(lined.grasp.axis, np.float64)
    off = np.asarray(chosen.grasp.point) - np.asarray(lined.grasp.point)
    return float(np.linalg.norm(off - axis * float(off @ axis)))


def lean(a: list[float], b: list[float]) -> float:
    """The angle (degrees) between the ways two grippers' fingers point."""
    c = float(quat_axes(a)[2] @ quat_axes(b)[2])
    return math.degrees(math.acos(min(1.0, max(-1.0, c))))


def within_servo(chosen: _Chosen, lined: _Chosen) -> bool:
    """Whether a servo may go from ``lined``'s pose to ``chosen``: near, and
    with the fingers pointing the same way."""
    return (
        across(chosen, lined) <= SERVO_ACROSS_M
        and lean(chosen.grasp.grasp[1], lined.grasp.grasp[1]) <= SERVO_LEAN_DEG
    )


def calibrated(tools: RobotTools, arm: str) -> bool:
    """Whether what ``arm``'s wrist camera sees has a place in the robot's
    frame: its calibration is in use, or the robot is simulated."""
    if not tools._on_hardware():  # noqa: SLF001
        return True
    try:
        from ..kinematics.calibrated import session  # noqa: PLC0415

        model = session()
    except Exception:  # noqa: BLE001 - not known is not calibrated
        _logger.debug("agent: no calibration status", exc_info=True)
        return False
    return model is not None and f"{arm}_wrist_camera" in model.applied


def at_point(tools: RobotTools, arm: str, point: Any, width: float) -> Any:
    """What ``arm``'s wrist camera shows at torso-frame ``point``, as the
    servo's prompt (a box round it), or None: no model, nothing there, or
    something that can't be the object (its place or width)."""
    from ..servo.types import Prompt  # noqa: PLC0415

    camera = f"{arm}_arm"
    try:
        if tools._servo_ready() is not None or camera not in tools.cameras():  # noqa: SLF001
            return None
        if not hasattr(tools._servo, "find"):  # noqa: SLF001
            return None
        tools._wait_fresh(camera)  # noqa: SLF001
        look, packet = _frame(tools, camera)
        at = tools.project(look, np.asarray(point, np.float64))
        if at is None:
            return None
        prompt = Prompt(point=tools._prompt_pixels(look, *at))  # noqa: SLF001
        seen = perceive.estimate(tools, packet, prompt, UP)
    except AgentError as exc:
        if str(exc) == STOPPED:
            raise
        _logger.info("agent: no servo through the wrist camera: %s", exc)
        return None
    if not seen.found or seen.box is None:
        return None
    off = np.asarray(seen.top, np.float64) - np.asarray(point, np.float64)
    if float(np.linalg.norm(off[:2])) > AT_POINT_M + seen.length_m / 2.0:
        return None
    if seen.width_m > max(WIDER * width, width + 0.02):
        return None
    return Prompt(box=tuple(seen.box))


def _frame(tools: RobotTools, camera: str) -> tuple[Any, Any]:
    """``camera``'s newest image, as the agent's look and the model's frame."""
    from ..servo.sources import packet_of  # noqa: PLC0415

    look, msg = tools._take_look(camera)  # noqa: SLF001
    packet = packet_of(msg, tools._torso_now())  # noqa: SLF001
    if packet is None:
        raise AgentError("The camera image couldn't be read. Look again.")
    return look, packet


@dataclass(frozen=True)
class Hold:
    """Where a servo holds which point of the gripper (module docs). Torso
    frame, m."""

    back: np.ndarray
    """The way back from the thing toward the wrist (unit)."""
    standoff: float
    """How far back from the thing's near face the point is."""
    rotation: np.ndarray
    """How the gripper is turned: +X the way its fingers close, +Z back from
    the fingertips."""
    point: np.ndarray
    """The point that is held there, in the gripper's tip frame."""
    offset: np.ndarray
    """Added to its place."""

    def tip(self, thing: np.ndarray, standoff: float | None = None) -> np.ndarray:
        """The tip frame's place that holds the point where it belongs, for
        a thing whose near face has its middle at ``thing``."""
        far = self.standoff if standoff is None else standoff
        return thing + self.back * far + self.offset - self.rotation @ self.point

    @property
    def past(self) -> float:
        """How far past the tip frame the point is, along the way in."""
        return -float(self.back @ (self.rotation @ self.point))


# The ways in the agent can name: where the fingers go, torso frame.
WAYS: dict[str, tuple[float, float, float]] = {
    "above": (0.0, 0.0, -1.0),
    "below": (0.0, 0.0, 1.0),
    "front": (1.0, 0.0, 0.0),
    "left": (0.0, -1.0, 0.0),
    "right": (0.0, 1.0, 0.0),
}


def way_back(approach: Any, seen: Any) -> np.ndarray:
    """The way back for ``approach``: one of :data:`WAYS`, ``surface`` (square
    to the face of the thing ``seen``), or the direction the fingers go."""
    if isinstance(approach, str) and approach == "surface":
        back = np.asarray(seen.normal, np.float64)
    elif isinstance(approach, str):
        if approach not in WAYS:
            raise AgentError(
                f"approach is one of {', '.join(WAYS)}, surface, or the "
                "direction the fingers go as [x, y, z]."
            )
        back = -np.asarray(WAYS[approach], np.float64)
    else:
        back = -np.asarray(approach, np.float64).reshape(-1)
    size = float(np.linalg.norm(back)) if back.shape == (3,) else 0.0
    if not math.isfinite(size) or size < 1e-6:
        raise AgentError("approach as a direction is [x, y, z], not all zero.")
    return back / size


def held_point(tools: RobotTools, session: Any, arm: str, point: Any) -> np.ndarray:
    """``point`` of ``arm``'s gripper in its tip frame (m): ``fingertips``
    (between them), ``one_finger`` (the tip of one), ``held`` (the far end of
    what it holds), or ``[along the closing line, across it, past the
    fingertips]`` in cm from the point between the fingertips."""
    shape = gripper_shape(
        getattr(getattr(session, "controller", None), "gripper_joints", None)
    )
    tips = np.array([0.0, 0.0, abs(GRIPPER_TIP_OFFSET[2]) - shape.reach_m])
    if isinstance(point, str) and point == "fingertips":
        return tips
    if isinstance(point, str) and point == "one_finger":
        half = tools._opening_m(session, arm, shape) / 2.0  # noqa: SLF001
        return tips + [half, 0.0, 0.0]
    if isinstance(point, str) and point == "held":
        from .flow import _hang  # noqa: PLC0415

        grip = tools.gripped(arm)
        eyes = getattr(tools, "_sight", None)
        known = grip is not None and grip.item is not None and eyes is not None
        item = eyes.space.find(grip.item) if known else None  # type: ignore[union-attr]
        return tips - [0.0, 0.0, _hang(item)]
    try:
        along, across_it, past = (float(v) / 100.0 for v in point)
    except (TypeError, ValueError):
        raise AgentError(
            "point is fingertips, one_finger, held, or three numbers in cm."
        ) from None
    return tips + [along, across_it, -past]


def _turned(seen: Any, back: np.ndarray, quaternion: list[float], turn: str) -> Any:
    """The gripper's rotation for a thing ``seen`` from along ``back``:
    the fingers across its narrow side, or turned as little as that way in
    allows (``keep``, and for a thing about as wide as it is long, whichever
    of its two sides is nearer)."""
    nearest_turn = orient_along(back, quaternion)
    now = np.asarray(quat_axes(nearest_turn)[0], np.float64)
    axis = np.asarray(seen.grasp_axis, np.float64)
    axis = axis - back * float(axis @ back)
    size = float(np.linalg.norm(axis))
    if turn == "keep" or size < 1e-6:
        return np.column_stack(quat_axes(nearest_turn))
    axis = axis / size
    if seen.length_m < SQUARE * max(seen.width_m, 1e-6):
        other = np.cross(back, axis)
        if abs(float(other @ now)) > abs(float(axis @ now)):
            axis = other
    if float(axis @ now) < 0.0:
        axis = -axis
    return np.column_stack([axis, np.cross(back, axis), back])


def nearest(
    things: Sequence[Thing], like: Kept, reach: float
) -> tuple[Thing | None, str]:
    """The one of ``things`` that is ``like`` at its place, in any direction,
    and why when none is for sure: none like it within ``reach`` (m), or
    another about as near."""
    ways = sorted(
        (
            (float(np.linalg.norm(np.asarray(t.top) - like.at)), n)
            for n, t in enumerate(things)
            if alike(like, t) is not None
        ),
    )
    if not ways or ways[0][0] > reach:
        return None, "nothing like it shows there"
    if len(ways) > 1 and ways[1][0] < STRAY_CLEAR * ways[0][0] + APART_M:
        return None, "more than one thing there could be it"
    thing = things[ways[0][1]]
    if thing.cut:
        return None, "only part of it is in view"
    return thing, ""


def _in_wrist(
    tools: RobotTools, arm: str, seen: Any, at: np.ndarray, back: np.ndarray, flat: bool
) -> tuple[Any, np.ndarray] | str:
    """The thing ``seen`` by another camera, at ``at`` as ``arm`` should find
    it, in that arm's wrist camera: the servo's prompt and where this camera
    puts it, or why it isn't used."""
    from ..servo.types import Prompt  # noqa: PLC0415

    camera = f"{arm}_arm"
    if camera not in tools.cameras():
        return "this arm has no wrist camera"
    if not calibrated(tools, arm):
        return "that wrist camera isn't calibrated"
    if not hasattr(tools._servo, "things"):  # noqa: SLF001
        return "the model can't list what it shows"
    tools._wait_fresh(camera)  # noqa: SLF001
    eyes = getattr(tools, "_sight", None)
    item = None if eyes is None or back[2] < 0.9 else eyes.item_at(at, arm)
    if item is not None:
        # A surveyed item: told from others like it by how they all lie.
        found, why = eyes.find(arm, item)
        if found is None:
            return why
        return Prompt(box=tuple(found.thing.box)), np.asarray(found.thing.top)
    look, packet = _frame(tools, camera)
    pixel = tools.project(look, at)
    if pixel is None:
        return "it is out of that camera's view"
    x, y = tools._prompt_pixels(look, *pixel)  # noqa: SLF001
    if flat:
        # A hole has no depth of its own to list it by: ask for it there.
        prompt = Prompt(point=(x, y), flat=True)
        again = perceive.estimate(tools, packet, prompt, back)
        if not again.found or again.box is None:
            return "it doesn't show there"
        if not _same(again, seen, at):
            return "what shows there isn't like it"
        return Prompt(box=tuple(again.box), flat=True), np.asarray(again.top)
    things = _listed(
        tools, packet, sizes=((seen.width_m, seen.length_m),), points=((x, y),),
        axis=tuple(float(v) for v in back),
    )  # fmt: skip
    kept = Kept("it", at, seen.width_m, seen.length_m)
    thing, why = nearest(things, kept, SERVO_ACROSS_M)
    if thing is None:
        return why
    return Prompt(box=tuple(thing.box)), np.asarray(thing.top)


def _same(again: Any, seen: Any, at: np.ndarray) -> bool:
    off = float(np.linalg.norm(np.asarray(again.top) - at))
    wide = again.width_m / max(seen.width_m, 1e-4)
    return off <= SERVO_ACROSS_M and 1.0 / WIDER <= wide <= WIDER


def _listed(tools: RobotTools, packet: Any, **request: Any) -> list[Thing]:
    """What one frame shows (:func:`~almond_axol.servo.things.find_things`)."""
    try:
        return (
            tools._servo.things(  # noqa: SLF001
                packet,
                ThingsRequest(**request),
                sim=not tools._on_hardware(),  # noqa: SLF001
                stopped=tools._stop.is_set,  # noqa: SLF001
            )
            or []
        )
    except RuntimeError as exc:
        if "Stopped" in str(exc):
            raise AgentError(STOPPED) from None
        raise AgentError(str(exc)) from None


# -- which one, when words fit several ------------------------------------------------


@dataclass
class Asked:
    """A question to the language model: which of ``things`` in ``camera``'s
    image ``look`` is what it called ``text``."""

    text: str
    camera: str
    look: Any
    things: list[Thing]


def _which(
    tools: RobotTools, camera: str, text: str, number: int | None
) -> tuple[Any, dict[str, Any] | None]:
    """The prompt for what ``text`` names in ``camera``, or the question when
    it fits several things: ``number`` answers it. Each is numbered on the
    image."""
    from ..servo.types import Prompt  # noqa: PLC0415

    open_question = getattr(tools, "_asked", None)
    if number is not None:
        if open_question is None or (open_question.text, open_question.camera) != (
            text,
            camera,
        ):
            raise AgentError(
                f"There is no question open about {text!r}. Call it without number."
            )
        if not 1 <= number <= len(open_question.things):
            raise AgentError(
                f"There is no number {number} on that image. It has 1 to "
                f"{len(open_question.things)}."
            )
        tools._asked = None  # type: ignore[attr-defined]  # noqa: SLF001
        return Prompt(box=tuple(open_question.things[number - 1].box)), None
    if not hasattr(tools._servo, "things"):  # noqa: SLF001
        return Prompt(text=text), None
    look, packet = _frame(tools, camera)
    try:
        things = _listed(tools, packet, words=(text,), grid=False)
    except AgentError as exc:
        if str(exc) == STOPPED:
            raise
        return Prompt(text=text), None  # a model that lists nothing
    sure = [t for t in things if t.words.get(text, 0.0) >= SURE_WORDS]
    if len(sure) < 2:
        return Prompt(text=text), None
    sure = sorted(sure, key=lambda t: -t.words[text])[:ASK_MAX]
    tools._asked = Asked(text, camera, look, sure)  # type: ignore[attr-defined]  # noqa: SLF001
    tools._keep_look(look)  # noqa: SLF001
    jpeg, rows = numbered(look, sure)
    return None, {
        "ok": False,
        "result": "which",
        "message": f"{len(sure)} things in the {camera} camera fit {text!r}.",
        "candidates": rows,
        "next": "Nothing moved. Each is numbered on the image. Call it again with "
        "the same arguments and number, or use x and y on this image.",
        IMAGE: jpeg,
    }


def numbered(look: Any, things: Sequence[Thing]) -> tuple[bytes, list[dict[str, Any]]]:
    """``look``'s image with ``things`` numbered from 1, and what each is."""
    from .perceive import _box, _shown_box  # noqa: PLC0415

    rgb = look.rgb
    rows = []
    for n, thing in enumerate(things, 1):
        shown = _shown_box(look, thing.box)
        rgb = _number(_box(rgb, shown), shown, n)
        rows.append(
            {
                "number": n,
                "pixel": [
                    round((shown[0] + shown[2]) / 2),
                    round((shown[1] + shown[3]) / 2),
                ],
                "size_cm": [_cm(thing.width_m), _cm(thing.length_m)],
            }
        )
    return encode_jpeg(rgb), rows


def _number(rgb: np.ndarray, box: list[float], n: int) -> np.ndarray:
    """``rgb`` with the number ``n`` at the corner of ``box``."""
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb)
    scale = max(0.7, out.shape[1] / 1400)
    at = (round(box[2]) + 4, max(24, round(box[1]) + 4))
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, str(n), at, font, scale, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(out, str(n), at, font, scale, (255, 214, 0), 2, cv2.LINE_AA)
    return out


# -- the tool ----------------------------------------------------------------------------


def servo_to(
    tools: RobotTools,
    camera: str,
    *,
    x: float | None = None,
    y: float | None = None,
    box: tuple[float, float, float, float] | None = None,
    text: str | None = None,
    number: int | None = None,
    flat: bool = False,
    arm: str | None = None,
    approach: Any = "above",
    standoff_cm: float = 10.0,
    offset_cm: Any = (0.0, 0.0, 0.0),
    point: Any = "fingertips",
    turn: str = "across",
    until: str = "aligned",
    seconds: float = 30.0,
) -> dict[str, Any]:
    """Hold ``point`` of ``arm``'s gripper ``standoff_cm`` back from what
    ``camera`` sees at pixel ``(x, y)``, inside ``box`` or named by ``text``
    (``number`` of several), coming in by ``approach``, moved by ``offset_cm``
    (torso frame), until ``until``. ``flat``: it is a hole or a mark in the
    surface round it. See the module docs; the defaults line up over
    something to pick it up."""
    from ..servo.control import ServoTarget  # noqa: PLC0415
    from ..servo.types import Prompt  # noqa: PLC0415

    tools._check()  # noqa: SLF001
    if until not in ("aligned", "contact", "follow"):
        raise AgentError('until is "aligned", "contact" or "follow".')
    if turn not in ("across", "keep"):
        raise AgentError('turn is "across" or "keep".')
    reason = tools._servo_ready()  # noqa: SLF001
    if reason is not None:
        raise AgentError(reason)
    session = tools._session()  # noqa: SLF001
    if until == "contact" and not tools._can_feel(session):  # noqa: SLF001
        raise AgentError(NO_FEEL)
    side = arm if arm in ("left", "right") else None
    if camera in PICK_WRIST_SLOTS and not calibrated(tools, camera.split("_")[0]):
        raise AgentError(
            f"The {camera} camera isn't calibrated on this robot, so what it "
            "sees has no exact place. Use the overhead camera."
        )
    if text is not None:
        if not text.strip():
            raise AgentError("Say what to look for.")
        prompt, question = _which(tools, camera, text.strip(), number)
        if question is not None:
            return question
    else:
        seen_in = tools.last_look(camera)
        if box is not None:
            x1, y1, x2, y2 = (float(v) for v in box)
            a = tools._prompt_pixels(seen_in, min(x1, x2), min(y1, y2))  # noqa: SLF001
            b = tools._prompt_pixels(seen_in, max(x1, x2), max(y1, y2))  # noqa: SLF001
            prompt = Prompt(box=(a[0], a[1], b[0], b[1]))
        elif x is not None and y is not None:
            prompt = Prompt(
                point=tools._prompt_pixels(seen_in, float(x), float(y))  # noqa: SLF001
            )
        else:
            raise AgentError("Give a pixel, a box or a text for the target.")
    prompt = replace(prompt, flat=bool(flat))
    steps: list[str] = []
    look, packet = _frame(tools, camera)
    seen = perceive.estimate(tools, packet, prompt, UP)
    if seen.found and seen.box is not None:
        if isinstance(approach, str) and approach == "surface":
            # The face turned to the camera, not the thing's top.
            T = tools._torso_now()  # noqa: SLF001
            if T is not None:
                way = (T @ look.T_scene_cam)[:3, 3] - np.asarray(seen.top)
                for _ in range(3):
                    # From the first guess, its own face leads to its normal.
                    square = perceive.estimate(tools, packet, prompt, way)
                    if not square.found or square.box is None:
                        break
                    seen, way = square, np.asarray(square.normal)
        back = way_back(approach, seen)
        if not np.allclose(back, UP):
            # Its near face and narrow side as they are from that way.
            seen = perceive.estimate(tools, packet, prompt, back)
    if not seen.found or seen.box is None:
        raise AgentError(
            f"The {camera} camera doesn't show {prompt.describe()} with a place. "
            "Nothing moved. Look again."
        )
    at = np.asarray(seen.top, np.float64)
    if side is None:
        own = camera.split("_")[0] if camera in PICK_WRIST_SLOTS else None
        side = own or ("left" if float(at[1]) >= 0 else "right")
    # What that arm's aim is off by, for a place its own camera didn't give.
    eyes = getattr(tools, "_sight", None)
    if camera != f"{side}_arm":
        known = None if eyes is None else eyes.aim(side)
        known = tools.learned_offset(side) if known is None else known
        at = at if known is None else at + np.asarray(known, np.float64)
    seen_at = at
    if camera == HEAD_SLOT:
        # The overhead camera has heights a centimetre or so off, per arm.
        at = at + UP * tools.head_offset(side)
    tip, quaternion = tools._tip(session, side)  # noqa: SLF001
    # A gripper that holds nothing, lined up from above to close on it: what a
    # pick needs. It leans and opens as a pick's does.
    free = tools.holds(side)[0] == "no"
    chosen = None
    rotation = _turned(seen, back, quaternion, turn)
    usual = (approach, point, turn) == ("above", "fingertips", "across")
    if free and usual:
        chosen = _as_pick(tools, session, side, seen, seen_at, rotation[:, 0])
    if chosen is not None:
        if camera == HEAD_SLOT:
            chosen = tools._raised(chosen)  # noqa: SLF001
        rotation = np.column_stack(quat_axes(chosen.grasp.grasp[1]))
    hold = Hold(
        back=rotation[:, 2],
        standoff=min(max(float(standoff_cm), 0.0), 50.0) / 100.0,
        rotation=rotation,
        point=held_point(tools, session, side, point),
        offset=np.asarray(_three(offset_cm), np.float64) / 100.0,
    )
    q = axes_quat(*rotation.T)
    opening = None
    if chosen is not None:
        opening = tools._pick_opening(session, chosen)  # noqa: SLF001
    goal = hold.tip(at)
    tools._lined.pop(side, None)  # noqa: SLF001
    far = float(np.linalg.norm(np.asarray(tip, np.float64) - goal))
    moved = far > SERVO_ACROSS_M or _angle(quaternion, rotation) > SERVO_TURN_DEG
    if moved:
        if chosen is not None:
            tools._check_support(chosen)  # noqa: SLF001
        first = hold.tip(at, max(hold.standoff, STANDOFF_M))
        tools.move_to(side, [float(v) for v in first], q, grip=opening)
        steps.append("moved there on a planned path, clear of what is in the way")
    elif opening is not None:
        tools.open_for(side, opening)
    # The camera for the rest: the arm's own when it shows the thing.
    watching, follow = camera, Prompt(box=tuple(seen.box), flat=bool(flat))
    if camera != f"{side}_arm":
        close = _in_wrist(tools, side, seen, at, back, bool(flat))
        if isinstance(close, str):
            steps.append(f"followed it in the {camera} camera: {close}")
        else:
            follow, place = close
            watching = f"{side}_arm"
            # Its depth, from this near, is good to a millimetre or two, and
            # in the arm's own frame: the place is this camera's altogether.
            at = place
            steps.append(f"followed it in the {watching} camera")
    else:
        if moved:
            # The view changed: the box is where it was before the move.
            again = at_point(tools, side, at, seen.width_m)
            if again is None:
                raise AgentError(
                    f"The {camera} camera lost it on the way. The gripper is near "
                    "it. Look again."
                )
            follow = replace(again, flat=bool(flat))
        steps.append(f"followed it in the {watching} camera")
    goal = hold.tip(at)
    limits: dict[str, Any] = {}
    if until == "follow":
        wait = min(max(float(seconds), 1.0), FOLLOW_MAX_S)
        limits = {"follow_s": wait, "max_shift_m": FOLLOW_REACH_M}
    result = tools._run_servo(  # noqa: SLF001
        session,
        side,
        watching,
        follow,
        ServoTarget(approach=back, pose=(goal, rotation), rests=False),
        top=at,
        until="follow" if until == "follow" else "aligned",
        past_m=max(hold.past, 0.0),
        **limits,
    )
    out: dict[str, Any] = {"arm": side, "camera": watching, "steps": steps}
    out.update(result.summary())
    out["ok"] = bool(result.ok)
    if not result.ok:
        return out
    tip = np.asarray(tools._tip(session, side)[0], np.float64)  # noqa: SLF001
    if until == "contact":
        return _touch(tools, session, side, hold, q, tip, at, seen.width_m, out)
    if chosen is not None and float(np.linalg.norm(hold.offset)) < CENTRED_M:
        # The thing as it was followed.
        off = tip - hold.tip(np.asarray(chosen.grasp.point))
        chosen = _shifted(chosen, off)
        tools._lined[side] = _LinedUp(  # noqa: SLF001
            chosen=chosen, camera=watching, pixels=None, approach="above",
            learned=np.zeros(3), aligned=np.zeros(3), at=tip,
        )  # fmt: skip
        out["next"] = "The gripper is lined up and open. grasp picks it up from here."
    return out


def _three(value: Any) -> list[float]:
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError):
        raise AgentError("offset_cm is three numbers: forward, left, up.") from None
    return [x, y, z]


def _angle(quaternion: list[float], rotation: np.ndarray) -> float:
    """How far (degrees) a gripper turned ``quaternion`` is from ``rotation``."""
    now = np.column_stack(quat_axes(quaternion))
    c = (float(np.trace(rotation @ now.T)) - 1.0) / 2.0
    return math.degrees(math.acos(min(1.0, max(-1.0, c))))


def _as_pick(
    tools: RobotTools,
    session: Any,
    side: str,
    seen: Any,
    top: np.ndarray,
    closing: np.ndarray,
) -> _Chosen | None:
    """The pick from above of the thing ``seen`` at ``top``, or None for one
    the gripper can't close on."""
    width = max(float(seen.width_m), MIN_WIDTH_M * 1.01)
    if abs(float(closing @ np.asarray(seen.grasp_axis))) < 0.7:
        width = max(float(seen.length_m), width)
    stroke = tools.max_width(session, side)
    if stroke is not None and width > stroke:
        return None
    surface = tools.support_below(top, UP, float(seen.width_m))
    if surface is None:
        return None
    half = closing * width / 2.0
    return tools.grasp_at(top, top - half, top + half, arm=side, surface=surface)


def _touch(
    tools: RobotTools,
    session: Any,
    side: str,
    hold: Hold,
    q: list[float],
    tip: np.ndarray,
    at: np.ndarray,
    width: float,
    out: dict[str, Any],
) -> dict[str, Any]:
    """Go on in along the approach, slowly, until the fingertips feel a push.
    As far as the surface the thing stands on and :data:`~.feel.SEEK_M` past
    it, or :data:`PRESS_M` past its near face when none shows."""
    back = hold.back
    deep = tools.support_below(at, back, width)
    past = PRESS_M if deep is None else min(deep + feel.SEEK_M, PICK_MAX_IN_M)
    left = float((tip - hold.tip(at, 0.0)) @ back)
    felt: Any = None
    went: dict[str, Any] = {}
    # Quick to just before its face, then slow enough to stop on a light push.
    for height, speed in (
        (feel.LAST_UNKNOWN_M, feel.TOUCH_SPEED_M_S),
        (-past, feel.LAST_SPEED_M_S),
    ):
        if height >= left - 0.003:
            continue
        goal = tip - back * (left - height)
        went = tools.move_to(
            side, [float(v) for v in goal], q, reach=False, touch=True,
            feel_along=back, feel_after=felt, feel_force=feel.SLOW_FORCE_N,
            tip_speed=speed,
        )  # fmt: skip
        guard = tools._guard  # noqa: SLF001
        felt = None if guard is None else guard.feel
        if went.get("touched"):
            break
    now = np.asarray(tools._tip(session, side)[0], np.float64)  # noqa: SLF001
    out["went_in_cm"] = _cm(float((tip - now) @ back))
    out["ok"] = bool(went.get("touched"))
    if out["ok"]:
        out.update(result="contact", message="It touched, and stopped pushing.")
        out["steps"].append("went on in slowly until it felt a push")
    else:
        out.update(
            result="no_contact",
            message=f"It went {_cm(past)} cm past the near face of the thing and felt "
            "nothing.",
        )
    return out
