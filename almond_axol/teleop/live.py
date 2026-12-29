"""Live session settings: the knobs an operator can turn *while* teleop runs.

Launch-time configuration lives in :class:`~almond_axol.teleop.config.VRTeleopConfig`
and the control panel's saved settings (:mod:`almond_axol.serve.settings`).
This module is the small subset of it — plus a couple of robot parameters —
that is worth changing mid-session without restarting: the arm-control mode,
how a grip re-engages, how hard the grippers squeeze, reach scaling, speed.

The set is declared once, here, as :data:`LIVE_SETTINGS`; the schema (type,
range, label, help) is published to every client so the in-headset HUD and
the web control panel render the same controls generically and a new knob
is a one-line addition.

Wire protocol (over the VR server's WebSocket, any client):

- client → server ``{"type": "set", "key": "<key>", "value": <value>}``
  (a boolean key also takes ``"value": "toggle"``, flipped server-side)
- server → clients ``{"type": "settings", "value": {"schema": [...],
  "values": {"<key>": <value>, ...}}}`` — on connect (via
  ``VRServer.set_announce``) and after every change, so all clients converge
  on the server's state and a rejected request simply leaves the last
  announced value in place.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .core import VRTeleopCore

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiveSettingDef:
    """One live-adjustable setting, as published to clients.

    Attributes:
        key: Wire key; for ``source="core"`` also the :meth:`VRTeleopCore.set_live`
            key. ``gripper_torque`` is the one robot-side setting.
        label: Short control label (HUD space is tight: keep it to ~2 words).
        type: ``"boolean"`` toggle, ``"select"`` from ``options``, or a
            ``"number"`` stepped between ``min`` and ``max``.
        help: One sentence for the control panel's tooltip / HUD hint.
        options: Choices for ``"select"``.
        min / max / step: Range and increment for ``"number"``.
        unit: Display unit for ``"number"`` (``"Nm"``, ``"×"``, ``"rev/s"``…).
        source: ``"core"`` (applied through :meth:`VRTeleopCore.set_live`) or
            ``"robot"`` (applied to the robot object by :class:`LiveSettings`)
            or ``"head"`` (applied to the motorized head).
        group: The section the control panel files it under (``"Arms"``,
            ``"Haptics"``, ``"Box mode"``).
        requires: Key of a boolean setting this one only matters under; the
            control panel hides it while that setting is off.
    """

    key: str
    label: str
    type: Literal["boolean", "select", "number"]
    help: str
    options: tuple[str, ...] = ()
    min: float | None = None
    max: float | None = None
    step: float | None = None
    unit: str = ""
    source: Literal["core", "robot", "head"] = "core"
    group: str = "Arms"
    requires: str | None = None


LIVE_SETTINGS: tuple[LiveSettingDef, ...] = (
    LiveSettingDef(
        key="head_follow",
        label="Head follows you",
        type="boolean",
        help=(
            "Axol's head turns with your headset. Turn off to keep it looking "
            "straight ahead."
        ),
        source="head",
    ),
    LiveSettingDef(
        key="box_mode",
        group="Box mode",
        label="Box mode",
        type="boolean",
        help=(
            "One controller drives both arms as a parallel-gripper pair, "
            "following the hand's position and its full rotation (yaw, pitch "
            "and roll, about the pair's centre). The right thumbstick's "
            "forward/back sets the grip width while a grip leads and a "
            "quick stick tap switches the grasp; the rest of the sticks "
            "drive Jelly as usual, led or not (hold a click ~0.3 s for the "
            "lift). Also toggled by clicking both "
            "thumbsticks together. Switching engages at once: into box mode "
            "led by the lead hand, out of it with both arms."
        ),
    ),
    LiveSettingDef(
        key="box_lead_hand",
        group="Box mode",
        requires="box_mode",
        label="Box lead hand",
        type="select",
        options=("right", "left"),
        help=(
            "Which controller leads the pair when box mode is switched on. "
            "The other grip can still take the lead over."
        ),
    ),
    LiveSettingDef(
        key="box_grasp",
        group="Box mode",
        requires="box_mode",
        label="Box grasp",
        type="select",
        options=("straight", "flush"),
        help=(
            "straight: fingers point forward and the front of each fixed "
            "blade holds the box, in front of the grippers. flush: each "
            "gripper turns inward by the Angled yaw, and the plate's chamfer "
            "and the blade tip hold the box. Tap either thumbstick while a "
            "grip leads to switch."
        ),
    ),
    LiveSettingDef(
        key="box_flush_deg",
        group="Box mode",
        requires="box_mode",
        label="Angled yaw",
        type="number",
        min=0.0,
        max=90.0,
        step=0.5,
        unit="°",
        help=(
            "Parcel gripper: how far the angled (flush) grasp turns "
            "each gripper inward from parallel, about its plate's front edge "
            "(the chamfer is 39.2°). The plate stays at its open stop."
        ),
    ),
    LiveSettingDef(
        key="box_face_left",
        group="Box mode",
        requires="box_mode",
        label="Left face",
        type="select",
        options=("auto", "+x", "-x"),
        help=(
            "Which flat side of the left gripper faces the box in box mode. "
            "auto: whichever needs the smaller wrist turn. Pin it if the "
            "parcel gripper engages with its fixed blade toward the box or "
            "its motor cap down."
        ),
    ),
    LiveSettingDef(
        key="box_face_right",
        group="Box mode",
        requires="box_mode",
        label="Right face",
        type="select",
        options=("auto", "+x", "-x"),
        help="Same as Left face, for the right gripper.",
    ),
    LiveSettingDef(
        key="box_squeeze_torque",
        group="Box mode",
        requires="box_mode",
        label="Squeeze cap",
        type="number",
        min=0.0,
        max=20.0,
        step=0.5,
        unit="Nm",
        help=(
            "Box mode: hard cap on the shoulder torque that squeezes the box "
            "(shoulder_2 and shoulder_3, the joints a sideways push at the "
            "gripper loads) — an opt-in per-joint backstop under the squeeze "
            "force. Roughly the cap ÷ the shoulder's lever (0.3–0.65 m) in "
            "clamp force. It also slows any move toward the other arm, so "
            "0 (off, the default) unless you need it. Hardware only."
        ),
    ),
    LiveSettingDef(
        key="box_elbow_out",
        group="Box mode",
        requires="box_mode",
        label="Elbows out",
        type="number",
        min=0.0,
        max=90.0,
        step=5.0,
        unit="°",
        help=(
            "Box mode: how far out the elbows are held. 0 keeps them tucked "
            "beside the body and 90 holds them out level."
        ),
    ),
    LiveSettingDef(
        key="box_squeeze_lean",
        group="Box mode",
        requires="box_mode",
        label="Squeeze lean",
        type="number",
        min=0.0,
        max=3.0,
        step=0.1,
        unit="×",
        help=(
            "Box mode: leans each gripper's target into the box as the "
            "squeeze builds (about 1.3° per cm jogged past contact at 1×, "
            "from the arm model) so the clamp presses evenly on the blade's "
            "root and its tip instead of the face digging in while the tip "
            "lifts. Raise it if the tip still lifts as you squeeze, lower it "
            "if the face by the wrist lifts instead; 0 = off. Hardware only."
        ),
    ),
    LiveSettingDef(
        key="box_squeeze_trim",
        group="Box mode",
        requires="box_mode",
        label="Squeeze trim",
        type="number",
        min=0.0,
        max=15.0,
        step=1.0,
        unit="°",
        help=(
            "Box mode: on top of the lean, yaws the grippers further into the "
            "box while they press until the measured faces sit parallel to "
            "it — closes what backlash and wrist give the lean's model "
            "misses, so the tips clamp as hard as the roots on heavy boxes. "
            "This is the most it may add; 0 = off. Hardware only."
        ),
    ),
    LiveSettingDef(
        key="box_squeeze_force",
        group="Box mode",
        requires="box_mode",
        label="Squeeze force",
        type="number",
        min=0.0,
        max=40.0,
        step=1.0,
        unit="N",
        help=(
            "Box mode: cap on how hard each arm clamps the box (about 6 N "
            "per cm jogged past contact without one). Past it the targets "
            "are held at the cap's depth, both arms alike, at any pose. "
            "0 (off, the default) leaves the squeeze to the width you jog; "
            "try 8 N. Hardware only."
        ),
    ),
    LiveSettingDef(
        key="reengage",
        label="Re-engage",
        type="select",
        options=("clutch", "ramp"),
        help=(
            "What a grip does when an arm re-engages. clutch: the arm stays "
            "put and your hand's current pose becomes its origin (you match "
            "the arm). ramp: the arm eases out to where your hand is under "
            "the mapping from its previous engage (the arm matches you)."
        ),
    ),
    LiveSettingDef(
        key="hold_to_engage",
        label="Hold to engage",
        type="boolean",
        help=(
            "Grips as dead-man switches: an arm tracks only while its grip is "
            "held. Off: grips toggle each arm between tracking and frozen."
        ),
    ),
    LiveSettingDef(
        key="haptics",
        group="Haptics",
        label="Haptics",
        type="boolean",
        help=(
            "Vibrates a controller while its arm is engaged and pushes on "
            "something. Off: no vibration at all."
        ),
    ),
    LiveSettingDef(
        key="haptic_near",
        group="Haptics",
        requires="haptics",
        label="Body ticks",
        type="boolean",
        help="Ticks a controller, faster as its arm gets close to Axol's body.",
    ),
    LiveSettingDef(
        key="haptic_torque",
        group="Haptics",
        requires="haptics",
        label="Haptic push",
        type="number",
        min=0.0,
        max=30.0,
        step=1.0,
        unit="Nm",
        help=(
            "Unexpected joint torque at which a controller starts to rumble. "
            "Raise it if normal moves rumble. 0 turns the rumble off. "
            "Hardware only."
        ),
    ),
    LiveSettingDef(
        key="gripper_torque",
        label="Grip force",
        type="number",
        min=0.1,
        max=3.0,
        step=0.1,
        unit="Nm",
        help=(
            "Peak gripper torque on both hands — how hard a closed gripper "
            "squeezes. Hardware only."
        ),
        source="robot",
    ),
    LiveSettingDef(
        key="position_multiplier",
        label="Reach scale",
        type="number",
        min=0.5,
        max=2.0,
        step=0.1,
        unit="×",
        help=(
            "How far the arm moves per unit of hand motion. Above 1 extends "
            "reach beyond your own; below 1 gives finer control."
        ),
    ),
    LiveSettingDef(
        key="teleop_max_vel",
        label="Arm speed",
        type="number",
        min=0.1,
        max=1.5,
        step=0.1,
        unit="rev/s",
        help=(
            "Joint velocity cap while tracking. Lower it for a careful, "
            "slow-motion session; the arm then lags a fast hand instead of "
            "following it."
        ),
    ),
)

_DEFS = {d.key: d for d in LIVE_SETTINGS}

# Joint velocities are configured in rad/s but shown in rev/s (the unit the
# rest of the docs use for teleop_max_vel).
_RAD_PER_REV = 6.283185307179586


class LiveSettings:
    """Applies and publishes the live session settings for one teleop run.

    Owns no state of its own: values are read back from the core / robot on
    every publish, so the announced snapshot can never drift from what the
    control loops actually use.

    Args:
        core: The session's :class:`VRTeleopCore` (mode switches, config).
        robot: The robot object (``left`` / ``right`` ``AxolArm`` attributes
            with an ``_arm_config`` carry the gripper torque limit; anything
            else — the sim — hides the robot-side settings).
        publish: Callback ``(snapshot: dict) -> None`` that ships the
            ``settings`` message to clients and stores it for late joiners.
        head: The session's motorized head, or ``None``, which hides its
            setting.
    """

    def __init__(
        self,
        core: VRTeleopCore,
        robot: object,
        publish: Callable[[dict[str, Any]], None],
        head: Any = None,
    ) -> None:
        self._core = core
        self._robot = robot
        self._publish = publish
        self._head = head

    def set_robot(self, robot: object) -> None:
        """Attach (or swap) the robot the robot-side settings act on.

        For adapters that receive the robot after construction; re-announces
        so clients pick up the newly available knobs.
        """
        self._robot = robot
        self.announce()

    def set_head(self, head: Any) -> None:
        """Attach or drop (``None``) the motorized head, and re-announce."""
        self._head = head
        self.announce()

    # -- Robot-side accessors ----------------------------------------------

    def _arms(self) -> list[Any]:
        arms = []
        for side in ("left", "right"):
            arm = getattr(self._robot, side, None)
            if arm is not None and getattr(arm, "_arm_config", None) is not None:
                arms.append(arm)
        return arms

    def _has_gripper_torque(self) -> bool:
        return any(
            getattr(a._arm_config, "gripper", None) is not None for a in self._arms()
        )

    def _has_spring_caps(self) -> bool:
        # The squeeze cap rides the realtime core's command tuples; only a
        # robot that can carry it (the hardware Axol, not the sim) shows the knob.
        return callable(getattr(self._robot, "set_spring_caps", None))

    def _hidden(self, d: LiveSettingDef) -> bool:
        if d.key == "head_follow":
            return self._head is None
        if d.key.startswith("box_") and not self._core.box_available:
            # Box mode exists only with the parcel gripper.
            return True
        if d.key == "gripper_torque":
            return not self._has_gripper_torque()
        if d.key == "box_squeeze_torque":
            return not self._has_spring_caps()
        if d.key == "haptic_torque":
            # The rumble reads torque feedback, which only the hardware has.
            return not callable(getattr(self._robot, "torque_residuals", None))
        if d.key in ("box_squeeze_lean", "box_squeeze_trim", "box_squeeze_force"):
            # The lean reads the arms' measured joints and stiffness; only
            # a robot with AxolArm sides (the hardware Axol) has them.
            return getattr(getattr(self._robot, "left", None), "kp", None) is None
        return False

    # -- Public API ----------------------------------------------------------

    def schema(self) -> list[dict[str, Any]]:
        """The settings available in *this* session (robot-side ones only on hardware)."""
        out = []
        for d in LIVE_SETTINGS:
            if self._hidden(d):
                continue
            entry = asdict(d)
            entry.pop("source")
            entry["options"] = list(d.options)
            out.append(entry)
        return out

    def values(self) -> dict[str, Any]:
        """Current value of every published setting, in wire units."""
        vals: dict[str, Any] = {}
        for d in LIVE_SETTINGS:
            if self._hidden(d):
                continue
            if d.key == "head_follow":
                vals[d.key] = bool(self._head.follow)
            elif d.key == "gripper_torque":
                arms = [a for a in self._arms() if a._arm_config.gripper is not None]
                if not arms:
                    continue
                vals[d.key] = round(float(arms[0]._arm_config.gripper.torque_limit), 2)
            elif d.key == "teleop_max_vel":
                vals[d.key] = round(
                    float(self._core.live_value(d.key)) / _RAD_PER_REV, 2
                )
            else:
                v = self._core.live_value(d.key)
                vals[d.key] = round(float(v), 3) if isinstance(v, float) else v
        return vals

    def snapshot(self) -> dict[str, Any]:
        """``{"schema": [...], "values": {...}}`` as sent to clients."""
        return {"schema": self.schema(), "values": self.values()}

    def announce(self) -> None:
        """Publish the current snapshot (startup, connect, after a change)."""
        self._publish(self.snapshot())

    def apply(self, key: str, value: Any) -> None:
        """Validate and apply one ``set`` request, then publish.

        A boolean setting also accepts the value ``"toggle"``, flipped
        against the *server's* current value — for controller gestures (both
        thumbsticks clicked = box mode) whose client-side mirror may lag the
        server by a round trip, so a repeated gesture can never re-send a
        stale state.

        Raises ``KeyError`` / ``ValueError`` for an unknown key or an
        out-of-range value (the server logs and drops the request).
        """
        d = _DEFS.get(key)
        if d is None:
            raise KeyError(f"unknown live setting {key!r}")
        if self._hidden(d):
            raise ValueError(f"{d.key} is not adjustable on this robot")
        if d.type == "boolean" and value == "toggle":
            coerced = not bool(self.values().get(d.key))
        else:
            coerced = self._coerce(d, value)
        if d.key == "head_follow":
            self._head.set_follow(coerced)
            self.announce()
            return
        if d.key == "gripper_torque":
            arms = [a for a in self._arms() if a._arm_config.gripper is not None]
            for arm in arms:
                # Read on every gripper command (see AxolArm.motion_control),
                # so the new cap applies from the next control tick.
                arm._arm_config.gripper.torque_limit = coerced
            _logger.info("Gripper torque limit set to %.2f Nm", coerced)
            self.announce()
            return
        if d.key == "teleop_max_vel":
            coerced = coerced * _RAD_PER_REV
        # Applied on the IK thread at the next frame; the core's
        # broadcast_mode callback (wired to on_changed) re-announces then.
        self._core.set_live(d.key, coerced)

    def on_changed(self, key: str, value: Any) -> None:
        """Core change notification (``VRTeleopCore`` ``broadcast_mode``)."""
        del key, value  # the snapshot is re-read in full
        self.announce()

    @staticmethod
    def _coerce(d: LiveSettingDef, value: Any) -> Any:
        if d.type == "boolean":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "on", "yes")
            return bool(value)
        if d.type == "select":
            if value not in d.options:
                raise ValueError(
                    f"{d.key} must be one of {list(d.options)}, not {value!r}"
                )
            return str(value)
        try:
            num = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{d.key} needs a number, not {value!r}") from exc
        if d.min is not None and num < d.min - 1e-9:
            raise ValueError(f"{d.key} below minimum {d.min}: {num}")
        if d.max is not None and num > d.max + 1e-9:
            raise ValueError(f"{d.key} above maximum {d.max}: {num}")
        return round(num, 4)
