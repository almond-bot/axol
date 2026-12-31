"""FastAPI application for ``axol serve``.

Exposes a tiny JSON API the web control panel uses to list commands, launch
and stop sessions, and stream logs over a WebSocket. When a built web bundle
is available it is served too, with SPA-style fallback to ``index.html``.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import math
import os
import secrets
import socket
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from ..constants import (
    ARM_JOINTS,
    CAN_LEFT,
    CAN_MANTIS_LEFT,
    CAN_MANTIS_RIGHT,
    CAN_RIGHT,
    URDF_PATH,
)
from ..motor.errors import MotorError
from ..robot import lift_firmware, mantis_firmware, safety_firmware
from ..robot.safety import SafetyError
from ..settings import resolve_robot_model
from ..utils import adb, ports
from ..utils.can_channels import require_distinct_axol_channels, require_mantis_channels
from ..utils.certs import ACCEPT_PAGE_HTML
from ..utils.state_files import mark_privileged_service
from ..utils.sudo import prime_sudo
from .battery_link import BatteryLink
from .brain_link import Activity, BrainLink
from .bundle_upload import BundleStore, UploadError
from .commands import (
    COMMANDS,
    NoSuggestionProvider,
    check_strict_fields,
    command_specs,
    field_suggestions,
    flag_default,
    flag_enabled,
    flag_value,
    get_schema,
    is_robot_free,
    normalize_boolean_args,
    operation_ids,
    safety_flags,
)
from .jelly_link import JELLY_DEVICES, JellyLink, device_presence
from .lidar_link import DEFAULT_POINTS, LidarHub, MapInUseError, lidar_configured
from .manager import Session, SessionManager
from .origins import OriginGuard
from .ready import (
    MSG_UNEXPECTED,
    TELEOP_ARGS,
    ReadyHooks,
    ReadyKeeper,
    TeleopPhase,
    streaming_camera_spec,
)
from .robot_link import (
    STATE_CONNECTED,
    STATE_DISCONNECTED,
    STATE_ERROR,
    RobotLink,
    scoped_motor_faults,
)
from .runner import OperationRunner, prove_motors_torque_free
from .safety_link import SafetyLink
from .scene_link import SceneHub
from .settings import SettingsStore, advanced_schema, settings_schema
from .sockets import (
    _stream_until_disconnect,
    clear_process_hubs,
    lidar_socket,
    scene_socket,
    set_process_hubs,
)
from .telemetry import DiagnosticsRunStore, TelemetryHub
from .update import SelfUpdater

_logger = logging.getLogger(__name__)

# Grace between acknowledging a host shutdown/restart and running it, so the
# response reaches the panel before the server goes down with the host.
_HOST_POWER_DELAY_S = 0.5
# Least time (s) between automatic re-checks of a hardware-cleanup lockout,
# run while the control panel polls /api/op/status.
_LOCKOUT_RECHECK_S = 3.0
# How long the keep-ready supervisor waits for a just-connected link's first
# complete motor survey (the start gate refuses an older one).
_KEEP_READY_SURVEY_WAIT_S = 5.0
_KEEP_READY_SILENT = "Axol isn't answering. Turn on its power."
_KEEP_READY_SOME_SILENT = "Some of Axol's motors aren't answering. Check their power."
_KEEP_READY_NO_LINK = "Axol could not connect. Check its power and its USB cable."
# How long the keeper waits after stopping its idle Teleop for something else.
_FREE_ROBOT_HOLD_S = 15.0


class RunRequest(BaseModel):
    command: str
    args: dict[str, Any] = {}


class DiagnosticsRunRequest(BaseModel):
    """Launch a catalog command as a *diagnostics run*: the session is wrapped
    in a persisted run record with the telemetry observed while it ran."""

    command: str
    args: dict[str, Any] = {}


class OpStartRequest(BaseModel):
    """Start one of the four in-process core operations.

    ``cameras`` (optional) carries the local ZED camera setup for teleop /
    collect-data / run-policy, e.g.::

        {
          "serials": {"overhead": 41234567, "left_arm": ..., "right_arm": ...},
          "mantis_serials": {"overhead": ..., "left_arm": ..., "right_arm": ...},
          "stream_resolution": "HD1200",   # capture res → headset; "off" disables
          "record_resolution": "SVGA",     # dataset downscale; "off" disables
          "stream": {"overhead": "both", "left_arm": true},   # per-slot headset
          "record": {"overhead": "left", "left_arm": false}   # per-slot dataset
        }

    ``mantis_serials`` is a separate head/wrist camera assignment used whenever the
    run's ``mantis`` flag is on (the panel sets it from its system-wide device
    switch); Axol continues to use ``serials``. Missing Mantis slots fall back
    to ``serials`` for older saved setups; an explicit empty string unassigns
    the slot for Mantis only.
    The ``stream`` / ``record`` maps decide per camera whether it takes part in
    each branch: ``false`` opts a camera out, ``true`` opts a mono camera in, and
    an eye name (``"both"`` / ``"left"`` / ``"right"``) opts a stereo camera in
    with that eye selection. The runner folds all of this into the operation's
    config (serials, capture/record resolution, per-camera stream/record enable,
    per-eye selection). Whether a slot is stereo is auto-detected from its
    serial, not passed in. The legacy ``"resolution"`` key is still accepted as
    the streaming resolution. Teleop started without ``cameras`` runs with
    the saved spec, at the default streaming resolution where the saved one
    is off; a camera opted out of streaming stays out.

    ``prepare`` asks the server to get the hardware ready first: identify the
    CAN hardware, connect Axol and wait for its motor survey, and connect
    Jelly. A step that fails answers 409 with the reason and starts nothing.
    It is ignored for a sim or Mantis run.

    A Teleop Start while Teleop runs on Axol: one that asks for the same run
    is answered with it (turning its motors on when it asks for them on and
    they are off). One that asks for another run stops the running Teleop
    if its motors are off and starts what was asked; with them on it is
    refused.
    """

    op: str
    args: dict[str, Any] = {}
    cameras: dict[str, Any] | None = None
    prepare: bool = False


class JogPoseRequest(BaseModel):
    position: list[float]
    quaternion: list[float]


class JogPlanRequest(BaseModel):
    """One arm's target (``arm``, ``position``, ``quaternion``), or a target
    per arm in ``targets`` to move both together. ``avoidScene`` keeps the
    arms clear of the 3D scene while it runs."""

    arm: Literal["left", "right"] | None = None
    position: list[float] | None = None
    quaternion: list[float] | None = None
    targets: dict[Literal["left", "right"], JogPoseRequest] | None = None
    avoidScene: bool = True
    # An opening (0 closed to 1 open) per gripper to move to during the move.
    grips: dict[Literal["left", "right"], float] | None = None
    # When one arm can't reach its target, plan a lift and base move first.
    reach: bool = False


class JogGripRequest(BaseModel):
    arm: Literal["left", "right"]
    opening: float


class AgentKeyRequest(BaseModel):
    key: str
    # Whose key it is ("anthropic" or "openai"); None: told from the key.
    provider: str | None = None


class AgentSettingsRequest(BaseModel):
    model: str | None = None
    effort: str | None = None


class AgentNoteRequest(BaseModel):
    topic: str
    text: str


class AgentScriptApproveRequest(BaseModel):
    # The contents the operator read (sha256); approval fails if it changed.
    sha: str


class AgentScriptRunRequest(BaseModel):
    inputs: dict[str, Any] | None = None


class JogRestRequest(BaseModel):
    # Go around the 3D scene (the Avoid scene switch).
    avoidScene: bool = True


class JogExecuteRequest(BaseModel):
    id: int


class RobotConnectRequest(BaseModel):
    """Optional CAN interface selection for a robot-link connect.

    ``channelsSet`` distinguishes "connect with the stored/default interfaces"
    (an empty body) from an explicit selection. A ``None`` channel disables
    that arm, so a single non-Axol-hub adapter can drive one arm only. The
    Axol and Mantis selections are persisted independently. Selecting or
    swapping the rig's hub channels therefore cannot overwrite the robot's
    channels, and the next Mantis teleop/collection run uses the same map.
    """

    leftChannel: str | None = None
    rightChannel: str | None = None
    channelsSet: bool = False
    profile: Literal["axol", "mantis"] = "axol"
    # Old clients omit this and therefore remain explicit/manual connects.
    # Browser startup sets it so a successful manual Disconnect can remain
    # authoritative across every tab connected to this serve process.
    automatic: bool = False


class BatteryPackRef(BaseModel):
    address: str
    name: str | None = None


class BatteryPairRequest(BaseModel):
    packs: list[BatteryPackRef]


class JellyConnectRequest(BaseModel):
    """Connect one of Jelly's idle links (the wheel bus or the lift controller).

    ``automatic`` marks a browser's startup connect so a manual Disconnect of
    that device stays authoritative across every tab until the operator
    connects it again by hand.
    """

    automatic: bool = False


class SettingsUpdateRequest(BaseModel):
    """Partial update of the shared robot settings (serve/settings.py).

    ``values`` merges per canonical dotted key (``null`` resets a key to its
    default); ``cameras`` replaces the stored camera spec wholesale. Omitted
    sections are left untouched.
    """

    values: dict[str, Any] | None = None
    cameras: dict[str, Any] | None = None
    # Distinguish "clear the cameras" (null) from "don't touch them" (omitted).
    camerasSet: bool = False
    # Pre-v2 panels kept the Advanced tree in its own map; still accepted and
    # merged into ``values`` under the canonical keys.
    advanced: dict[str, Any] | None = None


class UpdateStartRequest(BaseModel):
    """Which update to apply.

    ``channel`` switches the install to the latest release, the main branch
    or (``"branch"`` with ``branch``) another branch; omitted, the update
    stays on the installed channel.
    """

    channel: Literal["release", "main", "branch"] | None = None
    branch: str | None = Field(default=None, max_length=200)
    # Install the uploaded offline bundle (Install from file) instead.
    bundle: bool = False


class BundleUploadRequest(BaseModel):
    """Start (or resume) uploading an offline bundle of ``size`` bytes."""

    name: str
    size: int


class BundleCheckRequest(BaseModel):
    """Accept a bundle older than the installed version."""

    allowOlder: bool = False


class OpStopRequest(BaseModel):
    """What a Stop does with the arms (teleop only).

    ``ask``: when the arms are away from rest, stop nothing and answer
    ``{"needsChoice": true}`` so the panel can ask the operator; otherwise
    stop with the default park. ``rest`` parks the arms, ``hold`` leaves the
    motors holding the arms where they are. Omitted: the default park.
    """

    arms: Literal["ask", "rest", "hold"] | None = None


class MotorsRequest(BaseModel):
    """Turn the arm motors of the running Teleop on or off."""

    on: bool


class EpisodeRequest(BaseModel):
    """A control command for the running op, as named in its own snapshot.

    ``run-policy`` takes ``start`` | ``s`` | ``r`` | ``q``; ``collect-data``
    takes ``start`` | ``s`` | ``r`` | ``continue`` | ``meta <text>`` (the
    episode's own metadata); ``waypoints`` takes
    ``record`` | ``undo`` | ``clear`` | ``grip-left`` | ``grip-right`` |
    ``play`` | ``stop`` | ``quit``. A managed Mantis bridge also accepts
    ``bridge-reset``. The panel sends back whatever the operation published
    in ``controls`` plus that bridge action.
    """

    command: str


class ProximityRequest(BaseModel):
    """Disable (default) or restore the headset's proximity sensor over adb.

    Disabling keeps the Quest awake with nobody wearing it, so headless
    sessions driven from the panel don't die when the headset is set down.
    """

    disabled: bool = True


class EpisodeTaskRequest(BaseModel):
    """Rename one saved episode's task (the dataset preview's task editor)."""

    repoId: str
    task: str


class MotorConfigWriteRequest(BaseModel):
    """One configuration parameter to write on a motor (the parameter editor).

    ``allowProtected`` is the explicit confirmation a protected parameter
    (factory, calibration, bus identity) needs before it is written.
    """

    param: str
    value: float
    allowProtected: bool = False


class SessionInputRequest(BaseModel):
    """A line written to a session's stdin (answers an interactive prompt).

    Empty ``line`` (the default) sends a bare newline — i.e. "press Enter".
    """

    line: str = ""


# Ports the launched commands expose on the serve host.
_VIEWER_PORT = 8002  # viser sim 3D viewer
_VR_PORT = ports.VR_PORT  # VR teleop WebSocket server (shared with the adb tunnel)
# What this host supports, for a newer web bundle talking to an older host:
# the merged Teleop page and the fused 3D scene (``/api/scene/ws``).
FEATURES = ("teleop-page", "scene")


def _zed_sdk_installing() -> bool:
    from ..cli.zed.sdk import installing  # noqa: PLC0415 - loads the whole CLI

    return installing()


def _lan_ip() -> str:
    """Best-effort LAN IP of this machine (the one a headset/peer can reach)."""
    from ..utils.network import local_ip

    return local_ip()


# ARPHRD_CAN in /sys/class/net/<iface>/type — identifies CAN interfaces.
_ARPHRD_CAN = "280"

# The idle link surveys once per second.  A lift-cycle launch consumes its
# arm/capability snapshot as a physical-hardware interlock, so more than three
# missed survey intervals is stale rather than evidence that the requested
# hardware is still attached.
_ROBOT_SURVEY_MAX_AGE_S = 3.0


def _lift_cycle_link_error(
    status: dict[str, Any], args: dict[str, Any], *, now: float | None = None
) -> str | None:
    """Explain why the idle Axol survey cannot authorize ``diag.lift-cycle``."""
    if status.get("profile") != "axol":
        return "Lift cycle requires a connected Axol hardware profile."
    if status.get("state") != "connected" or not status.get("connected"):
        return "Connect the Axol robot link before starting Lift cycle."

    last_ping = status.get("lastPing")
    current = time.time() if now is None else now
    if (
        isinstance(last_ping, bool)
        or not isinstance(last_ping, (int, float))
        or not math.isfinite(float(last_ping))
        or not 0 <= current - float(last_ping) <= _ROBOT_SURVEY_MAX_AGE_S
    ):
        return (
            "The Axol robot survey is stale; reconnect the robot link and wait "
            "for fresh motor status before starting Lift cycle."
        )

    left_selected = not flag_enabled(args.get("no_left"))
    right_selected = not flag_enabled(args.get("no_right"))
    if not left_selected and not right_selected:
        return "Lift cycle must select at least one Axol arm."
    left = args.get("left_channel", CAN_LEFT) if left_selected else None
    right = args.get("right_channel", CAN_RIGHT) if right_selected else None
    try:
        selected = require_distinct_axol_channels((left, right))
    except ValueError as exc:
        return str(exc)
    if (left_selected and selected[0] is None) or (
        right_selected and selected[1] is None
    ):
        return "Lift cycle must assign a CAN channel to every selected Axol arm."
    reported_channels = status.get("channels")
    active = (
        (
            reported_channels.get("left"),
            reported_channels.get("right"),
        )
        if isinstance(reported_channels, dict)
        else (None, None)
    )
    selected_mismatches = (left_selected and active[0] != selected[0]) or (
        right_selected and active[1] != selected[1]
    )
    if selected_mismatches:
        return (
            "Lift cycle's selected arm channels do not match the connected Axol "
            f"survey (selected left={selected[0] or 'disabled'}, "
            f"right={selected[1] or 'disabled'}; connected "
            f"left={active[0] or 'disabled'}, right={active[1] or 'disabled'}). "
            "Reconnect with the requested arm mapping before starting."
        )

    return None


_ROM_COMMANDS = frozenset({"diag.arm-cycle", "diag.arm-cycle-release"})


def _survey_timestamp_is_fresh(last_ping: Any, *, now: float | None = None) -> bool:
    """Whether a link timestamp is recent enough to authorize physical motion."""
    current = time.time() if now is None else now
    return not (
        isinstance(last_ping, bool)
        or not isinstance(last_ping, (int, float))
        or not math.isfinite(float(last_ping))
        or not 0 <= current - float(last_ping) <= _ROBOT_SURVEY_MAX_AGE_S
    )


def _motor_survey_error(
    status: dict[str, Any],
    *,
    expected_profile: str | None = None,
    now: float | None = None,
) -> str | None:
    """Require a connected, recent survey for any impending motor motion."""
    profile = status.get("profile")
    profile_label = str(expected_profile or profile).capitalize()
    if expected_profile is not None and profile != expected_profile:
        return (
            f"Connect the {profile_label} robot link before starting; the idle "
            f"link currently represents {str(profile).capitalize() or 'another profile'}."
        )
    if status.get("state") != "connected" or not status.get("connected"):
        return f"Connect the {profile_label} robot link before starting motor motion."
    if not _survey_timestamp_is_fresh(status.get("lastPing"), now=now):
        return (
            f"The {profile_label} robot survey is stale; reconnect the robot link "
            "and wait for fresh motor status before starting."
        )
    return None


def _channel_override(args: dict[str, Any], key: str) -> str | None:
    """Return a meaningful explicit channel value, preserving ``"null"``."""
    if key not in args or args[key] is None:
        return None
    text = str(args[key]).strip()
    return text or None


def _prepare_two_side_motor_args(
    args: dict[str, Any],
    active: tuple[str | None, str | None],
    *,
    command_label: str,
    validate_overrides: bool = True,
) -> str | None:
    """Bind a two-arm command to the surveyed buses, deriving omitted sides."""
    selected = 0
    for index, side in enumerate(("left", "right")):
        channel_key = f"{side}_channel"
        skip_key = f"no_{side}"
        surveyed = active[index]
        override = _channel_override(args, channel_key)
        if validate_overrides and override is not None and override != surveyed:
            return (
                f"{command_label}'s {side} CAN channel override ({override}) does "
                f"not match the connected survey ({surveyed or 'disabled'}). "
                "Reconnect with the requested mapping before starting."
            )

        skip = flag_enabled(args.get(skip_key))
        if surveyed is None:
            if not validate_overrides and override is not None:
                if not skip:
                    selected += 1
                continue
            args.pop(channel_key, None)
            if skip_key in args and not skip:
                return (
                    f"{command_label} selected the {side} side, but the connected "
                    f"survey has no {side} CAN channel."
                )
            args[skip_key] = True
            continue

        # The subprocess must use the exact interface the idle link just surveyed,
        # including custom adapters. An explicit skip still wins and leaves that
        # surveyed side untouched.
        if override is None:
            args[channel_key] = surveyed
        if not skip:
            selected += 1

    if selected == 0:
        return f"{command_label} must select at least one connected side."
    return None


# Per-motor tools that also serve a motor outside the arms, on a test stand:
# with --channel naming a bus that no arm uses, they skip the arm survey.
_OFF_ARM_MOTOR_COMMANDS = frozenset({"motor.set-zero-pos"})


def _arm_channels(status: dict[str, Any]) -> set[str]:
    """Every CAN interface an arm or a Mantis may be on."""
    channels = {CAN_LEFT, CAN_RIGHT, CAN_MANTIS_LEFT, CAN_MANTIS_RIGHT}
    reported = status.get("channels")
    if isinstance(reported, dict):
        channels |= {str(v) for v in reported.values() if v}
    return channels


def _off_arm_motor_launch(
    command_id: str, args: dict[str, Any], status: dict[str, Any]
) -> bool:
    """A launch on the head, or on a CAN interface that belongs to no arm.

    Guided zeroing walks a whole arm, so it never qualifies. A channel that
    any arm uses, or one of the hub's arm interface names, keeps the arm
    survey and fault gate, so this can never skip them for arm hardware.
    """
    if command_id not in _OFF_ARM_MOTOR_COMMANDS:
        return False
    if flag_enabled(args.get("head")):
        # The motorized head is on a bus of its own. The command refuses the
        # arms' interfaces, and an arm picked alongside it.
        channel = str(args.get("channel") or "").strip()
        return not channel or channel not in _arm_channels(status)
    if args.get("guided"):
        return False
    if str(args.get("arm") or "").strip():
        return False
    channel = str(args.get("channel") or "").strip()
    if not channel:
        return False
    return channel not in _arm_channels(status)


def _prepare_motor_launch_args(
    command_id: str,
    status: dict[str, Any],
    args: dict[str, Any],
    *,
    now: float | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Validate and bind one motor subprocess to the latest idle-link survey.

    Browser-provided profile/channel fields are a convenience, not a safety
    boundary. This pass runs for both launch endpoints while the shared launch
    reservation is held, before the link releases its CAN sockets.
    """
    prepared = dict(args)
    profile = status.get("profile")
    profile_label = str(profile).capitalize() if profile else "Robot"
    survey_error = _motor_survey_error(status, now=now)
    if survey_error is not None:
        return prepared, survey_error

    reported = status.get("channels")
    raw_channels = (
        (reported.get("left"), reported.get("right"))
        if isinstance(reported, dict)
        else (None, None)
    )
    try:
        if profile == "mantis":
            active: tuple[str | None, str | None] = require_mantis_channels(
                raw_channels
            )
        elif profile == "axol":
            active = require_distinct_axol_channels(raw_channels)
        else:
            return prepared, "The connected robot survey has an unknown profile."
    except ValueError as exc:
        return prepared, f"The connected robot survey is unsafe: {exc}"

    if command_id in _ROM_COMMANDS:
        requested_target = prepared.get("target")
        if requested_target is not None and str(requested_target).strip():
            requested = str(requested_target).strip().lower()
            if requested != profile:
                return (
                    prepared,
                    f"Arm cycle target {requested!r} does not match the connected "
                    f"{profile_label} profile.",
                )
        prepared["target"] = profile

        raw_joints = prepared.get("joints")
        joint_names = (
            {
                part.strip().lower()
                for part in str(raw_joints).split(",")
                if part.strip()
            }
            if raw_joints is not None and str(raw_joints).strip()
            else set()
        )
        if profile == "mantis":
            if joint_names and joint_names != {"gripper"}:
                return (
                    prepared,
                    "On Mantis, the arm cycle supports only the gripper joint.",
                )
            prepared["joints"] = "gripper"
        elif status.get("hasGripper") is False:
            if "gripper" in joint_names:
                return (
                    prepared,
                    "The connected Axol survey has no grippers; remove gripper "
                    "from the arm cycle joint selection.",
                )
            if not joint_names:
                prepared["joints"] = ",".join(joint.value for joint in ARM_JOINTS)

        error = _prepare_two_side_motor_args(
            prepared,
            active,
            command_label="Arm cycle",
        )
        return prepared, error

    if command_id == "diag.lift-cycle":
        error = _prepare_two_side_motor_args(
            prepared,
            active,
            command_label="Lift cycle",
            validate_overrides=False,
        )
        if error is None:
            error = _lift_cycle_link_error(status, prepared, now=now)
        return prepared, error

    if command_id == "motor.set-zero-pos":
        arm = str(prepared.get("arm") or "").strip().lower()
        if arm not in ("left", "right"):
            return prepared, "Set zero position requires a left or right arm."
        channel = active[0 if arm == "left" else 1]
        override = _channel_override(prepared, "channel")
        if override is not None and override != channel:
            return (
                prepared,
                f"Set zero position's {arm} CAN channel override ({override}) "
                f"does not match the connected survey ({channel or 'disabled'}).",
            )
        if channel is None:
            return (
                prepared,
                f"The connected survey has no {arm} CAN channel for zeroing.",
            )
        prepared["arm"] = arm
        prepared["channel"] = channel

    return prepared, None


def _operation_channel_arg_keys(command_id: str) -> tuple[str, str] | None:
    """The standard left/right channel fields in one operation's schema."""
    emit = get_schema(command_id).emit
    for keys in (
        ("left_channel", "right_channel"),
        ("robot_config.left_channel", "robot_config.right_channel"),
    ):
        if all(key in emit for key in keys):
            return keys
    return None


def _operation_gripper_arg_key(command_id: str) -> str | None:
    """The Axol SKU capability field in one operation's emitted schema."""
    emit = get_schema(command_id).emit
    for key in (
        "axol.has_gripper",
        "robot_config.axol_config.has_gripper",
    ):
        if key in emit:
            return key
    return None


def _prepare_operation_launch_args(
    command_id: str,
    status: dict[str, Any],
    args: dict[str, Any],
    expected_channels: tuple[str | None, str | None],
    *,
    expected_profile: str,
    now: float | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Bind an in-process hardware operation to its fresh idle-link survey."""
    prepared = dict(args)
    survey_error = _motor_survey_error(
        status,
        expected_profile=expected_profile,
        now=now,
    )
    if survey_error is not None:
        return prepared, survey_error

    reported = status.get("channels")
    raw_channels = (
        (reported.get("left"), reported.get("right"))
        if isinstance(reported, dict)
        else (None, None)
    )
    try:
        if expected_profile == "mantis":
            active: tuple[str | None, str | None] = require_mantis_channels(
                raw_channels
            )
            expected = require_mantis_channels(expected_channels)
        else:
            active = require_distinct_axol_channels(raw_channels)
            expected = require_distinct_axol_channels(expected_channels)
    except ValueError as exc:
        return prepared, str(exc)

    if active != expected:
        if expected_profile == "mantis":
            return prepared, _mantis_channel_mismatch_message(active, expected)
        return (
            prepared,
            "The effective Axol CAN mapping does not match the connected survey "
            f"(requested left={expected[0] or 'disabled'}, "
            f"right={expected[1] or 'disabled'}; connected "
            f"left={active[0] or 'disabled'}, right={active[1] or 'disabled'}). "
            "Reconnect with the requested arm mapping before starting.",
        )

    keys = _operation_channel_arg_keys(command_id)
    if keys is not None:
        for key, channel in zip(keys, active, strict=True):
            # None would be omitted by build_argv and restore the config default;
            # the literal null token is the draccus spelling for a disabled arm.
            prepared[key] = channel if channel is not None else "null"

    if expected_profile == "axol":
        gripper_key = _operation_gripper_arg_key(command_id)
        if gripper_key is not None:
            surveyed_has_gripper = status.get("hasGripper")
            if not isinstance(surveyed_has_gripper, bool):
                return (
                    prepared,
                    "The connected Axol survey did not report the gripper SKU; "
                    "reconnect before starting.",
                )
            if (
                surveyed_has_gripper is False
                and gripper_key in prepared
                and flag_enabled(prepared[gripper_key])
            ):
                return (
                    prepared,
                    "The operation enables grippers, but the connected Axol "
                    "survey is gripperless; disable has_gripper before starting.",
                )
            # Bind the parsed operation config to the surveyed SKU just like
            # the channel fields. This explicit CLI layer also overrides a
            # stale has_gripper value hidden inside config_path.
            prepared[gripper_key] = surveyed_has_gripper
    return prepared, None


def _mantis_channel_mismatch_message(
    active: tuple[str | None, str | None],
    expected: tuple[str, str],
) -> str | None:
    """Actionable preflight error when an open link uses an older rig map."""
    if active == expected:
        return None
    formatted = ", ".join(
        f"{side}={channel or 'disabled'}"
        for side, channel in zip(("left", "right"), expected, strict=True)
    )
    return (
        "The saved Mantis CAN mapping changed after this link connected "
        f"({formatted}). Disconnect and reconnect Mantis, then start again. "
        "If the physical sides are reversed, swap the two channels in "
        "Settings → Mantis first."
    )


def _list_can_interfaces() -> list[dict[str, Any]]:
    """Every SocketCAN network interface on this host (name + up state).

    Lets the UI offer real choices when the Axol hub adapter isn't present
    (its named interfaces missing) and the operator must pick the interface(s)
    of whatever CAN adapter is attached instead.
    """
    interfaces: list[dict[str, Any]] = []
    for iface in sorted(Path("/sys/class/net").glob("*")):
        try:
            if iface.joinpath("type").read_text().strip() != _ARPHRD_CAN:
                continue
            flags = int(iface.joinpath("flags").read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        interfaces.append({"name": iface.name, "up": bool(flags & 0x1)})
    return interfaces


def _attached_configured_hub_profiles() -> set[str]:
    """Persisted Axol/Mantis USB identities attached before netdev creation."""
    from ..cli.can.setup import attached_configured_hub_profiles

    return attached_configured_hub_profiles()


def _attached_hub_state() -> Any:
    """Atomic configured/unresolved USB state; serials never leave the server."""
    from ..cli.can.setup import attached_hub_state

    return attached_hub_state()


_CAN_DISCOVERY_STATUSES = {
    "ready",
    "needed",
    "running",
    "configured",
    "partial",
    "unidentified",
    "identify_arms",
    "error",
}
# Statuses under which no managed CAN interface may connect yet.
_CAN_DISCOVERY_BLOCKING = frozenset(
    {"needed", "running", "unidentified", "identify_arms", "error"}
)
# The subset a finished pass leaves behind when it could not settle everything.
_CAN_DISCOVERY_FAILED = frozenset({"unidentified", "identify_arms", "error"})
# The arm identification dialog polls while it is open. Once no tab has asked
# for this long, the wait ends so it doesn't hold the hardware for nobody.
_ARM_IDENTIFICATION_ABANDONED_SECONDS = 15.0
_CAN_DISCOVERY_FORCE_RETRY_SECONDS = 2.0
# Discovery renames interfaces under a udev lock it can lose to a slow or
# wedged host. Shutdown joins it so the rename is not cut in half, but the
# join is bounded: systemd kills the service outright if the stop overruns.
_CAN_DISCOVERY_SHUTDOWN_TIMEOUT_SECONDS = 30.0
_ADAPTER_ID_LENGTH = 4


@dataclass
class _CanDiscoveryCache:
    """Process-local discovery result keyed by physical hardware/config epoch."""

    generation: int = 0
    status: str = "ready"
    message: str | None = None
    candidate_identities: tuple[tuple[str, str], ...] | None = None
    validation_identity: tuple[tuple[str, ...], ...] | None = None
    validated_identity: tuple[tuple[str, ...], ...] | None = None
    last_forced_retry_at: float | None = None
    # Leftover adapters nothing answers on, for a "partial" result only.
    silent_adapters: tuple[str, ...] = ()

    def observe(self, state: Any, *, running: bool = False) -> None:
        candidates = tuple(state.candidate_identities)
        validation = tuple(state.validation_identity)
        candidates_changed = candidates != self.candidate_identities
        validation_changed = validation != self.validation_identity
        if candidates_changed or validation_changed:
            self.generation += 1
        self.candidate_identities = candidates
        self.validation_identity = validation

        if running:
            self.status = "running"
            self.message = None
            return

        validation_needed = bool(validation) and validation != self.validated_identity
        if candidates_changed or validation_changed or self.status == "running":
            self.status = "needed" if candidates or validation_needed else "ready"
            self.message = None
        elif self.status == "ready" and (candidates or validation_needed):
            self.status = "needed"

    def finish(
        self,
        state: Any,
        *,
        status: str,
        message: str | None,
        validated_identity: tuple[tuple[str, ...], ...] | None = None,
        silent_adapters: tuple[str, ...] = (),
    ) -> None:
        if status not in _CAN_DISCOVERY_STATUSES - {"needed", "running"}:
            raise ValueError(f"invalid terminal CAN discovery status: {status}")
        self.observe(state, running=True)
        classified = (
            tuple(state.validation_identity)
            if validated_identity is None
            else tuple(validated_identity)
        )
        self.validated_identity = classified
        if tuple(state.validation_identity) != classified:
            # setup classified an exact physical/config epoch. Hardware that
            # arrived or changed before this rescan needs its own pass; never
            # bless it with the preceding result merely because the call won.
            self.status = "needed"
            self.message = None
            return
        self.status = status
        self.message = message
        self.silent_adapters = silent_adapters

    def require_check(self) -> None:
        """Forget the last result: the wiring no longer matches it."""
        self.validated_identity = None
        self.status = "needed"
        self.message = None

    def payload(self) -> dict[str, Any]:
        candidates = self.candidate_identities or ()
        result: dict[str, Any] = {
            "status": self.status,
            "candidateCount": len(candidates),
            "generation": self.generation,
        }
        if self.message:
            result["message"] = self.message
        if self.status == "partial" and self.silent_adapters:
            # The end of the serial is enough to find the adapter.
            result["silentAdapters"] = [
                serial[-_ADAPTER_ID_LENGTH:] for serial in self.silent_adapters
            ]
        return result


def _misplaced_interfaces(owned: set[str]) -> list[str]:
    from ..cli.can.wiring import misplaced_interfaces

    return misplaced_interfaces(owned)


def _can_profile_presence(
    interfaces: list[dict[str, Any]],
    channels: tuple[str | None, str | None],
    *,
    require_both: bool,
    configured_usb_present: bool = False,
    profile_channels: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Describe whether one configured hardware profile is connectable.

    Interface identity comes from the persisted Axol/Mantis mapping, never from
    guessing what an arbitrary ``can0`` might be. A persisted profile's exact
    USB serial also counts before its driver/netdevs exist, allowing
    :meth:`RobotLink.connect` to restore them. Such a profile and an ordinary
    present-but-down interface both report ``up=False``.
    """
    left, right = channels
    enabled = [channel for channel in channels if channel is not None]
    valid = (len(enabled) == 2 if require_both else bool(enabled)) and len(
        set(enabled)
    ) == len(enabled)
    by_name = {str(interface.get("name")): interface for interface in interfaces}
    all_managed_names = {
        CAN_LEFT,
        CAN_RIGHT,
        CAN_MANTIS_LEFT,
        CAN_MANTIS_RIGHT,
    }
    uses_managed_name = any(channel in all_managed_names for channel in enabled)
    managed_names_match_profile = profile_channels is not None and all(
        channel not in all_managed_names or channel in profile_channels
        for channel in enabled
    )
    named_present = (
        valid
        and all(channel in by_name for channel in enabled)
        and (
            not uses_managed_name
            or (configured_usb_present and managed_names_match_profile)
        )
    )
    usb_bootstrap = (
        valid
        and configured_usb_present
        and profile_channels is not None
        and len(enabled) == 2
        and set(enabled) == set(profile_channels)
    )
    present = named_present or usb_bootstrap
    up = named_present and all(bool(by_name[channel].get("up")) for channel in enabled)
    return {
        "channels": {"left": left, "right": right},
        "present": present,
        "up": up,
    }


def _detect_cameras() -> dict[str, Any]:
    """Enumerate locally connected ZED cameras; never raises.

    Returns ``{"devices": [...], "error": str | None}`` — an empty device
    list with an error message when the ZED SDK / pyzed is unavailable.
    """
    try:
        from ..zed import list_zed_devices

        return {"devices": list_zed_devices(), "error": None}
    except ImportError:
        return {
            "devices": [],
            "error": "pyzed is not installed. Run `axol zed.install` first.",
        }
    except Exception as exc:  # noqa: BLE001 - SDK errors surface to the UI
        return {"devices": [], "error": f"{type(exc).__name__}: {exc}"}


def _usb_status_dict(status: adb.AdbStatus) -> dict[str, Any]:
    """Serialize the adb device + reverse-tunnel status for the UI."""
    return {
        "installed": status.installed,
        "serial": status.serial,
        "state": status.state,
        "reverseActive": status.reverse_active,
        "ready": status.ready,
    }


def _calibration_status() -> dict[str, Any]:
    """The camera calibration's status for the page; never raises."""
    try:
        from ..kinematics.calibrated import status

        return status()
    except Exception:  # noqa: BLE001 - a status must not fail the page
        _logger.exception("calibration: the status can't be read")
        return {
            "in_use": False,
            "session": False,
            "message": "Not in use by Teleop: the calibration status can't be read.",
            "reason": "error",
            "problems": [],
        }


def create_app(static_dir: Path | None = None, *, keep_ready: bool = False) -> FastAPI:
    """Build the ``axol serve`` application.

    ``keep_ready`` turns on the supervisor that keeps Axol and Jelly
    connected with no browser open (see :mod:`.ready`). It never starts an
    operation or enables a motor: that is an operator's Start. It is off
    unless the caller asks for it, so an embedded or hand-run server never
    opens the robot's buses by itself; ``axol serve`` turns it on for the
    installed service.
    """
    # ``create_app`` is the public embedding surface as well as the factory
    # used by ``axol serve``. Mark a root embedding before constructing any
    # API-owned state so it cannot silently bypass the hosted path gates.
    if os.geteuid() == 0:
        mark_privileged_service()
        os.umask(0o027)

    app = FastAPI(title="axol serve")
    # Browser latches must not survive a quick serve restart that happens
    # entirely between two status polls. This value is opaque, process-local,
    # and intentionally regenerated for every app lifetime.
    server_instance_id = secrets.token_hex(16)
    # System setup (Jetson clock pinning, GStreamer install) is owned by the
    # host installer and its boot service (`axol provision` runs at install
    # time and applies the Jetson tuning; `axol provision --boot` re-applies
    # that tuning as an ExecStartPre on axol.service). The
    # one exception is the self-updater (below), which delegates upgrades to
    # the hosted transaction and retains a legacy startup-provision self-heal.

    manager = SessionManager()
    hub = TelemetryHub()
    lidar_hub = LidarHub()
    # The fused 3D scene, on demand; shares the lidar's map pose (see
    # .scene_link). An operation run in-process mounts both on the VR port
    # through the process hubs (see .sockets).
    scene_hub = SceneHub(lidar=lidar_hub)
    set_process_hubs(lidar_hub, scene_hub)
    settings = SettingsStore()
    # The link opens the interfaces configured in the shared settings (the
    # Axol hub's persistent names unless the operator picked others).
    left_channel, right_channel = settings.can_channels()
    robot = RobotLink(
        left_channel, right_channel, hub=hub, has_gripper=settings.has_gripper
    )
    # Jelly's wheel bus and lift controller get their own idle links (status
    # only; never commanded) so the panel shows them next to Axol and Mantis.
    jelly = JellyLink()
    # Jelly's safety board (on the lift bus, where fitted) stays connected for
    # the whole server life, tasks included: the panel's software E-stop must
    # work most of all while something is running.
    safety = SafetyLink()
    runner = OperationRunner(
        robot,
        settings=settings,
        jelly_link=jelly,
        misplaced_interfaces=_misplaced_interfaces,
    )
    # Jelly's LiTime packs over Bluetooth. On a Jelly with nothing paired it
    # finds and pairs them by itself once the robot is idle; elsewhere it sends
    # nothing over the air until packs are paired. The find-packs test loads
    # the CPU, so it refuses (and stops) while anything runs.
    # Its thread starts with the server (see startup below), so an app that
    # is built but never served leaves nothing running.
    battery = BatteryLink(
        start=False,
        busy=lambda: runner.is_running() or _diagnostic_session_active(),
        jelly_present=lambda: any(
            device_presence(device)["present"] for device in JELLY_DEVICES
        ),
    )
    # The Axol Brain's lights, where fitted: shows what this server is doing
    # for as long as it runs. Its thread starts with the server, like the
    # battery link's.
    brain = BrainLink(lambda: _activity())
    runs = DiagnosticsRunStore(hub)
    # ZED devices are exclusive. Hold this across preview capture and operation
    # startup so both paths make their idle check while owning one reservation.
    camera_reservation = asyncio.Lock()
    # Operations and spawned setup/diagnostic commands share hardware (CAN,
    # cameras, and tracker dongles).  Their check-and-start sequences must be
    # atomic in both directions: without this lock, a tracker Identify could
    # pass its idle check while a Mantis operation was still starting (or vice
    # versa), leaving two readers fighting over the same device.
    session_launch_reservation = asyncio.Lock()
    # Resource-owning subprocesses become terminal just before their watcher has
    # completed cleanup. Keep those small windows reserved so a new operation
    # cannot start against a CAN link still being restored or a camera session
    # whose lifetime lease has not been released.
    diagnostic_cleanup_pending: set[str] = set()
    camera_cleanup_pending: set[str] = set()
    # A successful manual Disconnect pauses only the exact profile + channel
    # map that was disconnected.  This lives on the server so opening another
    # browser cannot immediately undo the operator's choice.  It is deliberately
    # process-local: a serve restart starts a fresh hardware-detection epoch.
    manually_disconnected_target: (
        tuple[Literal["axol", "mantis"], str | None, str | None] | None
    ) = None
    # Same idea for Jelly: a manual Disconnect of the wheels or the lift pauses
    # that device's automatic connect (keyed by its interface) server-wide.
    manually_disconnected_jelly: dict[str, str] = {}
    can_discovery = _CanDiscoveryCache()
    can_discovery_launch = asyncio.Lock()
    can_discovery_task: asyncio.Task[None] | None = None
    # Whether the current (or last launched) discovery pass may probe, reset
    # or rename Jelly's wheel/chest buses. A retry of a silent arm hub with
    # the Jelly adapters already pinned leaves them alone, so Jelly stays
    # connected through it (see _jelly_discovery_blocked).
    can_discovery_touches_jelly = True
    # Keeps discovery launches nobody awaits from being garbage collected.
    background_launches: set[asyncio.Task[Any]] = set()
    # The identification the panel's dialog follows: which arm the operator is
    # asked to move, and what came of it. Kept after it ends so every tab can
    # read the outcome.
    arm_identification: Any = None
    arm_identification_seen = 0.0

    def _diagnostic_session_active() -> bool:
        return bool(diagnostic_cleanup_pending or camera_cleanup_pending) or any(
            session["status"] in ("starting", "running", "stopping")
            and not _beside_teleop(session)
            for session in manager.list()
        )

    def _beside_teleop(session: dict[str, Any]) -> bool:
        """A command that only listens to Teleop: it holds nothing up."""
        command = COMMANDS.get(str(session.get("command")))
        return command is not None and command.beside_teleop

    def _listener_active() -> bool:
        return any(
            session["status"] in ("starting", "running", "stopping")
            and _beside_teleop(session)
            for session in manager.list()
        )

    def _camera_session_active() -> bool:
        if camera_cleanup_pending:
            return True
        return any(
            session["status"] in ("starting", "running", "stopping")
            and (command := COMMANDS.get(str(session.get("command")))) is not None
            and command.uses_cameras
            for session in manager.list()
        )

    def _is_idle() -> bool:
        """Safe to restart or power off the host: no operation running.

        A connected robot is fine -- the hosted transaction stops the service
        and the candidate reconnects after verification; only an in-flight
        operation must not be interrupted.

        A hardware-cleanup lockout does not make the host busy either. The
        lockout reserves the robot's CAN buses for as long as *this process*
        lives, and ending the process (host restart, shutdown, self-update) is
        one of the two documented ways out of it. Every caller here -- the
        updater's ``idle`` flag that the panel's host tile gates on, the update
        itself, and :func:`_host_power` -- restarts the process rather than
        starting work behind the lockout, which ``runner.is_running()`` still
        refuses.
        """
        if runner.is_running(ignore_cleanup_lockout=True):
            return False
        return not (_diagnostic_session_active() or _listener_active())

    # Surfaces "update available" (a newer release tag, found via read-only
    # `git ls-remote --tags`) to the control panel via /api/update/status and
    # applies an on-demand tag-pinned reinstall via /api/update/start,
    # restarting the service. Nothing upgrades automatically. No-ops for
    # dev checkouts.
    updater = SelfUpdater(_is_idle)
    # Offline bundles uploaded with Install from file (bundle_upload.py).
    bundles = BundleStore(lambda: updater.version)

    def _discovery_running() -> bool:
        return can_discovery_task is not None and not can_discovery_task.done()

    def _observe_can_state(attached: Any, *, running: bool = False) -> None:
        # Development serves commonly run unprivileged after the operator has
        # completed interactive can.setup. Saved, non-conflicting hardware
        # with nothing unresolved is safe to use, but this process cannot
        # run the root-only validation pass. Production root serves still
        # validate every newly attached configured hub once per epoch.
        if os.geteuid() != 0 and not attached.candidate_identities:
            can_discovery.validated_identity = tuple(attached.validation_identity)
        can_discovery.observe(attached, running=running)

    def _jelly_discovery_blocked(attached: Any | None) -> bool:
        """Whether CAN discovery must hold Jelly's wheel/lift links closed.

        Discovery blocks managed interfaces because it may probe, reset or
        rename them. A pinned wheel/chest adapter is only at stake while a
        pass that touches it is running, while a fresh hardware epoch waits
        for its first full pass, after a failed pass, or while a single-
        channel adapter is itself unresolved. A dual hub whose motors stay
        silent (Axol unpowered, E-Stop) never holds Jelly back: its retries
        leave the pinned Jelly buses alone.
        """
        status = can_discovery.status
        if status == "running":
            return can_discovery_touches_jelly
        if status in {"needed", "error"}:
            return True
        if status == "unidentified":
            return attached is None or bool(
                getattr(attached, "jelly_bus_unresolved", True)
            )
        return False

    async def _can_inventory(*, observe_discovery: bool = True) -> dict[str, Any]:
        """Build one authoritative interface/profile/discovery snapshot."""
        interfaces, attached = await asyncio.gather(
            asyncio.to_thread(_list_can_interfaces),
            asyncio.to_thread(_attached_hub_state),
        )
        if observe_discovery:
            _observe_can_state(attached, running=_discovery_running())
        usb_profiles = set(attached.configured_profiles)
        axol_channels = settings.can_channels()
        mantis_channels = settings.mantis_can_channels()
        axol_presence = _can_profile_presence(
            interfaces,
            axol_channels,
            require_both=False,
            configured_usb_present="axol" in usb_profiles,
            profile_channels=(CAN_LEFT, CAN_RIGHT),
        )
        mantis_presence = _can_profile_presence(
            interfaces,
            mantis_channels,
            require_both=True,
            configured_usb_present="mantis" in usb_profiles,
            profile_channels=(CAN_MANTIS_LEFT, CAN_MANTIS_RIGHT),
        )
        axol_presence["automaticConnectSuppressed"] = manually_disconnected_target == (
            "axol",
            axol_channels[0],
            axol_channels[1],
        )
        mantis_presence["automaticConnectSuppressed"] = (
            manually_disconnected_target
            == ("mantis", mantis_channels[0], mantis_channels[1])
        )
        devices: dict[str, Any] = {}
        jelly_blocked = _jelly_discovery_blocked(attached)
        for device in JELLY_DEVICES:
            presence = device_presence(device)
            presence["automaticConnectSuppressed"] = (
                manually_disconnected_jelly.get(device) == presence["channel"]
            )
            # The panel's automatic Jelly connect waits on this, not on the
            # overall discovery status, which a silent arm hub keeps failed.
            presence["discoveryBlocked"] = jelly_blocked
            devices[device] = presence
        return {
            "serverInstanceId": server_instance_id,
            "interfaces": interfaces,
            "profiles": {
                "axol": axol_presence,
                "mantis": mantis_presence,
            },
            # Jelly's wheel bus and lift controller: presence follows their
            # pinned interfaces (can_alm_axol_b / can_alm_axol_c).
            "devices": devices,
            "discovery": can_discovery.payload(),
            # The operator can show which arm is which. Never with a hub, whose
            # channels already say so.
            "canIdentifyArms": os.geteuid() == 0
            and (attached.separate_arms or can_discovery.status == "identify_arms"),
        }

    async def _cables_moved(owned: set[str]) -> bool:
        """True when a bus outside ``owned`` carries the wrong device."""
        try:
            return bool(await asyncio.to_thread(_misplaced_interfaces, owned))
        except Exception:  # noqa: BLE001 - only a positive finding may block
            _logger.exception("CAN wiring check failed")
            return False

    def _linked_interfaces() -> set[str]:
        """CAN interfaces an idle link may hold open; never probed."""
        owned: set[str] = set()
        if robot.status().get("state") != "disconnected":
            owned.update(channel for channel in robot.channels() if channel)
        for entry in jelly.status().values():
            if entry.get("state") not in {"disconnected", STATE_ERROR}:
                owned.add(entry["channel"])
        return owned

    def _refuse_moved_cables() -> JSONResponse:
        """Refuse a connect or a run, and have the adapters identified again.

        The check itself starts once the caller lets go of the reservation.
        """
        from ..cli.can.wiring import CABLES_MOVED, CABLES_MOVED_RUN_SETUP

        if os.geteuid() != 0:
            return JSONResponse({"error": CABLES_MOVED_RUN_SETUP}, status_code=409)
        can_discovery.require_check()
        launch = asyncio.create_task(
            _launch_or_join_can_discovery(), name="moved-can-cable-discovery"
        )
        background_launches.add(launch)
        launch.add_done_callback(background_launches.discard)
        return JSONResponse({"error": CABLES_MOVED}, status_code=409)

    async def _cables_moved_under_links() -> bool:
        """Check the wiring behind connected links whose motors went missing.

        The links hand their buses over for the check and take them back.
        """
        attached = await asyncio.to_thread(_attached_hub_state)
        if not attached.separate_arms:
            return False
        try:
            await asyncio.to_thread(robot.release)
            await asyncio.to_thread(jelly.release)
            return await _cables_moved(set())
        except Exception:  # noqa: BLE001 - the motor fault is still reported
            _logger.exception("could not check the CAN wiring")
            return False
        finally:
            await asyncio.to_thread(robot.reacquire)
            await asyncio.to_thread(jelly.reacquire)

    async def _release_robot_link() -> None:
        """Prove that the arms' idle link holds no CAN interface open."""
        disconnected = await asyncio.to_thread(robot.disconnect)
        confirmed = await asyncio.to_thread(robot.status)
        if (
            disconnected.get("state") != "disconnected"
            or disconnected.get("connected") is not False
            or confirmed.get("state") != "disconnected"
            or confirmed.get("connected") is not False
        ):
            raise RuntimeError("robot link did not prove it released CAN")

    async def _release_can_links() -> None:
        """Prove that no idle link holds a CAN interface open."""
        await _release_robot_link()
        # Discovery probes and may rename the wheel/chest interfaces too, so
        # the Jelly links must not hold them open either.
        jelly_state = await asyncio.to_thread(jelly.disconnect_all)
        if any(entry.get("state") != "disconnected" for entry in jelly_state.values()):
            raise RuntimeError("Jelly link did not prove it released CAN")

    async def _run_can_discovery(initial_state: Any, *, hub_only: bool = False) -> None:
        """Own the launch reservation until disconnect, setup, and rescan finish.

        ``hub_only`` retries a silent dual hub without touching the pinned
        Jelly buses: the Jelly links and the safety board stay open unless
        the pass ends up rewriting the robot profile, whose bring-up cycles
        those buses (setup then releases them first).
        """
        jelly_released = False

        def release_jelly() -> None:
            # Close the Jelly links and pause the safety board, which rides
            # the lift bus; it reopens on its own once discovery has finished
            # renaming the interfaces. A pause that fails partway has already
            # set the flag, so the caller resumes it either way.
            nonlocal jelly_released, can_discovery_touches_jelly
            can_discovery_touches_jelly = True
            jelly_state = jelly.disconnect_all()
            if any(
                entry.get("state") != "disconnected" for entry in jelly_state.values()
            ):
                raise RuntimeError("Jelly link did not prove it released CAN")
            jelly_released = True
            safety.pause()

        try:
            await _release_robot_link()

            from ..cli.can.setup import setup_detected_hubs

            try:
                # Every pass may reset the hub that carries the head's bus.
                await asyncio.to_thread(brain.pause)
                if hub_only:
                    result = await asyncio.to_thread(
                        functools.partial(
                            setup_detected_hubs,
                            probe_pinned_single=False,
                            before_single_bus_reset=release_jelly,
                        )
                    )
                else:
                    # Discovery probes and may rename the wheel/chest
                    # interfaces too, so the Jelly links must not hold them
                    # open either.
                    await asyncio.to_thread(release_jelly)
                    result = await asyncio.to_thread(setup_detected_hubs)
            finally:
                brain.resume()
                if jelly_released:
                    safety.resume()
            refreshed = await asyncio.to_thread(_attached_hub_state)
            can_discovery.finish(
                refreshed,
                status=result.status,
                message=result.message,
                validated_identity=result.validation_identity,
                silent_adapters=result.silent_adapters,
            )
        except Exception:  # noqa: BLE001 - terminal state is surfaced safely
            _logger.exception("automatic CAN hardware discovery failed")
            try:
                refreshed = await asyncio.to_thread(_attached_hub_state)
            except Exception:  # noqa: BLE001 - retain the launch snapshot
                refreshed = initial_state
            can_discovery.finish(
                refreshed,
                status="error",
                message=(
                    "Automatic CAN discovery could not safely identify the "
                    "attached hardware. Run `axol can.setup` for details."
                ),
            )
        finally:
            session_launch_reservation.release()

    async def _launch_or_join_can_discovery(
        *, force: bool = False
    ) -> asyncio.Task[None] | JSONResponse:
        """Start one cancellation-safe discovery task or join the current one."""
        nonlocal can_discovery_task, can_discovery_touches_jelly
        async with can_discovery_launch:
            if _discovery_running():
                assert can_discovery_task is not None
                return can_discovery_task

            await session_launch_reservation.acquire()
            busy_reason: str | None = None
            if runner.is_running() or _diagnostic_session_active():
                busy_reason = (
                    "an operation or setup/diagnostics session owns hardware; "
                    "retry CAN discovery when it finishes"
                )
            if busy_reason is not None:
                session_launch_reservation.release()
                inventory = await _can_inventory()
                inventory.update({"error": busy_reason, "retryable": True})
                return JSONResponse(inventory, status_code=409)

            try:
                initial_state = await asyncio.to_thread(_attached_hub_state)
            except BaseException:
                session_launch_reservation.release()
                raise
            can_discovery.observe(initial_state)
            # A forced retry of a pass that left only a dual hub unresolved
            # (its motors silent) leaves the pinned Jelly buses alone. A fresh
            # hardware epoch ("needed") and a failed pass always get the full
            # pass, which re-probes those buses too.
            hub_only = (
                force
                and can_discovery.status in {"partial", "unidentified"}
                and not getattr(initial_state, "jelly_bus_unresolved", True)
            )
            if force and can_discovery.status in {
                "partial",
                "unidentified",
                "identify_arms",
                "error",
            }:
                now = time.monotonic()
                last_retry = can_discovery.last_forced_retry_at
                if (
                    last_retry is not None
                    and now - last_retry < _CAN_DISCOVERY_FORCE_RETRY_SECONDS
                ):
                    session_launch_reservation.release()
                    inventory = await _can_inventory()
                    retry_after = max(
                        1,
                        math.ceil(
                            _CAN_DISCOVERY_FORCE_RETRY_SECONDS - (now - last_retry)
                        ),
                    )
                    inventory.update(
                        {
                            "error": "CAN identification was just retried; wait briefly",
                            "retryable": True,
                            "retryAfterSeconds": retry_after,
                        }
                    )
                    return JSONResponse(
                        inventory,
                        status_code=429,
                        headers={"Retry-After": str(retry_after)},
                    )
                can_discovery.last_forced_retry_at = now
                can_discovery.status = "needed"
                can_discovery.message = None
            if can_discovery.status != "needed":
                session_launch_reservation.release()
                inventory = await _can_inventory()
                return JSONResponse(inventory)
            can_discovery_touches_jelly = not hub_only
            can_discovery.observe(initial_state, running=True)
            can_discovery_task = asyncio.create_task(
                _run_can_discovery(initial_state, hub_only=hub_only),
                name="can-hardware-discovery",
            )
            return can_discovery_task

    async def _run_arm_identification(session: Any) -> None:
        """Own the launch reservation while the operator moves an arm."""
        from ..cli.can.arm_motion import ArmMotionError
        from ..cli.can.setup import identify_arms

        async def cancel_when_abandoned() -> None:
            while True:
                await asyncio.sleep(1.0)
                idle = time.monotonic() - arm_identification_seen
                if idle > _ARM_IDENTIFICATION_ABANDONED_SECONDS:
                    session.cancel()
                    return

        abandoned = asyncio.create_task(cancel_when_abandoned())
        try:
            await _release_can_links()
            try:
                await asyncio.to_thread(safety.pause)
                result = await asyncio.to_thread(identify_arms, session)
            finally:
                safety.resume()
            if result is None:
                session.set_phase("cancelled" if session.cancelled else "timeout")
                return
            # The arms now have their standard names. A saved map of other
            # interface names would leave Axol looking unplugged.
            if settings.can_channels() != (CAN_LEFT, CAN_RIGHT):
                settings.update(
                    values={
                        "robot.left_channel": None,
                        "robot.right_channel": None,
                    }
                )
            refreshed = await asyncio.to_thread(_attached_hub_state)
            can_discovery.finish(
                refreshed,
                status=result.status,
                message=result.message,
                validated_identity=result.validation_identity,
                silent_adapters=result.silent_adapters,
            )
            session.set_phase("done")
        except ArmMotionError as exc:
            session.set_phase("error", str(exc))
        except Exception:  # noqa: BLE001 - terminal state is surfaced safely
            _logger.exception("arm identification failed")
            session.set_phase(
                "error",
                "The arms could not be set up. Try again, or run `axol can.setup` "
                "in a terminal.",
            )
        finally:
            abandoned.cancel()
            session_launch_reservation.release()

    def _uses_managed_name(channels: tuple[str | None, str | None]) -> bool:
        managed = {
            CAN_LEFT,
            CAN_RIGHT,
            CAN_MANTIS_LEFT,
            CAN_MANTIS_RIGHT,
        }
        return any(channel in managed for channel in channels if channel is not None)

    def _managed_names_match_profile(
        profile: Literal["axol", "mantis"],
        channels: tuple[str | None, str | None],
    ) -> bool:
        expected = (
            (CAN_LEFT, CAN_RIGHT)
            if profile == "axol"
            else (CAN_MANTIS_LEFT, CAN_MANTIS_RIGHT)
        )
        all_managed = {
            CAN_LEFT,
            CAN_RIGHT,
            CAN_MANTIS_LEFT,
            CAN_MANTIS_RIGHT,
        }
        return all(
            channel not in all_managed or channel in expected
            for channel in channels
            if channel is not None
        )

    async def _jelly_in_place(device: str, attached: Any) -> bool:
        """True when a hardware search has nothing to add to a Jelly connect.

        Either ``device`` answers on its saved interface, or the other Jelly
        device is connected and answers on that same bus while no unassigned
        adapter could be carrying this one (wheels without motor power).
        """
        if await asyncio.to_thread(jelly.answers, device):
            return True
        if attached.candidate_identities:
            return False
        channel = device_presence(device)["channel"]
        links = jelly.status()
        for other in JELLY_DEVICES:
            if (
                other != device
                and links[other]["state"] == "connected"
                and device_presence(other)["channel"] == channel
                and await asyncio.to_thread(jelly.answers, other)
            ):
                return True
        return False

    async def _discover_before_manual_connect(
        jelly_device: str | None = None,
    ) -> None:
        """Run the CAN discovery a manual Connect would otherwise be refused on.

        A root serve revalidates every configured hub once per process, so
        after any restart (an update, a reinstall, a reboot) discovery must
        pass before a managed interface connects. A pass that found the
        motors silent stays failed until retried -- powering them changes
        nothing USB-visible -- so the operator's Connect is the retry: launch
        (or join) a forced pass and let the connect's own checks judge the
        result. Busy and rate-limit refusals fall through to those checks too.
        A Jelly Connect (``jelly_device``) skips the pass when only a silent
        dual hub is unresolved: probing the arms again cannot help the base.
        It also skips a retry when that device is already in place: a pass may
        close every idle link, and silent arms must not cost it the other Jelly
        link. Hardware no pass has looked at yet is always searched.
        """
        if os.geteuid() != 0:
            return
        attached = None
        if not _discovery_running():
            async with session_launch_reservation:
                attached = await asyncio.to_thread(_attached_hub_state)
                _observe_can_state(attached, running=_discovery_running())
                if (
                    jelly_device is not None
                    and can_discovery.status in _CAN_DISCOVERY_FAILED
                    and not runner.is_running()
                    and not _diagnostic_session_active()
                    and await _jelly_in_place(jelly_device, attached)
                ):
                    return
        if can_discovery.status not in _CAN_DISCOVERY_BLOCKING:
            return
        if jelly_device and not _jelly_discovery_blocked(attached):
            return
        task = await _launch_or_join_can_discovery(force=True)
        if not isinstance(task, JSONResponse):
            await asyncio.shield(task)

    def _discovery_refusal() -> str:
        """Why a managed connect is refused while discovery has not passed."""
        if can_discovery.message:
            return can_discovery.message
        return (
            "CAN discovery has not confirmed this hardware yet. Power its "
            "motors, then connect again or retry CAN identification."
        )

    def _find_session(session_id: str) -> tuple[Session | None, Any]:
        """Resolve a session id to (session, owner) across runner + manager."""
        s = runner.get(session_id)
        if s is not None:
            return s, runner
        return manager.get(session_id), manager

    async def _motor_fault_response(
        scope_args: dict[str, Any] | None = None,
        *,
        unselected_joints_only_skip_absent: bool = False,
    ) -> JSONResponse | None:
        """Return the shared motor-fault rejection, or ``None`` when clear.

        ``scope_args`` (a diagnostics launch's request args) narrows the check
        to the motors that run will actually touch — an arm/joint-scoped run
        (guided zeroing of a joint subset, a one-arm ROM test, a single-motor
        tool) must not be blocked by faults on motors it never drives, e.g. a
        bench arm with only some motors on the bus. See
        :func:`scoped_motor_faults` for ``unselected_joints_only_skip_absent``.
        """
        faults = await asyncio.to_thread(robot.motor_faults)
        if scope_args:
            faults = scoped_motor_faults(
                faults,
                scope_args,
                unselected_joints_only_skip_absent=unselected_joints_only_skip_absent,
            )
        if not faults:
            return None
        if (
            robot.profile() == "axol"
            and any(fault["problem"] == "unreachable" for fault in faults)
            and await _cables_moved_under_links()
        ):
            return _refuse_moved_cables()
        detail = ", ".join(
            f"{f['arm']} {f['joint'].lower()} ({f['problem']})" for f in faults
        )
        return JSONResponse(
            {"error": f"Motor fault: {detail}. Fix it before starting."},
            status_code=409,
        )

    # Inside CORS, so a refused page can read why.
    app.add_middleware(OriginGuard)
    # Allow the Vite dev server (different origin) to call the API directly.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/__accept")
    async def accept_cert() -> HTMLResponse:
        """Self-closing page the web UI opens to approve the self-signed cert.

        Registered before the SPA catch-all (mounted last) so it isn't shadowed.
        """
        return HTMLResponse(ACCEPT_PAGE_HTML)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        """Process readiness (version + pid) for external monitors.

        This endpoint deliberately does not start lazy provisioning.
        """
        return {
            "ready": True,
            "version": updater.version,
            "pid": os.getpid(),
        }

    @app.get("/api/info")
    async def get_info() -> dict[str, Any]:
        """Identify the serve host so the UI can build reachable links/hints."""
        # Self-heal a host that upgraded into this build from an older release
        # (the old code never ran `axol provision`); idempotent, once per process.
        updater.ensure_provisioned()
        return {
            "hostname": socket.gethostname(),
            "lanIp": _lan_ip(),
            "viewerPort": _VIEWER_PORT,
            "vrPort": _VR_PORT,
            "version": updater.version,
            # Backend git commit, compared against the commit baked into the
            # web bundle at build time to warn about a UI/backend mismatch.
            # Against a release (tag-pinned) install a hosted UI compares
            # versions instead — its commit tracks main and legitimately
            # differs between releases.
            "commit": updater.commit,
            "releaseInstall": updater.release_install,
            "features": list(FEATURES),
        }

    @app.get("/api/update/status")
    async def update_status(refresh: bool = False) -> dict[str, Any]:
        """Installed vs. latest release version so the UI can offer an update.

        ``refresh=1`` forces a synchronous remote check (used on connect / page
        load) so the result is current; the steady-state poll omits it and gets
        the cheap debounced/cached value.
        """
        status = await updater.status(force=refresh)
        status["bundle"] = bundles.status()
        return status

    @app.get("/api/update/branches")
    async def update_branches(refresh: bool = False) -> JSONResponse:
        """Branches the software can be switched to, ``main`` first."""
        if not updater.enabled:
            return JSONResponse({"error": "not a release install"}, status_code=409)
        names = await updater.branches(force=refresh)
        if names is None:
            return JSONResponse(
                {"error": "Could not list branches. Check the robot's internet."},
                status_code=502,
            )
        return JSONResponse({"branches": names})

    @app.post("/api/update/start")
    async def update_start(req: UpdateStartRequest | None = None) -> JSONResponse:
        """Apply a user-initiated upgrade; the server restarts onto new code.

        An empty body updates within the installed channel; ``channel``
        (with ``branch`` for the branch channel) switches between the latest
        release, main and another branch; ``bundle`` installs the uploaded
        offline bundle.
        """
        await _free_robot()
        if req is not None and req.bundle:
            bundle = bundles.ready_bundle()
            if bundle is None:
                return JSONResponse(
                    {"error": "No checked file to install. Upload it again."},
                    status_code=409,
                )
            started, reason = updater.start(
                bundle=bundle, after_install=bundles.discard_installed
            )
        else:
            started, reason = updater.start(
                req.channel if req is not None else None,
                branch=req.branch if req is not None else None,
            )
        if not started:
            return JSONResponse({"error": reason}, status_code=409)
        return JSONResponse({"started": True})

    # -- offline bundle upload (Install from file) -----------------------------
    #
    # The panel uploads an offline bundle .tar in chunks (resumable), the host
    # checks its Almond signature and extracts it, and /api/update/start with
    # {"bundle": true} installs it. See serve/bundle_upload.py.

    def _upload_error(exc: UploadError) -> JSONResponse:
        body: dict[str, Any] = {"error": str(exc), "bundle": bundles.status()}
        if exc.code:
            body["code"] = exc.code
        return JSONResponse(body, status_code=exc.status)

    def _bundle_refusal() -> JSONResponse | None:
        if not updater.enabled:
            return JSONResponse(
                {"error": "This Host Computer can't install updates from a file."},
                status_code=409,
            )
        if updater.installing or updater.updating:
            return JSONResponse(
                {"error": "An update is installing. Wait for it to finish."},
                status_code=409,
            )
        return None

    @app.post("/api/update/bundle")
    async def bundle_upload_begin(req: BundleUploadRequest) -> JSONResponse:
        if (refusal := _bundle_refusal()) is not None:
            return refusal
        try:
            return JSONResponse(await bundles.begin(req.name, req.size))
        except UploadError as exc:
            return _upload_error(exc)

    @app.put("/api/update/bundle/{upload_id}", response_model=None)
    async def bundle_upload_chunk(
        upload_id: str, offset: int, request: Request
    ) -> JSONResponse:
        try:
            return JSONResponse(
                await bundles.append(upload_id, offset, request.stream())
            )
        except UploadError as exc:
            return _upload_error(exc)

    @app.post("/api/update/bundle/{upload_id}/check")
    async def bundle_upload_check(
        upload_id: str, req: BundleCheckRequest | None = None
    ) -> JSONResponse:
        allow_older = req.allowOlder if req is not None else False
        try:
            return JSONResponse(await bundles.finish(upload_id, allow_older))
        except UploadError as exc:
            return _upload_error(exc)

    @app.post("/api/update/bundle/recheck")
    async def bundle_recheck(req: BundleCheckRequest) -> JSONResponse:
        if (refusal := _bundle_refusal()) is not None:
            return refusal
        try:
            return JSONResponse(await bundles.recheck(req.allowOlder))
        except UploadError as exc:
            return _upload_error(exc)

    @app.delete("/api/update/bundle")
    async def bundle_discard() -> JSONResponse:
        if (refusal := _bundle_refusal()) is not None:
            return refusal
        try:
            return JSONResponse(await bundles.discard())
        except UploadError as exc:
            return _upload_error(exc)

    # -- host power ----------------------------------------------------------

    def _host_power_refusal() -> JSONResponse | None:
        """Why the host can't be powered off right now, or None when it can."""
        if not _is_idle():
            return JSONResponse(
                {"error": "An operation or session is running. Stop it first."},
                status_code=409,
            )
        if updater.installing:
            # Cutting power mid-install can leave dpkg half-configured,
            # failing every later install until `dpkg --configure -a`.
            return JSONResponse(
                {
                    "error": "The robot is installing an update or system "
                    "packages. Wait for it to finish."
                },
                status_code=409,
            )
        return None

    async def _host_power(flag: str, verb: str) -> JSONResponse:
        """Run ``shutdown <flag> now`` on the serve host.

        Refused while an operation or session is running — cutting power mid-
        run would drop the arms. The hosted install runs as root; a dev serve
        escalates via ``sudo -n`` so a headless context fails fast instead of
        blocking on a password prompt.

        The command runs only after the acknowledgement is sent (a response
        background task, ``_HOST_POWER_DELAY_S`` later): run inline, it takes
        this server down before the response leaves and the panel reports an
        API error for a shutdown that worked. Every refusal (busy, installing,
        no root) is still decided up front, and the launch reservation stays
        held until the command has run so no session can start in the gap.

        A hardware-cleanup lockout does not refuse it (see :func:`_is_idle`):
        restarting the host is one of the two documented ways out of it (the
        other is ``/api/op/clear-lockout``).
        """
        await session_launch_reservation.acquire()
        try:
            refusal = _host_power_refusal()
            cmd = ["shutdown", flag, "now"]
            if refusal is None and os.geteuid() != 0:
                if await asyncio.to_thread(prime_sudo):
                    cmd = ["sudo", "-n", *cmd]
                else:
                    refusal = JSONResponse(
                        {
                            "error": f"{verb} failed: root required (no passwordless sudo)"
                        },
                        status_code=500,
                    )
        except BaseException:
            session_launch_reservation.release()
            raise
        if refusal is not None:
            session_launch_reservation.release()
            return refusal

        async def _run_after_ack() -> None:
            try:
                await asyncio.sleep(_HOST_POWER_DELAY_S)
                proc = await asyncio.to_thread(
                    subprocess.run, cmd, capture_output=True, text=True
                )
                if proc.returncode != 0:
                    _logger.error(
                        "host %s failed: %s",
                        verb,
                        (proc.stderr or proc.stdout).strip() or "unknown error",
                    )
            finally:
                session_launch_reservation.release()

        return JSONResponse({"ok": True}, background=BackgroundTask(_run_after_ack))

    @app.post("/api/host/shutdown")
    async def host_shutdown() -> JSONResponse:
        """Power off the serve host (``shutdown -h now``)."""
        return await _host_power("-h", "shutdown")

    @app.post("/api/host/restart")
    async def host_restart() -> JSONResponse:
        """Reboot the serve host (``shutdown -r now``)."""
        return await _host_power("-r", "restart")

    # -- robot connection (detached CAN + 1 Hz motor ping) ------------------

    @app.get("/api/robot/status")
    async def robot_status() -> dict[str, Any]:
        return robot.status()

    def _resolve_robot_connect_target(
        req: RobotConnectRequest | None = None,
    ) -> tuple[Literal["axol", "mantis"], tuple[str | None, str | None]] | JSONResponse:
        """Validate and resolve the exact profile + channels a connect targets."""
        profile = req.profile if req is not None else "axol"
        if req is not None and req.channelsSet:
            channels: tuple[str | None, str | None] = (
                req.leftChannel,
                req.rightChannel,
            )
            if profile == "mantis":
                try:
                    channels = require_mantis_channels(channels)
                except ValueError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=400)
            else:
                try:
                    channels = require_distinct_axol_channels(channels)
                except ValueError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=400)
                if channels == (None, None):
                    return JSONResponse(
                        {"error": "select a CAN interface for at least one side"},
                        status_code=400,
                    )
        elif profile == "mantis":
            try:
                channels = require_mantis_channels(settings.mantis_can_channels())
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        else:
            channels = settings.can_channels()
        return profile, channels

    async def _connect_robot(
        req: RobotConnectRequest | None,
        target: tuple[Literal["axol", "mantis"], tuple[str | None, str | None]],
    ) -> dict[str, Any] | JSONResponse:
        """Connect the link to a validated profile + channel target."""
        profile, channels = target
        if req is not None and req.channelsSet:
            if robot.status()["state"] == "busy":
                return JSONResponse(
                    {"error": "cannot change CAN interfaces while a task owns the bus"},
                    status_code=409,
                )
            if profile == "axol":
                settings.update(
                    values={
                        "robot.left_channel": channels[0] or "null",
                        "robot.right_channel": channels[1] or "null",
                    }
                )
            else:
                settings.update(
                    values={
                        "mantis.left_channel": channels[0],
                        "mantis.right_channel": channels[1],
                    }
                )
        if channels != robot.channels() or profile != robot.profile():
            if robot.status()["state"] == "busy":
                return JSONResponse(
                    {"error": "cannot change CAN interfaces while a task owns the bus"},
                    status_code=409,
                )
            await asyncio.to_thread(robot.disconnect)
            robot.set_channels(*channels, profile=profile)
        return await asyncio.to_thread(robot.connect)

    @app.post("/api/robot/connect", response_model=None)
    async def robot_connect(
        req: RobotConnectRequest | None = None,
    ) -> dict[str, Any] | JSONResponse:
        nonlocal manually_disconnected_target
        if req is None or not req.automatic:
            target = _resolve_robot_connect_target(req)
            if not isinstance(target, JSONResponse) and _uses_managed_name(target[1]):
                await _discover_before_manual_connect()
        async with session_launch_reservation:
            if runner.is_running() or _diagnostic_session_active():
                return JSONResponse(
                    {
                        "error": "cannot connect the robot link while an operation "
                        "or setup/diagnostics session owns hardware"
                    },
                    status_code=409,
                )
            target = _resolve_robot_connect_target(req)
            if isinstance(target, JSONResponse):
                return target
            profile, channels = target
            automatic = req is not None and req.automatic
            uses_managed_name = _uses_managed_name(channels)
            attached = None
            if automatic or uses_managed_name:
                # Do not rely on the browser having won its inventory poll.
                # A direct/stale automatic request must observe raw USB state
                # before it can open any CAN interface.
                attached = await asyncio.to_thread(_attached_hub_state)
                _observe_can_state(attached, running=_discovery_running())
            if automatic and (
                can_discovery.status in _CAN_DISCOVERY_BLOCKING
                or (
                    attached is not None
                    and attached.candidate_identities
                    and not uses_managed_name
                )
            ):
                return JSONResponse(
                    {
                        "error": "automatic connection is waiting for CAN "
                        "hardware discovery"
                    },
                    status_code=409,
                )
            if uses_managed_name:
                if not _managed_names_match_profile(profile, channels):
                    return JSONResponse(
                        {
                            "error": "the selected managed CAN interface belongs "
                            "to a different hardware profile"
                        },
                        status_code=409,
                    )
                assert attached is not None
                if can_discovery.status in _CAN_DISCOVERY_BLOCKING:
                    return JSONResponse(
                        {"error": _discovery_refusal()}, status_code=409
                    )
                if profile not in attached.configured_profiles:
                    return JSONResponse(
                        {
                            "error": f"no configured {profile.capitalize()} CAN "
                            "hub is attached; plug it in, or run `axol can.setup`"
                        },
                        status_code=409,
                    )
            target_key = (profile, channels[0], channels[1])
            if automatic and manually_disconnected_target == target_key:
                return JSONResponse(
                    {
                        "error": "automatic connection paused after manual disconnect",
                        "automaticConnectSuppressed": True,
                    },
                    status_code=409,
                )
            if automatic and manually_disconnected_target != target_key:
                # A different selected profile or a changed saved map is new
                # automatic intent and releases the old, narrowly scoped pause.
                manually_disconnected_target = None
            if attached is not None and profile == "axol":
                if attached.separate_arms and robot.status().get("state") == (
                    STATE_ERROR
                ):
                    # A failed connect may still hold its buses.
                    await asyncio.to_thread(robot.disconnect)
                if await _cables_moved(_linked_interfaces()):
                    return _refuse_moved_cables()
            result = await _connect_robot(req, target)
            if not automatic and not isinstance(result, JSONResponse):
                # An actionable manual Connect supersedes a prior Disconnect.
                # A validation/ownership rejection above does not.
                manually_disconnected_target = None
            return result

    @app.post("/api/robot/disconnect", response_model=None)
    async def robot_disconnect() -> dict[str, Any] | JSONResponse:
        nonlocal manually_disconnected_target
        async with session_launch_reservation:
            if runner.is_running() or _diagnostic_session_active():
                return JSONResponse(
                    {
                        "error": "cannot disconnect the robot link while an operation "
                        "or setup/diagnostics session owns hardware"
                    },
                    status_code=409,
                )
            target_key = (robot.profile(), *robot.channels())
            result = await asyncio.to_thread(robot.disconnect)
            if result.get("state") == "disconnected":
                manually_disconnected_target = target_key
            return result

    # -- Jelly wheels + lift (detached CAN + 1 Hz status poll) ---------------

    @app.get("/api/jelly/status")
    async def jelly_status() -> dict[str, Any]:
        """Idle-link status of Jelly's wheel bus and lift controller."""
        return jelly.status()

    @app.post("/api/jelly/{device}/connect", response_model=None)
    async def jelly_connect(
        device: str, req: JellyConnectRequest | None = None
    ) -> dict[str, Any] | JSONResponse:
        if device not in JELLY_DEVICES:
            return JSONResponse({"error": "unknown Jelly device"}, status_code=404)
        if req is None or not req.automatic:
            # A fresh base/lift adapter has no pinned interface until discovery
            # names it, so a manual Connect runs that pass first.
            await _discover_before_manual_connect(device)
        async with session_launch_reservation:
            if runner.is_running() or _diagnostic_session_active():
                return JSONResponse(
                    {
                        "error": "cannot connect the Jelly link while an operation "
                        "or setup/diagnostics session owns hardware"
                    },
                    status_code=409,
                )
            automatic = req is not None and req.automatic
            attached = None
            if automatic:
                # Judge the live USB state, as the robot link does, rather
                # than whatever the browser last polled.
                attached = await asyncio.to_thread(_attached_hub_state)
                _observe_can_state(attached, running=_discovery_running())
            if automatic and _jelly_discovery_blocked(attached):
                return JSONResponse(
                    {
                        "error": "automatic connection is waiting for CAN "
                        "hardware discovery"
                    },
                    status_code=409,
                )
            channel = device_presence(device)["channel"]
            if automatic and manually_disconnected_jelly.get(device) == channel:
                return JSONResponse(
                    {
                        "error": "automatic connection paused after manual disconnect",
                        "automaticConnectSuppressed": True,
                    },
                    status_code=409,
                )
            if await _cables_moved(_linked_interfaces()):
                return _refuse_moved_cables()
            result = await asyncio.to_thread(jelly.connect, device)
            if not automatic:
                manually_disconnected_jelly.pop(device, None)
            return result

    @app.post("/api/jelly/{device}/disconnect", response_model=None)
    async def jelly_disconnect(device: str) -> dict[str, Any] | JSONResponse:
        if device not in JELLY_DEVICES:
            return JSONResponse({"error": "unknown Jelly device"}, status_code=404)
        async with session_launch_reservation:
            if runner.is_running() or _diagnostic_session_active():
                return JSONResponse(
                    {
                        "error": "cannot disconnect the Jelly link while an operation "
                        "or setup/diagnostics session owns hardware"
                    },
                    status_code=409,
                )
            channel = jelly.status()[device]["channel"]
            try:
                result = await asyncio.to_thread(jelly.disconnect, device)
            except RuntimeError as exc:
                return JSONResponse({"error": str(exc)}, status_code=409)
            if result[device]["state"] == "disconnected":
                manually_disconnected_jelly[device] = channel
            return result

    # -- Jelly battery packs (LiTime BMS over Bluetooth) ---------------------

    @app.get("/api/battery/status")
    async def battery_status() -> dict[str, Any]:
        """The paired packs' BMS readings, combined, and the find-packs test."""
        return battery.status()

    @app.post("/api/battery/scan", response_model=None)
    async def battery_scan() -> dict[str, Any] | JSONResponse:
        """Every LiTime pack in Bluetooth range (takes about 8 s)."""
        try:
            return await asyncio.to_thread(battery.scan)
        except Exception as exc:  # noqa: BLE001 - shown to the operator
            return JSONResponse({"error": str(exc)}, status_code=503)

    @app.post("/api/battery/find", response_model=None)
    async def battery_find() -> dict[str, Any] | JSONResponse:
        """Start the load test that finds the packs powering this robot."""
        try:
            return await asyncio.to_thread(battery.start_find)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.post("/api/battery/find/cancel")
    async def battery_find_cancel() -> dict[str, Any]:
        return await asyncio.to_thread(battery.cancel_find)

    @app.post("/api/battery/pair", response_model=None)
    async def battery_pair(req: BatteryPairRequest) -> dict[str, Any] | JSONResponse:
        """Pair this robot with these packs (replaces the paired list)."""
        try:
            return await asyncio.to_thread(
                battery.pair, [p.model_dump() for p in req.packs]
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.post("/api/battery/unpair", response_model=None)
    async def battery_unpair(
        req: BatteryPackRef | None = None,
    ) -> dict[str, Any] | JSONResponse:
        """Forget one pack, or every pack with no body."""
        try:
            return await asyncio.to_thread(
                battery.unpair, None if req is None else req.address
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    # -- Jelly safety board (software E-stop) --------------------------------
    #
    # Never gated on the launch reservation or a running operation: a stop
    # must go out whatever else the server is doing.

    @app.get("/api/safety/status")
    async def safety_status() -> dict[str, Any]:
        """The safety board's E-stop chain, or ``detected: False`` without one."""
        return safety.status()

    @app.post("/api/safety/stop", response_model=None)
    async def safety_stop() -> dict[str, Any] | JSONResponse:
        """Software E-stop: cut power to Axol, confirmed by the board."""
        try:
            return await asyncio.to_thread(safety.stop)
        except (SafetyError, TimeoutError) as exc:
            return JSONResponse(
                {"error": str(exc) or "The stop was not confirmed. Press the E-Stop."},
                status_code=503,
            )

    @app.post("/api/safety/start", response_model=None)
    async def safety_start() -> dict[str, Any] | JSONResponse:
        """Remote start: switch power back on, like the green on-switch."""
        try:
            return await asyncio.to_thread(safety.start)
        except (SafetyError, TimeoutError) as exc:
            return JSONResponse(
                {"error": str(exc) or "Power did not come on."},
                status_code=409,
            )

    @app.post("/api/safety/power-cycle", response_model=None)
    async def safety_power_cycle() -> dict[str, Any] | JSONResponse:
        """Cut power and restore it a few seconds later: resets every motor."""
        # Held for the whole cycle, so no operation starts while power is off.
        async with session_launch_reservation:
            if runner.is_running() or _diagnostic_session_active():
                return JSONResponse(
                    {
                        "error": "Stop the running operation before you "
                        "power-cycle the motors."
                    },
                    status_code=409,
                )
            try:
                return await asyncio.to_thread(safety.power_cycle)
            except (SafetyError, TimeoutError) as exc:
                return JSONResponse(
                    {"error": str(exc) or "Power did not come back on."},
                    status_code=409,
                )

    @app.get("/api/can/interfaces", response_model=None)
    async def can_interfaces() -> dict[str, Any] | JSONResponse:
        """SocketCAN inventory, trusted profiles, and discovery state."""
        # The discovery worker owns the launch reservation across root
        # mutation. Do not wait behind it: expose `running` so every tab
        # suppresses connection while the interfaces are being renamed.
        if _discovery_running():
            return await _can_inventory(observe_discovery=False)
        async with session_launch_reservation:
            return await _can_inventory()

    @app.post("/api/can/discover", response_model=None)
    async def can_discover(force: bool = False) -> dict[str, Any] | JSONResponse:
        """Positively identify and persist fresh Axol/Mantis hub roles."""
        if os.geteuid() != 0:
            return JSONResponse(
                {"error": "automatic CAN discovery requires root axol serve"},
                status_code=403,
            )
        task = await _launch_or_join_can_discovery(force=force)
        if isinstance(task, JSONResponse):
            return task
        # Request cancellation must not cancel a thread performing root setup.
        # The process-owned task remains strongly referenced and shutdown joins it.
        await asyncio.shield(task)
        return await _can_inventory()

    @app.get("/api/can/identify-arms")
    async def arm_identification_state() -> dict[str, Any]:
        """Progress of the arm identification; polling it keeps it alive."""
        nonlocal arm_identification_seen
        arm_identification_seen = time.monotonic()
        if arm_identification is None:
            return {"phase": "idle"}
        return arm_identification.payload()

    @app.post("/api/can/identify-arms")
    async def start_arm_identification(
        arm: Literal["left", "right"] = "left",
        confirm: bool = False,
    ) -> JSONResponse:
        """Start waiting for the operator to move ``arm``, or switch arms.

        ``confirm``: with only one arm answering, the operator says it is
        ``arm``. Without it that arm's movement is not taken as an answer.
        """
        nonlocal arm_identification, arm_identification_seen, can_discovery_task
        from ..cli.can.arm_motion import ArmIdentification

        if os.geteuid() != 0:
            return JSONResponse(
                {"error": "Run `axol can.setup` in a terminal to identify the arms."},
                status_code=403,
            )
        arm_identification_seen = time.monotonic()
        async with can_discovery_launch:
            if _discovery_running():
                if (
                    arm_identification is not None
                    and arm_identification.phase in {"starting", "waiting"}
                    and not arm_identification.cancelled
                ):
                    arm_identification.choose(arm, confirm=confirm)
                    return JSONResponse(arm_identification.payload())
                return JSONResponse(
                    {
                        "error": "The hardware is still being checked. Try again soon.",
                        "retryable": True,
                    },
                    status_code=409,
                )
            await session_launch_reservation.acquire()
            if runner.is_running() or _diagnostic_session_active():
                session_launch_reservation.release()
                return JSONResponse(
                    {
                        "error": "Stop the running operation or test first.",
                        "retryable": False,
                    },
                    status_code=409,
                )
            # The wait for the reservation may have outlasted the poll window.
            arm_identification_seen = time.monotonic()
            arm_identification = ArmIdentification(arm, confirm_lone=not confirm)
            can_discovery_task = asyncio.create_task(
                _run_arm_identification(arm_identification),
                name="arm-identification",
            )
            return JSONResponse(arm_identification.payload())

    @app.delete("/api/can/identify-arms")
    async def cancel_arm_identification() -> dict[str, Any]:
        """Stop waiting. Nothing is saved unless an arm was already found."""
        if arm_identification is None:
            return {"phase": "idle"}
        arm_identification.cancel()
        return arm_identification.payload()

    @app.get("/api/robot/motors/{arm}/{joint}")
    async def robot_motor_details(arm: str, joint: str) -> JSONResponse:
        """One-motor full readout (the ``motor.info`` set) over the idle link."""
        async with session_launch_reservation:
            try:
                details = await asyncio.to_thread(robot.motor_details, arm, joint)
            except KeyError:
                return JSONResponse({"error": "unknown motor"}, status_code=404)
            except RuntimeError as exc:
                return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse(details)

    @app.get("/api/robot/motors/{arm}/{joint}/config")
    async def robot_motor_config(arm: str, joint: str) -> JSONResponse:
        """Every configuration parameter of one motor, over the idle link."""
        async with session_launch_reservation:
            try:
                config = await asyncio.to_thread(robot.motor_config, arm, joint)
            except KeyError:
                return JSONResponse({"error": "unknown motor"}, status_code=404)
            except RuntimeError as exc:
                return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse(config)

    @app.post("/api/robot/motors/{arm}/{joint}/config")
    async def robot_motor_config_write(
        arm: str, joint: str, req: MotorConfigWriteRequest
    ) -> JSONResponse:
        """Write one configuration parameter (persisted to flash) and read it back."""
        async with session_launch_reservation:
            try:
                result = await asyncio.to_thread(
                    robot.set_motor_config,
                    arm,
                    joint,
                    req.param,
                    req.value,
                    allow_protected=req.allowProtected,
                )
            except KeyError:
                return JSONResponse({"error": "unknown motor"}, status_code=404)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            except RuntimeError as exc:
                return JSONResponse({"error": str(exc)}, status_code=409)
            except (MotorError, TimeoutError) as exc:
                return JSONResponse(
                    {"error": f"write failed: {exc or 'timed out'}"}, status_code=502
                )
        return JSONResponse(result)

    # -- motor telemetry (diagnostics dashboard) -----------------------------

    @app.get("/api/telemetry")
    async def telemetry_snapshot() -> dict[str, Any]:
        """Link state + latest fast frame + latest slow sweep for every motor."""
        return hub.snapshot()

    @app.get("/api/telemetry/history")
    async def telemetry_history(
        seconds: float = 120.0, max_frames: int = 2000
    ) -> dict[str, Any]:
        """Buffered telemetry frames for chart backfill on page load.

        ``slow`` carries the 1 Hz sweep history (temperature/voltage) so the
        temperature chart backfills too.
        """
        return {
            "frames": hub.history(seconds, max_frames),
            "slow": hub.slow_history(seconds),
            "timing": hub.timing_history(seconds, max_frames),
        }

    @app.websocket("/api/telemetry/ws")
    async def telemetry_ws(ws: WebSocket) -> None:
        """Live motor + control timing stream (see :mod:`.telemetry`)."""
        await ws.accept()
        queue = hub.subscribe()
        try:
            await ws.send_json({"type": "hello", **hub.snapshot()})
            async with contextlib.aclosing(
                _stream_until_disconnect(ws, queue)
            ) as stream:
                async for message in stream:
                    await ws.send_json(message)
        except WebSocketDisconnect:
            pass
        finally:
            hub.unsubscribe(queue)

    # -- lidar (live scans for the 3D views) ---------------------------------

    @app.get("/api/lidar/status")
    async def lidar_status() -> dict[str, Any]:
        """Whether a lidar is set up, so the panel knows to show its view."""
        configured = await asyncio.to_thread(lidar_configured)
        return {"configured": configured}

    @app.get("/api/lidar/maps")
    async def lidar_maps() -> dict[str, Any]:
        """Saved maps (``axol nav.map``) the Sensors page can show."""
        from ..nav.mapping import list_maps

        return {"maps": await asyncio.to_thread(list_maps)}

    @app.delete("/api/lidar/maps/{name}", response_model=None)
    async def delete_lidar_map(name: str) -> dict[str, Any] | JSONResponse:
        """Delete a saved map, unless the robot is using it."""
        from ..nav.mapping import list_maps

        try:
            await asyncio.to_thread(lidar_hub.delete_map, name)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except MapInUseError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

        return {"maps": await asyncio.to_thread(list_maps)}

    @app.websocket("/api/lidar/ws")
    async def lidar_ws(
        ws: WebSocket,
        points: int = DEFAULT_POINTS,
        map: bool = False,
    ) -> None:
        """Live lidar frames in the base frame (see :mod:`.lidar_link`).

        ``points`` caps the points per frame (about 10 frames a second).
        ``map`` adds the live map and the robot's pose on it.
        """
        await lidar_socket(ws, lidar_hub, {"points": points, "map": map})

    # -- the fused 3D scene (see .scene_link) ---------------------------------

    @app.get("/api/scene/status")
    async def scene_status() -> dict[str, Any]:
        """The scene's state, cameras and size (the socket's status message),
        with the camera calibration Teleop uses (``calibration``)."""
        status = await asyncio.to_thread(scene_hub.status)
        return {**status, "calibration": await asyncio.to_thread(_calibration_status)}

    @app.get("/api/calibration/status")
    async def calibration_status() -> dict[str, Any]:
        """Whether Teleop uses the camera calibration, what is applied and
        why anything isn't (see :mod:`almond_axol.kinematics.calibrated`)."""
        return await asyncio.to_thread(_calibration_status)

    @app.websocket("/api/scene/ws")
    async def scene_ws(
        ws: WebSocket,
        lod: int | None = None,
        budget: int | None = None,
        focus: str | None = None,
        live: str | None = None,
        clouds: str | None = None,
        views: str | None = None,
    ) -> None:
        """Voxel chunks of the fused scene, its status, camera poses, pick
        replies and, with ``live=1``, the live view, with ``clouds=1`` the
        live point clouds, with ``views=1`` the captured views (see
        :mod:`.scene_link`)."""
        await scene_socket(
            ws,
            scene_hub,
            {
                "lod": lod,
                "budget": budget,
                "focus": focus,
                "live": live,
                "clouds": clouds,
                "views": views,
            },
            client="panel",
        )

    # -- diagnostics runs (script launches with telemetry capture) -----------

    async def _watch_diagnostics_run(
        meta: dict[str, Any] | None,
        session: Session,
        uses_can_bus: bool,
        uses_cameras: bool,
    ) -> None:
        """Wait for exit, release lifetime hardware leases, and persist the run."""
        queue = manager.subscribe(session)
        try:
            while session.status in ("starting", "running", "stopping"):
                try:
                    line = await asyncio.wait_for(queue.get(), timeout=2.0)
                except asyncio.TimeoutError:
                    continue  # re-check status: end-of-stream may have raced us
                if line is None:
                    break
        finally:
            manager.unsubscribe(session, queue)
            if uses_can_bus or uses_cameras:
                # The process status is already terminal here, so retain the
                # shared reservation explicitly until the idle link owns CAN
                # again and any camera lease is cleared. The launch lock makes
                # the pending-check and discard atomic with every launch and
                # direct camera endpoint.
                async with session_launch_reservation:
                    try:
                        if uses_can_bus:
                            try:
                                await asyncio.to_thread(robot.reacquire)
                            finally:
                                await asyncio.to_thread(jelly.reacquire)
                    finally:
                        if uses_can_bus:
                            diagnostic_cleanup_pending.discard(session.id)
                        if uses_cameras:
                            camera_cleanup_pending.discard(session.id)
        if meta is not None:
            await asyncio.to_thread(
                runs.finalize,
                meta,
                session.status,
                session.exit_code,
                list(session.log),
            )

    async def _launch_subprocess_command(
        command_id: str,
        args: dict[str, Any],
        *,
        stdin_pipe: bool,
    ) -> tuple[Any, Session, bool, bool] | JSONResponse:
        """Atomically reserve shared hardware and spawn one catalog command."""
        command = COMMANDS.get(command_id)
        if command is None:
            return JSONResponse(
                {"error": f"unknown command: {command_id}"}, status_code=400
            )
        if command.beside_teleop:
            async with session_launch_reservation:
                current = runner.current()
                if (
                    not runner.is_running()
                    or current is None
                    or current.command_id != "teleop"
                ):
                    return JSONResponse(
                        {"error": f"Start Teleop first, then run {command.label}."},
                        status_code=409,
                    )
                if _listener_active() or _diagnostic_session_active():
                    return JSONResponse(
                        {"error": "Another session is running. Stop it first."},
                        status_code=409,
                    )
                try:
                    launch_args = normalize_boolean_args(command_id, args)
                except ValueError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=400)
                session = await manager.start(
                    command_id, launch_args, stdin_pipe=stdin_pipe
                )
                return command, session, False, False
        await _free_robot()

        async with session_launch_reservation:
            # Subprocess-backed commands do not pass through OperationRunner,
            # so fold their declared shared settings here. This stays inside
            # the launch reservation and must happen before profile/fault
            # scoping and argv construction so the checks, process, session,
            # and history share one effective launch.
            try:
                launch_args = normalize_boolean_args(
                    command_id, settings.merged_args(command_id, args)
                )
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            if runner.is_running():
                return JSONResponse(
                    {"error": "An operation is running. Stop it first."},
                    status_code=409,
                )
            if _diagnostic_session_active():
                return JSONResponse(
                    {"error": "Another session is running. Stop it first."},
                    status_code=409,
                )
            profile = robot.profile()
            if profile not in command.hardware_profiles:
                allowed = " or ".join(command.hardware_profiles)
                return JSONResponse(
                    {
                        "error": f"{command.label} requires the {allowed} "
                        f"hardware profile; the connected profile is {profile}"
                    },
                    status_code=409,
                )
            if command.drives_motors and not _off_arm_motor_launch(
                command_id, launch_args, robot.status()
            ):
                status = robot.status()
                if status.get("profile") != profile:
                    return JSONResponse(
                        {
                            "error": "The robot link profile changed during launch; "
                            "retry after reconnecting."
                        },
                        status_code=409,
                    )
                launch_args, link_error = _prepare_motor_launch_args(
                    command_id,
                    status,
                    launch_args,
                )
                if link_error is not None:
                    return JSONResponse({"error": link_error}, status_code=409)
                # Session metadata retains the full submitted/effective mapping,
                # while build_argv deliberately drops unknown keys. Apply the
                # same schema boundary to safety scoping so an ignored key cannot
                # hide a fault on hardware the spawned process will still drive.
                valid_scope_keys = get_schema(command_id).emit
                fault_scope_args = {
                    key: value
                    for key, value in launch_args.items()
                    if key in valid_scope_keys
                }
                # ROM enable: --joints picks what is *swept*. Its bring-up
                # probes each bus and brings up every motor that answers, so
                # an unreachable unselected joint is one the run treats as
                # absent (a bench wrist assembly on a single adapter) and
                # must not block it — while any fault on a selected joint, or
                # an error state on a reachable unselected one, still does.
                rom_enable = command_id == "diag.arm-cycle"
                if command_id == "diag.lift-cycle":
                    # Lift cycle never touches grippers. Keep its arm/side
                    # scoping, but do not block it on an unrelated gripper
                    # fault from the idle survey. Only the two side flags from
                    # this command's schema may narrow the scope: arbitrary
                    # request keys are dropped by build_argv and must not be
                    # able to hide a fault on hardware the process will drive.
                    fault_scope_args = {
                        key: launch_args[key]
                        for key in ("no_left", "no_right")
                        if key in launch_args
                    }
                    fault_scope_args["joints"] = ",".join(
                        joint.name for joint in ARM_JOINTS
                    )
                fault_response = await _motor_fault_response(
                    scope_args=fault_scope_args,
                    unselected_joints_only_skip_absent=rom_enable,
                )
                if fault_response is not None:
                    return fault_response

            # A camera-only diagnostic (ZED cable check) doesn't touch the CAN
            # bus, so leave the idle motor telemetry streaming while it runs.
            uses_can_bus = command.uses_can_bus
            uses_cameras = command.uses_cameras
            if uses_can_bus:
                try:
                    await asyncio.to_thread(robot.release)
                except Exception as exc:  # noqa: BLE001 - preserve safety lockout
                    return JSONResponse(
                        {
                            "error": "Could not release the robot CAN link; the "
                            "command was not started and hardware remains locked. "
                            f"Reconnect the robot link before retrying: {exc}"
                        },
                        status_code=409,
                    )
                # The lift helpers and lift cycle open Jelly's buses, so the
                # idle Jelly links hand theirs over for the run as well.
                try:
                    await asyncio.to_thread(jelly.release)
                except Exception as exc:  # noqa: BLE001 - preserve safety lockout
                    await asyncio.to_thread(robot.reacquire)
                    return JSONResponse(
                        {
                            "error": "Could not release the Jelly CAN link; the "
                            "command was not started. Reconnect the Jelly wheels "
                            f"/ lift before retrying: {exc}"
                        },
                        status_code=409,
                    )
                # The setup commands are what puts a moved cable right.
                if command.category != "Setup" and await _cables_moved(set()):
                    await asyncio.to_thread(robot.reacquire)
                    await asyncio.to_thread(jelly.reacquire)
                    return _refuse_moved_cables()
            try:
                session = await manager.start(
                    command_id, launch_args, stdin_pipe=stdin_pipe
                )
            except Exception:
                if uses_can_bus:
                    await asyncio.to_thread(robot.reacquire)
                    await asyncio.to_thread(jelly.reacquire)
                raise

            if uses_can_bus:
                if session.status == "error":
                    await asyncio.to_thread(robot.reacquire)
                    await asyncio.to_thread(jelly.reacquire)
                else:
                    diagnostic_cleanup_pending.add(session.id)
            if uses_cameras and session.status != "error":
                camera_cleanup_pending.add(session.id)
            return command, session, uses_can_bus, uses_cameras

    @app.post("/api/diagnostics/run")
    async def diagnostics_run(req: DiagnosticsRunRequest) -> JSONResponse:
        # Diagnostics commands open the CAN bus (or reconfigure its interfaces)
        # themselves, so the launch does the same single-owner dance as the
        # in-process operations: refuse while something else owns the bus, and
        # hand the idle link's buses over for the duration of the run.
        # A writable stdin lets the UI answer the diagnostic's hands-on prompts
        # (the "Continue" button) via /input below.
        launched = await _launch_subprocess_command(
            req.command, req.args, stdin_pipe=True
        )
        if isinstance(launched, JSONResponse):
            return launched
        command, session, uses_can_bus, uses_cameras = launched
        # Only the Diagnostics tests are recorded in the run history; the
        # ad-hoc launches (CAN bring-up, motor calibration tools) still get
        # the bus handover + prompt plumbing but leave no record behind.
        record = command.category == "Diagnostics"
        meta = runs.begin(session.id, req.command, session.args) if record else None
        if session.status == "error":
            if meta is not None:
                await asyncio.to_thread(
                    runs.finalize,
                    meta,
                    session.status,
                    session.exit_code,
                    list(session.log),
                )
        else:
            asyncio.create_task(
                _watch_diagnostics_run(meta, session, uses_can_bus, uses_cameras)
            )
        return JSONResponse({"run": meta, "session": session.to_dict()})

    @app.get("/api/diagnostics/runs")
    async def diagnostics_runs() -> dict[str, Any]:
        return {"runs": await asyncio.to_thread(runs.list)}

    @app.delete("/api/diagnostics/runs")
    async def diagnostics_runs_clear() -> dict[str, Any]:
        """Delete the whole run history (the dashboard's Clear button)."""
        return {"removed": await asyncio.to_thread(runs.clear)}

    # -- lift, safety board and Mantis firmware upload -----------------------
    #
    # The dashboard's "Update lift firmware" dialog uploads the raw
    # firmware.bin here first; the validated image is stored on the host and
    # its path filled into the lift.update run's --firmware argument.

    async def _upload_firmware(
        request: Request,
        parse: Callable[[bytes], lift_firmware.FirmwareImage],
        store: Callable[[lift_firmware.FirmwareImage], Path],
    ) -> JSONResponse:
        data = bytearray()
        async for part in request.stream():
            data += part
            if len(data) > lift_firmware.MAX_IMAGE_BYTES:
                return JSONResponse(
                    {
                        "error": "the file is larger than a firmware "
                        f"partition ({lift_firmware.MAX_IMAGE_BYTES} bytes)"
                    },
                    status_code=413,
                )
        try:
            image = parse(bytes(data))
        except lift_firmware.FirmwareUpdateError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        try:
            path = await asyncio.to_thread(store, image)
        except OSError as exc:
            return JSONResponse(
                {"error": f"could not store the firmware on the host: {exc}"},
                status_code=500,
            )
        return JSONResponse(
            {
                "path": str(path),
                "version": image.version,
                "built": image.built,
                "buildId": f"0x{image.build_id:08x}",
                "size": len(image.data),
            }
        )

    @app.post("/api/lift/firmware", response_model=None)
    async def upload_lift_firmware(request: Request) -> JSONResponse:
        return await _upload_firmware(
            request, lift_firmware.FirmwareImage.parse, lift_firmware.store_upload
        )

    # The same for `safety.update`: only a safety board firmware.bin passes.
    @app.post("/api/safety/firmware", response_model=None)
    async def upload_safety_firmware(request: Request) -> JSONResponse:
        return await _upload_firmware(
            request, safety_firmware.parse_image, safety_firmware.store_upload
        )

    # The same for `mantis.update`: only a Mantis firmware.bin passes.
    @app.post("/api/mantis/firmware", response_model=None)
    async def upload_mantis_firmware(request: Request) -> JSONResponse:
        return await _upload_firmware(
            request, mantis_firmware.parse_image, mantis_firmware.store_upload
        )

    @app.get("/api/diagnostics/runs/{run_id}")
    async def diagnostics_run_data(run_id: str) -> JSONResponse:
        data = await asyncio.to_thread(runs.load, run_id)
        if data is None:
            return JSONResponse({"error": "unknown run"}, status_code=404)
        return JSONResponse(data)

    # -- tuning runs (sine/step probes, motion replays, offline suites) -------
    #
    # These are the artifacts the tuning library persists under
    # ~/.almond/diagnostics/tuning/ (see almond_axol.tuning.runs). Distinct
    # from the diagnostics run *history* above: a tuning run is a scored
    # experiment with full time series, made for charting and A/B comparison.

    @app.get("/api/tuning/gains")
    async def tuning_gains() -> dict[str, Any]:
        """Effective per-joint control gains for both arms.

        Shipping defaults from ``config.py`` with this robot's calibration
        file overlaid — exactly what a tuning run uses when a gain field is
        left empty. The workbench shows these as the slider baselines.
        ``kd_host_hz`` is resolved to the shared default where a joint
        doesn't set its own band centre. ``wire_modes`` carries each joint's
        configured controller (``mit`` impedance or ``a4`` firmware position
        loop): the Recorded-motion tab's per-joint controller picker seeds
        from it, since a run adds ``--a4`` joints on top of the config.
        """
        import math

        from ..constants import ARM_JOINTS
        from ..robot.config import AxolConfig
        from ..robot.control import DAMP_BP_Q, DAMP_BP_W0

        def _load() -> dict[str, Any]:
            cfg = AxolConfig()
            out: dict[str, Any] = {}
            wire: dict[str, Any] = {}
            for side in ("left", "right"):
                arm_cfg = getattr(cfg, side)
                joints: dict[str, Any] = {}
                modes: dict[str, str] = {}
                for j in ARM_JOINTS:
                    jc = getattr(arm_cfg, j.value)
                    modes[j.value] = str(jc.wire_mode).lower()
                    joints[j.value] = {
                        "kp": jc.kp,
                        "kd": jc.kd,
                        "kd_host": jc.kd_host,
                        "kd_host_hz": (
                            jc.kd_host_hz
                            if jc.kd_host_hz is not None
                            else round(DAMP_BP_W0 / (2 * math.pi), 1)
                        ),
                        "kd_host_q": (
                            jc.kd_host_q if jc.kd_host_q is not None else DAMP_BP_Q
                        ),
                        "j_eff": jc.j_eff,
                        "stiction_gain": jc.stiction_gain,
                        "stiction_load_gain": jc.stiction_load_gain,
                        "dither_nm": jc.dither_nm,
                        "stribeck_gain": jc.stribeck_gain,
                        # Firmware position-loop set (tune.motion's
                        # ``firmware.*`` overrides): the grid's baselines.
                        **{
                            f"firmware.{name}": getattr(jc.firmware, name)
                            for name in (
                                "position_kp",
                                "speed_kp",
                                "speed_ki",
                                "planner_accel",
                                "cap_track",
                                "planner_lead_ms",
                                "tf_rated_current_a",
                            )
                        },
                    }
                out[side] = joints
                wire[side] = modes
            return {"gains": out, "wire_modes": wire}

        return await asyncio.to_thread(_load)

    @app.get("/api/tuning/runs")
    async def tuning_runs() -> dict[str, Any]:
        from ..tuning import list_runs

        return {"runs": await asyncio.to_thread(list_runs)}

    @app.delete("/api/tuning/runs")
    async def tuning_runs_clear() -> dict[str, Any]:
        from ..tuning import clear_runs

        return {"removed": await asyncio.to_thread(clear_runs)}

    @app.get("/api/tuning/runs/{run_id}")
    async def tuning_run_data(run_id: str, max_points: int = 4000) -> JSONResponse:
        """One run's metadata plus its time series, decimated for charting.

        ``max_points`` caps each series' length (stride decimation — plenty
        for on-screen charts; the full-resolution NPZ stays on disk for
        offline analysis). NaN samples become null in the JSON.
        """
        from ..tuning import load_run

        loaded = await asyncio.to_thread(load_run, run_id)
        if loaded is None:
            return JSONResponse({"error": "unknown run"}, status_code=404)
        meta, series = loaded

        def _decimate() -> dict[str, list[float | None]]:
            def to_json(col: np.ndarray, stride: int) -> list[float | None]:
                return [float(v) if math.isfinite(v) else None for v in col[::stride]]

            out: dict[str, list[float | None]] = {}
            for key, arr in series.items():
                a = np.asarray(arr, dtype=float)
                if a.ndim == 0 or len(a) == 0:
                    continue
                stride = max(1, len(a) // max(max_points, 2))
                if a.ndim == 1:
                    out[key] = to_json(a, stride)
                else:
                    # Multi-column series (e.g. a motion run's N×14 joint
                    # matrix) become one flat key per column, "<key>/<i>";
                    # column names live in meta.params (e.g. "columns").
                    cols = a.reshape(len(a), -1)
                    for i in range(cols.shape[1]):
                        out[f"{key}/{i}"] = to_json(cols[:, i], stride)
            return out

        return JSONResponse(
            {"meta": meta, "series": await asyncio.to_thread(_decimate)}
        )

    @app.delete("/api/tuning/runs/{run_id}")
    async def tuning_run_delete(run_id: str) -> JSONResponse:
        from ..tuning import delete_run

        if not await asyncio.to_thread(delete_run, run_id):
            return JSONResponse({"error": "unknown run"}, status_code=404)
        return JSONResponse({"deleted": run_id})

    @app.get("/api/tuning/motions")
    async def tuning_motions() -> dict[str, Any]:
        """The reference motions in ~/.almond/motions for tune.motion replays."""
        from ..tuning.motion import list_motions

        def _list() -> list[dict[str, Any]]:
            return [
                {
                    "name": m.name,
                    "rate": m.rate,
                    "samples": len(m.q),
                    "durationS": len(m.q) / m.rate if m.rate else 0.0,
                    "meta": m.meta,
                }
                for m in list_motions()
            ]

        return {"motions": await asyncio.to_thread(_list)}

    @app.get("/api/tuning/recordings")
    async def tuning_recordings() -> dict[str, Any]:
        """The flight recordings motion.build can consume, newest first.

        From either recorder: a teleop session (``--teleop.record``) or a
        hand-guided gravity-comp one (``--record``). Feeds the workbench's
        Build-motion recording picker.
        """
        from ..teleop.recorder import list_recordings

        def _list() -> list[dict[str, Any]]:
            return [
                {
                    "name": r["name"],
                    "kind": r["kind"],
                    "modifiedAt": r["modified_at"],
                    "durationS": r["duration_s"],
                }
                for r in list_recordings()
            ]

        return {"recordings": await asyncio.to_thread(_list)}

    # -- local ZED cameras ---------------------------------------------------

    @app.get("/api/cameras/detect", response_model=None)
    async def cameras_detect() -> dict[str, Any] | JSONResponse:
        """List locally connected ZED cameras (serial, model, mono/stereo)."""
        async with camera_reservation, session_launch_reservation:
            if runner.is_running() or _camera_session_active():
                return JSONResponse(
                    {"error": "cannot detect cameras while they are in use"},
                    status_code=409,
                )
            return await asyncio.to_thread(_detect_cameras)

    @app.get("/api/cameras/preview/{serial}", response_model=None)
    async def camera_preview(serial: int) -> Response | JSONResponse:
        """One live JPEG frame from a connected ZED, so operators can tell
        which physical camera a serial belongs to. Cameras are exclusive:
        refused while an operation may be using them."""
        async with camera_reservation, session_launch_reservation:
            if runner.is_running() or _camera_session_active():
                return JSONResponse(
                    {"error": "cannot preview cameras while they are in use"},
                    status_code=409,
                )

            def _capture() -> bytes:
                from ..zed.snapshot import snapshot_jpeg

                return snapshot_jpeg(serial)

            try:
                data = await asyncio.to_thread(_capture)
            except ImportError:
                return JSONResponse(
                    {"error": "pyzed is not installed. Run `axol zed.install` first."},
                    status_code=503,
                )
            except KeyError as exc:
                return JSONResponse({"error": str(exc)}, status_code=404)
            except Exception as exc:  # noqa: BLE001 - surface capture errors to the UI
                return JSONResponse(
                    {"error": f"{type(exc).__name__}: {exc}"}, status_code=502
                )
            return Response(
                content=data,
                media_type="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )

    @app.post("/api/cameras/restart-daemon")
    async def cameras_restart_daemon() -> JSONResponse:
        """Restart the ZED X daemon so cameras plugged in after boot enumerate."""
        async with camera_reservation, session_launch_reservation:
            if runner.is_running() or _camera_session_active():
                return JSONResponse(
                    {"error": "cannot restart the ZED daemon while cameras are in use"},
                    status_code=409,
                )

            def _restart() -> dict[str, Any]:
                try:
                    from ..zed import restart_zed_daemon

                    restart_zed_daemon()
                    return {"ok": True, "error": None}
                except Exception as exc:  # noqa: BLE001 - surface to the UI
                    return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            result = await asyncio.to_thread(_restart)
            return JSONResponse(result, status_code=200 if result["ok"] else 500)

    # -- shared operator settings (see serve/settings.py) --------------------

    def robot_model() -> str:
        """The Axol version runs on this host would use: mobile when Jelly is on.

        Derived (Jelly attached and not switched off, or an explicit
        ``kinematics.robot_model``), so the panel's robot viewer shows the same
        body the IK solver keeps the arms clear of.
        """
        try:
            return resolve_robot_model(store=settings).value
        except Exception:  # noqa: BLE001 - a bad value must not hide the settings
            _logger.exception("could not resolve the Axol version; showing classic")
            return "classic"

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        """Stored shared settings + the schemas describing every category."""
        return {
            **settings.snapshot(),
            "robotModel": robot_model(),
            "schema": settings_schema(),
            "advancedSchema": advanced_schema(),
        }

    @app.put("/api/settings")
    async def put_settings(req: SettingsUpdateRequest) -> JSONResponse:
        try:
            snapshot = settings.update(
                values=req.values,
                cameras=req.cameras
                if (req.camerasSet or req.cameras is not None)
                else ...,
                advanced=req.advanced,
            )
        except (KeyError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except OSError:
            return JSONResponse(
                {"error": "could not securely write the shared settings"},
                status_code=500,
            )
        # The Jelly switches (or an explicit kinematics.robot_model) may have
        # just changed which Axol version runs.
        return JSONResponse({**snapshot, "robotModel": robot_model()})

    def quest_calibration_key() -> object:
        snapshot = settings.snapshot()
        values = snapshot.get("values")
        return (
            values.get("mantis.quest_tracker_key") if isinstance(values, dict) else None
        )

    async def redacted_json_body(
        request: Request,
    ) -> tuple[dict[str, Any] | None, JSONResponse | None]:
        """Parse a JSON object without echoing a possibly secret request body."""
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001 - parser detail may contain body data
            return None, JSONResponse(
                {"error": "request body must be valid JSON"}, status_code=400
            )
        if not isinstance(body, dict):
            return None, JSONResponse(
                {"error": "request body must be a JSON object"}, status_code=400
            )
        return body, None

    # -- tracker setup files -------------------------------------------------

    @app.put("/api/tracker/lighthouse/quality", response_model=None)
    async def put_lighthouse_quality(request: Request) -> JSONResponse:
        """Choose the standard or strict Lighthouse tracking policy."""
        from ..tracker.config import (
            load_tracker_config,
            save_tracker_config,
            validate_lighthouse_quality,
        )

        body, error = await redacted_json_body(request)
        if error is not None:
            return error
        try:
            mode = validate_lighthouse_quality(body.get("mode"))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if runner.is_running() or _diagnostic_session_active():
            # A running bridge resolved its policy at startup; changing it
            # underneath would make the panel describe a policy not in force.
            return JSONResponse(
                {"error": "stop the running operation before changing this"},
                status_code=409,
            )

        def save() -> None:
            config = load_tracker_config()
            config.lighthouse_quality = mode
            save_tracker_config(config)

        try:
            await asyncio.to_thread(save)
        except OSError:
            return JSONResponse(
                {"error": "could not write the tracker configuration"},
                status_code=400,
            )
        return JSONResponse({"mode": mode})

    @app.get("/api/tracker/calibration/{source}", response_model=None)
    async def get_tracker_calibration(source: str) -> JSONResponse:
        """Measured TCP calibration for the exact active tracker identities."""
        from .tracker_setup import TrackerSetupError, calibration_snapshot

        try:
            result = await asyncio.to_thread(
                calibration_snapshot, source, quest_calibration_key()
            )
        except TrackerSetupError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except OSError:
            return JSONResponse(
                {"error": "could not inspect the tracker calibration"},
                status_code=400,
            )
        return JSONResponse(result)

    @app.put("/api/tracker/calibration/{source}", response_model=None)
    async def put_tracker_calibration(source: str, request: Request) -> JSONResponse:
        """Merge measured TCP calibration for one or both Mantis sides."""
        from .tracker_setup import TrackerSetupError, save_calibration

        body, error = await redacted_json_body(request)
        if error is not None:
            return error
        try:
            result = await asyncio.to_thread(
                save_calibration, source, body, quest_calibration_key()
            )
        except TrackerSetupError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except OSError:
            return JSONResponse(
                {"error": "could not write the tracker calibration"},
                status_code=400,
            )
        return JSONResponse(result)

    @app.delete("/api/tracker/calibration/{source}/{side}", response_model=None)
    async def delete_tracker_calibration(
        source: str, side: str, key: str, active_key: str, revision: str
    ) -> JSONResponse:
        """Remove one selected relevant override under an active-key guard."""
        from .tracker_setup import TrackerSetupError, remove_calibration

        try:
            result = await asyncio.to_thread(
                remove_calibration,
                source,
                side,
                key,
                active_key,
                revision,
                quest_calibration_key(),
            )
        except TrackerSetupError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except OSError:
            return JSONResponse(
                {"error": "could not remove the tracker calibration"},
                status_code=400,
            )
        return JSONResponse(result)

    @app.get("/api/tracker/bindings", response_model=None)
    async def get_tracker_bindings() -> dict[str, Any] | JSONResponse:
        """Saved bindings plus non-invasive setup readiness for each source."""

        def inspect() -> dict[str, Any]:
            from ..cli.tracker_install import lighthouse_readiness
            from ..mantis.calibration import (
                DESIGN_TCP_TRANSFORMS,
                INVALID_TRANSFORM_ENTRY,
                candidate_transform_for,
                design_transform_for,
                has_conflicting_transform_override,
                load_tcp_transforms,
                parse_quest_tracker_key,
                select_quest_transform_key,
            )
            from ..tracker import load_tracker_config
            from ..tracker.lighthouse_survey import load_lighthouse_survey
            from ..tracker.lighthouse_validation import (
                is_lighthouse_serial,
                validation_snapshot,
            )
            from ..vr.server import get_last_quest_pose_datum

            config = load_tracker_config()
            transform_entry_statuses: dict[tuple[str, str], str] = {}
            transform_document_errors: list[str] = []
            saved_transforms = load_tcp_transforms(
                entry_statuses=transform_entry_statuses,
                document_errors=transform_document_errors,
            )
            bindings: dict[str, dict[str, Any]] = {}
            source_status: dict[str, dict[str, Any]] = {}

            def transform_status(
                family: str, devices: dict[str, Any]
            ) -> dict[str, str]:
                result: dict[str, str] = {}
                for side in ("left", "right"):
                    device = devices.get(side)
                    key = f"{family}:{device}" if device else family
                    if transform_document_errors:
                        result[side] = "missing"
                    elif key in saved_transforms.get(side, {}):
                        result[side] = "measured"
                    elif (
                        transform_entry_statuses.get((side, key))
                        == INVALID_TRANSFORM_ENTRY
                    ):
                        result[side] = "missing"
                    elif has_conflicting_transform_override(
                        side,
                        key,
                        saved_transforms,
                        transform_entry_statuses,
                    ):
                        result[side] = "missing"
                    elif design_transform_for(side, key) is not None:
                        result[side] = "factory"
                    elif candidate_transform_for(side, key) is not None:
                        result[side] = "candidate"
                    else:
                        result[side] = "missing"
                return result

            resolved: dict[str, dict[str, Any]] = {}
            saved = config.bindings.get("survive", {})
            left = saved.get("left")
            right = saved.get("right")
            if config.backend == "survive":
                left = config.left or left
                right = config.right or right
            resolved["survive"] = {"left": left, "right": right}
            bindings["survive"] = {
                "complete": bool(
                    left
                    and right
                    and left != right
                    and is_lighthouse_serial(left)
                    and is_lighthouse_serial(right)
                ),
                "left": left,
                "right": right,
            }

            common_quest_keys = {
                key
                for key in set(saved_transforms.get("left", {}))
                & set(saved_transforms.get("right", {}))
                if parse_quest_tracker_key(key) is not None
            }
            common_quest_keys.update(
                key
                for key, sides in DESIGN_TCP_TRANSFORMS.items()
                if "left" in sides
                and "right" in sides
                and parse_quest_tracker_key(key) is not None
            )
            configured_quest_key = settings.snapshot()["values"].get(
                "mantis.quest_tracker_key"
            )
            if configured_quest_key is not None:
                configured_quest_key = str(configured_quest_key).strip() or None
            quest_key = configured_quest_key or select_quest_transform_key(
                saved_transforms
            )
            quest_datum = (
                parse_quest_tracker_key(quest_key) if quest_key is not None else None
            )
            quest_transforms = {
                side: (
                    "measured"
                    if quest_key is not None
                    and quest_key in saved_transforms.get(side, {})
                    else "missing"
                    if quest_key is not None
                    and has_conflicting_transform_override(
                        side,
                        quest_key,
                        saved_transforms,
                        transform_entry_statuses,
                    )
                    else "factory"
                    if quest_key is not None
                    and design_transform_for(side, quest_key) is not None
                    else "candidate"
                    if quest_key is not None
                    and candidate_transform_for(side, quest_key) is not None
                    else "missing"
                )
                for side in ("left", "right")
            }
            source_status["quest"] = {
                "binding": "automatic-handedness",
                "installed": True,
                "transforms": quest_transforms,
                "calibrationKey": quest_key,
                "controllerProfile": quest_datum[0] if quest_datum else None,
                "poseSpace": quest_datum[1] if quest_datum else None,
                "availableCalibrationKeys": sorted(common_quest_keys),
                "datumStatus": (
                    "configured"
                    if quest_datum is not None
                    else "invalid"
                    if configured_quest_key is not None
                    else "ambiguous"
                    if len(common_quest_keys) > 1
                    else "missing"
                ),
                "liveDatum": get_last_quest_pose_datum(),
            }
            lighthouse = lighthouse_readiness()
            lighthouse_survey = load_lighthouse_survey()
            if lighthouse_survey is not None:
                lighthouse_survey["expectedBaseStations"] = (
                    config.expected_base_stations
                )
            source_status["lighthouse"] = {
                **lighthouse,
                "binding": bindings["survive"],
                "transforms": transform_status("survive", resolved["survive"]),
                # Last base-station survey (Check base stations / Identify):
                # libsurvive only logs a shared channel, so this is the panel's
                # sole view of it. None until a survey has run on this host.
                "baseStations": lighthouse_survey,
                "expectedBaseStations": config.expected_base_stations,
                "qualityMode": config.lighthouse_quality,
                "validation": validation_snapshot(config),
            }
            left_channel, right_channel = settings.mantis_can_channels()
            return {
                "bindings": bindings,
                "sources": source_status,
                "channels": {"left": left_channel, "right": right_channel},
            }

        async with session_launch_reservation:
            return await asyncio.to_thread(inspect)

    # -- datasets on disk (the operation panels' shared repo-id picker) --------

    def _datasets_base() -> Path | None:
        """Where ``/api/datasets`` scans (None = the LeRobot cache dir)."""
        stored_root = settings.snapshot()["values"].get("recording.root")
        return Path(str(stored_root)).expanduser() if stored_root else None

    def _dataset_root(repo_id: str) -> Path:
        from ..recording.dataset_browser import resolve_dataset
        from ..recording.datasets import lerobot_home

        return resolve_dataset(_datasets_base() or lerobot_home(), repo_id)

    @app.get("/api/datasets")
    async def get_datasets() -> dict[str, Any]:
        """Datasets on this host, newest first: LeRobot and MCAP recordings.

        Scans the shared ``recording.root`` setting when set (the directory
        collect-data writes to), otherwise the LeRobot cache dir — the same
        place replay-dataset resolves a bare repo id against.
        """
        from ..recording.datasets import list_datasets

        found = await asyncio.to_thread(list_datasets, _datasets_base())
        return {
            "datasets": [
                {
                    "repoId": d.repo_id,
                    "root": d.root,
                    "episodes": d.episodes,
                    "fps": d.fps,
                    "format": d.format,
                    "sizeBytes": d.size_bytes,
                }
                for d in found
            ]
        }

    # -- dataset preview (saved episodes' videos + task, task rename) --------
    #
    # Reads the files a recording session has already closed, so it works on
    # the dataset a live session is recording into (its snapshot names it as
    # ``dataset``); the take in progress is not listed until it is saved.
    # An MCAP recording answers the same routes (``recording.mcap.browser``),
    # read-only, with each episode's file details under ``mcap``.

    @app.get("/api/datasets/episodes", response_model=None)
    async def get_dataset_episodes(repo_id: str) -> dict[str, Any] | JSONResponse:
        """A dataset's saved episodes: length, task(s), each camera's video span."""
        from ..recording.dataset_browser import DatasetBrowseError, read_episodes

        def _read() -> dict[str, Any]:
            root = _dataset_root(repo_id)
            return {
                "repoId": repo_id,
                "root": str(root),
                **read_episodes(root).to_dict(),
            }

        try:
            return await asyncio.to_thread(_read)
        except DatasetBrowseError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ImportError as exc:
            return JSONResponse(
                {"error": f"dataset preview needs the lerobot extra ({exc})"},
                status_code=501,
            )

    @app.get("/api/datasets/episode-data", response_model=None)
    async def get_dataset_episode_data(
        repo_id: str, episode: int
    ) -> Response | JSONResponse:
        """One saved episode's state, actions, recorded gripper poses and checks.

        For the panel's dataset charts and 3D replay. A recording's control
        loop shares this process, so this only reads the file: joint-space
        episodes' gripper poses are worked out in the browser. See
        ``recording.episode_data``.
        """
        from ..recording.dataset_browser import DatasetBrowseError
        from ..recording.episode_data import read_episode_data, to_json

        def _read() -> Response:
            data = read_episode_data(_dataset_root(repo_id), episode)
            # Encoded here, off the event loop and a column at a time.
            body = to_json({"repoId": repo_id, **data})
            return Response(body, media_type="application/json")

        try:
            return await asyncio.to_thread(_read)
        except DatasetBrowseError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ImportError as exc:
            return JSONResponse(
                {"error": f"dataset preview needs the lerobot extra ({exc})"},
                status_code=501,
            )

    @app.get("/api/datasets/video", response_model=None)
    async def get_dataset_video(
        repo_id: str, episode: int, camera: str, fps: int = 0
    ) -> FileResponse | JSONResponse:
        """The mp4 holding one camera's frames for an episode (Range-capable).

        The file can hold several episodes (datasets not recorded by axol
        share chunk files); the episode listing carries the ``from``/``to``
        span the player seeks within. The mp4s' moov atom is at the end, so
        browsers rely on Range requests, which FileResponse answers.

        ``fps`` asks for the player's cut instead (what the panel uses): a
        cached file holding only the episode's span, starting at 0, with its
        index first so it starts playing before it has downloaded, and every
        Nth packet for a rate below the dataset's (Axol's all-intra 60 fps
        cameras are ~21 Mbps each, more than a Wi-Fi or Tailscale link carries
        for four at once) — see ``dataset_browser.episode_preview``.
        """
        from ..recording.dataset_browser import (
            DatasetBrowseError,
            PreviewError,
            episode_preview,
            episode_video,
        )

        def _resolve() -> Path:
            root = _dataset_root(repo_id)
            if fps > 0:
                return episode_preview(root, episode, camera, fps)
            return episode_video(root, episode, camera)[0]

        try:
            path = await asyncio.to_thread(_resolve)
        except PreviewError as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)
        except DatasetBrowseError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ImportError as exc:
            return JSONResponse({"error": str(exc)}, status_code=501)
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/datasets/mcap", response_model=None)
    async def get_dataset_mcap(
        repo_id: str, episode: int
    ) -> FileResponse | JSONResponse:
        """One MCAP episode's file, to download it (for Foxglove or a script)."""
        from ..recording.dataset_browser import DatasetBrowseError, dataset_format
        from ..recording.mcap.browser import episode_path

        def _resolve() -> Path:
            root = _dataset_root(repo_id)
            if dataset_format(root) != "mcap":
                raise DatasetBrowseError(f"{repo_id} is not an MCAP recording")
            return episode_path(root, episode)

        try:
            path = await asyncio.to_thread(_resolve)
        except DatasetBrowseError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        return FileResponse(
            path, media_type="application/octet-stream", filename=path.name
        )

    @app.put("/api/datasets/episodes/{episode}/task", response_model=None)
    async def put_episode_task(
        episode: int, req: EpisodeTaskRequest
    ) -> dict[str, Any] | JSONResponse:
        """Rename a saved episode's task, also while a session records into it.

        Serialized with the recorder's saves by the dataset's metadata lock
        (see ``recording.dataset_browser``); a save that holds it longer than
        the timeout answers 409 and the panel retries.
        """
        from ..recording.dataset_browser import (
            DatasetBrowseError,
            DatasetBusyError,
            rename_episode_task,
        )

        def _rename() -> dict[str, Any]:
            root = _dataset_root(req.repoId)
            return rename_episode_task(root, episode, req.task).to_dict()

        try:
            summary = await asyncio.to_thread(_rename)
        except DatasetBusyError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except DatasetBrowseError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except ImportError as exc:
            return JSONResponse({"error": str(exc)}, status_code=501)
        _logger.info(
            "Dataset %s: episode %d task set to %r",
            req.repoId,
            episode,
            req.task.strip(),
        )
        return {"episode": summary}

    # -- jogging (the Jog page drives the running ``jog`` operation) ---------

    def _jog_session() -> Any:
        from ..jog.session import active_session

        return active_session()

    def _jog_not_running() -> JSONResponse:
        return JSONResponse(
            {"error": "Teleop is not running. Start it from the Teleop page."},
            status_code=409,
        )

    def _scene_obstacles(avoid: bool, *, under_arm: bool = False) -> Any:
        """The 3D scene's cells for an arm plan or preview, or None (not
        wanted, no scene running, or it failed: plan as without one).
        ``under_arm``: with what it saw where the arm is now. Blocking."""
        if not avoid:
            return None
        try:
            return scene_hub.obstacles(under_arm=under_arm)
        except Exception:  # noqa: BLE001 - plan without the scene
            _logger.exception("jog: reading the scene for planning failed")
            return None

    @app.get("/api/jog/state")
    async def jog_state() -> dict[str, Any]:
        session = _jog_session()
        return {"running": session is not None, **(session.state() if session else {})}

    @app.post("/api/jog/plan", response_model=None)
    async def jog_plan(req: JogPlanRequest) -> dict[str, Any] | JSONResponse:
        from ..jog.session import JogError

        session = _jog_session()
        if session is None:
            return _jog_not_running()
        if req.targets is not None:
            targets = {
                arm: (pose.position, pose.quaternion)
                for arm, pose in req.targets.items()
            }
        elif req.arm and req.position is not None and req.quaternion is not None:
            targets = {req.arm: (req.position, req.quaternion)}
        else:
            return JSONResponse(
                {"error": "Give an arm and its target, or a target per arm."},
                status_code=422,
            )

        def _plan() -> dict[str, Any]:
            from .reach_link import falls_short, plan_reach

            obstacles = _scene_obstacles(req.avoidScene)
            plan = session.plan_arms(targets, req.grips, obstacles=obstacles)
            if req.reach and len(targets) == 1 and falls_short(plan):
                # Out of the arm's reach from here: try moving the lift
                # and base first (jog/reach.py).
                ((arm, (position, quaternion)),) = targets.items()
                reach = plan_reach(
                    session, scene_hub, arm, position, quaternion, req.grips, obstacles
                )
                if reach is not None:
                    return reach
            return plan

        try:
            return await asyncio.to_thread(_plan)
        except JogError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.post("/api/jog/grip", response_model=None)
    async def jog_grip(req: JogGripRequest) -> dict[str, Any] | JSONResponse:
        from ..jog.session import JogError

        session = _jog_session()
        if session is None:
            return _jog_not_running()
        try:
            return session.set_grip(req.arm, req.opening)
        except JogError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.post("/api/jog/execute", response_model=None)
    async def jog_execute(req: JogExecuteRequest) -> dict[str, Any] | JSONResponse:
        from ..jog.session import JogError
        from .reach_link import start_reach

        session = _jog_session()
        if session is None:
            return _jog_not_running()
        try:
            started = start_reach(session, scene_hub, req.id)
            if started is not None:
                return started
            return session.execute(req.id)
        except JogError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.post("/api/jog/rest", response_model=None)
    async def jog_rest(
        req: JogRestRequest | None = None,
    ) -> dict[str, Any] | JSONResponse:
        from ..jog.session import JogError

        session = _jog_session()
        if session is None:
            return _jog_not_running()
        avoid = True if req is None else req.avoidScene

        def _rest() -> dict[str, Any]:
            # Open jaws round something the arm now covers back out of it first.
            scene = _scene_obstacles(avoid, under_arm=True)
            return session.go_to_rest(obstacles=scene)

        try:
            return await asyncio.to_thread(_rest)
        except JogError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.post("/api/jog/cancel", response_model=None)
    async def jog_cancel() -> dict[str, Any] | JSONResponse:
        session = _jog_session()
        if session is None:
            return _jog_not_running()
        return {"stopped": session.cancel()}

    @app.post("/api/jog/scan", response_model=None)
    async def jog_scan() -> dict[str, Any] | JSONResponse:
        """Move the wrist cameras to fill gaps in the scene (jog/scan.py).
        Its progress is ``scan`` in the jog state; Stop move ends it."""
        from ..jog.session import JogError
        from .scan_link import start_scan

        session = _jog_session()
        if session is None:
            return _jog_not_running()
        try:
            return await asyncio.to_thread(start_scan, session, scene_hub)
        except JogError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    # -- the robot agent (a chat that drives Teleop: almond_axol/agent) --------

    from ..agent.chat import PROVIDERS as agent_providers
    from ..agent.chat import AgentChat
    from ..agent.robot import RobotTools
    from ..agent.scripts import ScriptProblem, store_for
    from ..servo.runner import ServoRunner

    # Visual servoing for the agent: its tracker process (SAM 3) starts when
    # the chat opens or gets a message, never with Teleop.
    servo_runner = ServoRunner(scene_hub)
    agent_chat = AgentChat(
        RobotTools(
            _jog_session, scene_hub, has_lidar=lidar_configured, servo=servo_runner
        ),
        nav_request=lidar_hub.nav_request,
        nav_now=lidar_hub.nav_now,
        nav_pose=lidar_hub.nav_pose,
        map_snapshot=lidar_hub.map_snapshot,
        has_lidar=lidar_configured,
    )
    # What each saved conversation says it ran on (agent/transcript.py).
    agent_chat.transcript.about = lambda: {
        "version": updater.version,
        "commit": updater.commit,
        "robot_model": robot_model(),
    }

    # A note about a tool that failed holds only for the software it failed on.
    agent_chat.memory.version = lambda: (
        f"{updater.version} ({str(updater.commit or '?')[:8]})"
    )

    @app.get("/api/agent/status")
    async def agent_status() -> dict[str, Any]:
        status = agent_chat.status()
        status.pop("type", None)
        return status

    def _agent_provider_problem(provider: str | None) -> JSONResponse | None:
        if provider is None or provider in agent_providers:
            return None
        return JSONResponse({"error": f"unknown provider: {provider}"}, status_code=422)

    @app.put("/api/agent/key", response_model=None)
    async def agent_save_key(req: AgentKeyRequest) -> dict[str, Any] | JSONResponse:
        problem = _agent_provider_problem(req.provider)
        if problem is not None:
            return problem
        try:
            status = await asyncio.to_thread(agent_chat.take_key, req.key, req.provider)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except OSError as exc:
            return JSONResponse(
                {"error": f"The key couldn't be saved: {exc}"}, status_code=500
            )
        agent_chat.announce_key()
        return status

    @app.delete("/api/agent/key", response_model=None)
    async def agent_forget_key(
        provider: str | None = None,
    ) -> dict[str, Any] | JSONResponse:
        # ``provider``'s key, or the key of the provider that runs the
        # chosen model.
        problem = _agent_provider_problem(provider)
        if problem is not None:
            return problem
        status = await asyncio.to_thread(agent_chat.drop_key, provider)
        agent_chat.announce_key()
        return status

    @app.put("/api/agent/settings", response_model=None)
    async def agent_save_settings(
        req: AgentSettingsRequest,
    ) -> dict[str, Any] | JSONResponse:
        try:
            saved = await asyncio.to_thread(
                agent_chat.settings.save, req.model, req.effort
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except OSError as exc:
            return JSONResponse(
                {"error": f"The settings couldn't be saved: {exc}"}, status_code=500
            )
        agent_chat.announce_key()
        return saved

    # The agent's memory (agent/memory.py): the operator reads its notes and
    # skills, adds and deletes notes, and approves or deletes skills.

    def _agent_memory() -> dict[str, Any]:
        memory = agent_chat.memory
        return {
            "notes": memory.notes(),
            "skills": [s.to_dict() for s in memory.skills()],
            "scripts": [s.to_dict(code=False) for s in store_for(agent_chat).list()],
            "poses": [
                {
                    "name": name,
                    "saved": pose.get("saved"),
                    "author": pose.get("author") or "agent",
                }
                for name, pose in sorted(
                    memory.poses().items(), key=lambda item: item[0].lower()
                )
            ],
        }

    @app.get("/api/agent/memory")
    async def agent_memory() -> dict[str, Any]:
        return await asyncio.to_thread(_agent_memory)

    @app.put("/api/agent/notes", response_model=None)
    async def agent_add_note(req: AgentNoteRequest) -> dict[str, Any] | JSONResponse:
        from ..agent.memory import MemoryProblem

        try:
            return await asyncio.to_thread(
                agent_chat.memory.remember, req.topic, req.text, author="operator"
            )
        except MemoryProblem as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except OSError as exc:
            return JSONResponse(
                {"error": f"The note couldn't be saved: {exc}"}, status_code=500
            )

    @app.delete("/api/agent/notes/{note_id}", response_model=None)
    async def agent_delete_note(note_id: int) -> dict[str, Any] | JSONResponse:
        try:
            gone = await asyncio.to_thread(agent_chat.memory.forget, note_id)
        except OSError as exc:
            return JSONResponse(
                {"error": f"The note couldn't be deleted: {exc}"}, status_code=500
            )
        if not gone:
            return JSONResponse({"error": "That note is gone."}, status_code=404)
        return {"deleted": note_id}

    @app.post("/api/agent/skills/{name}/approve", response_model=None)
    async def agent_approve_skill(name: str) -> dict[str, Any] | JSONResponse:
        from ..agent.memory import MemoryProblem

        try:
            skill = await asyncio.to_thread(agent_chat.memory.approve_skill, name)
        except MemoryProblem as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except OSError as exc:
            return JSONResponse(
                {"error": f"The skill couldn't be approved: {exc}"}, status_code=500
            )
        return skill.to_dict()

    @app.delete("/api/agent/skills/{name}", response_model=None)
    async def agent_delete_skill(name: str) -> dict[str, Any] | JSONResponse:
        try:
            gone = await asyncio.to_thread(agent_chat.memory.delete_skill, name)
        except OSError as exc:
            return JSONResponse(
                {"error": f"The skill couldn't be deleted: {exc}"}, status_code=500
            )
        if not gone:
            return JSONResponse({"error": "That skill is gone."}, status_code=404)
        return {"deleted": name}

    # The agent's scripts (agent/scripts.py): the operator reads a script's
    # code, approves it, runs it or deletes it.

    @app.get("/api/agent/scripts")
    async def agent_scripts() -> dict[str, Any]:
        found = await asyncio.to_thread(store_for(agent_chat).list)
        return {"scripts": [s.to_dict(code=False) for s in found]}

    @app.get("/api/agent/scripts/{name}", response_model=None)
    async def agent_script(name: str) -> dict[str, Any] | JSONResponse:
        try:
            script = await asyncio.to_thread(store_for(agent_chat).get, name)
        except ScriptProblem as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        return script.to_dict()

    @app.post("/api/agent/scripts/{name}/approve", response_model=None)
    async def agent_approve_script(
        name: str, req: AgentScriptApproveRequest
    ) -> dict[str, Any] | JSONResponse:
        try:
            script = await asyncio.to_thread(
                store_for(agent_chat).approve, name, sha=req.sha
            )
        except ScriptProblem as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except OSError as exc:
            return JSONResponse(
                {"error": f"The script couldn't be approved: {exc}"}, status_code=500
            )
        return script.to_dict(code=False)

    @app.delete("/api/agent/scripts/{name}", response_model=None)
    async def agent_delete_script(name: str) -> dict[str, Any] | JSONResponse:
        try:
            gone = await asyncio.to_thread(store_for(agent_chat).delete, name)
        except ScriptProblem as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except OSError as exc:
            return JSONResponse(
                {"error": f"The script couldn't be deleted: {exc}"}, status_code=500
            )
        if not gone:
            return JSONResponse({"error": "That script is gone."}, status_code=404)
        return {"deleted": name}

    @app.post("/api/agent/scripts/{name}/run", response_model=None)
    async def agent_run_script(
        name: str, req: AgentScriptRunRequest | None = None
    ) -> dict[str, Any] | JSONResponse:
        inputs = req.inputs if req is not None else None
        start = getattr(agent_chat, "start_script", None)
        if start is None:
            return JSONResponse(
                {"error": "This version of Axol can't run scripts from the page."},
                status_code=501,
            )
        try:
            await start(name, inputs)
        except ScriptProblem as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return {"started": name}

    @app.post("/api/agent/scripts/stop")
    async def agent_stop_script() -> dict[str, Any]:
        await agent_chat.stop()
        return {"stopped": True}

    @app.delete("/api/agent/poses/{name}", response_model=None)
    async def agent_delete_pose(name: str) -> dict[str, Any] | JSONResponse:
        try:
            gone = await asyncio.to_thread(agent_chat.memory.delete_pose, name)
        except OSError as exc:
            return JSONResponse(
                {"error": f"The pose couldn't be deleted: {exc}"}, status_code=500
            )
        if not gone:
            return JSONResponse({"error": "That pose is gone."}, status_code=404)
        return {"deleted": name}

    # The saved conversations (agent/transcript.py): what the agent saw, said
    # and did, for an engineer who reviews a run.

    @app.get("/api/agent/transcripts")
    async def agent_transcripts() -> dict[str, Any]:
        """The saved conversations, newest first."""
        from ..agent.transcript import list_transcripts

        root = agent_chat.transcript.root
        return {"transcripts": await asyncio.to_thread(list_transcripts, root)}

    @app.get("/api/agent/transcripts/{transcript_id}", response_model=None)
    async def agent_transcript(transcript_id: str) -> dict[str, Any] | JSONResponse:
        """One conversation's events, oldest first."""
        from ..agent.transcript import conversation_folder, read_events

        folder = conversation_folder(agent_chat.transcript.root, transcript_id)
        if folder is None:
            return JSONResponse(
                {"error": "That conversation is gone."}, status_code=404
            )
        events = await asyncio.to_thread(read_events, folder)
        return {"id": folder.name, "events": events}

    @app.get(
        "/api/agent/transcripts/{transcript_id}/images/{name}", response_model=None
    )
    async def agent_transcript_image(
        transcript_id: str, name: str
    ) -> FileResponse | JSONResponse:
        """An image a tool showed the model in that conversation."""
        from ..agent.transcript import MEDIA_TYPES, image_path

        # Only a file inside that conversation's images folder is served.
        path = image_path(agent_chat.transcript.root, transcript_id, name)
        if path is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix))

    @app.websocket("/api/agent/ws")
    async def agent_ws(ws: WebSocket) -> None:
        """The agent's conversation out, the operator's messages in
        (``{"type": "send", "text"}``, ``"stop"``, ``"reset"``, and ``"open"``
        when the operator opens the chat window)."""
        await ws.accept()
        queue = agent_chat.subscribe()

        def on_text(text: str) -> None:
            try:
                message = json.loads(text)
            except ValueError:
                return
            if isinstance(message, dict):
                asyncio.get_running_loop().create_task(agent_chat.handle(message))

        try:
            async with contextlib.aclosing(
                _stream_until_disconnect(ws, queue, on_text)
            ) as stream:
                async for message in stream:
                    await ws.send_json(message)
        except WebSocketDisconnect:
            pass
        finally:
            agent_chat.unsubscribe(queue)

    @app.post("/api/jog/head/center", response_model=None)
    async def jog_head_center() -> dict[str, Any] | JSONResponse:
        """Turn the head back to straight ahead."""
        from ..jog.session import JogError

        session = _jog_session()
        if session is None:
            return _jog_not_running()
        try:
            session.center_head()
        except JogError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return {"ok": True}

    @app.websocket("/api/jog/ws")
    async def jog_ws(ws: WebSocket) -> None:
        """Hold commands and previews in, jog state out.

        The page sends ``{"type": "hold", "drive": [vx, vy, wz], "lift": d,
        "arms": {"left": [x, y, z, roll, pitch, yaw]}, "armFrame": "torso",
        "armSpeed": s}`` every 50 ms while it is connected, zeros included
        (``arms``, ``armFrame``, ``armSpeed`` and ``head``, the head's
        ``[pan, tilt]`` turn, are optional). Silence for longer than the
        session's hold timeout stops the base, lift, arms and head, as does
        closing the socket. State goes out at 20 Hz.

        ``{"type": "preview", "seq": n, "arm": a, "position": p,
        "quaternion": q}`` asks for the IK preview of a target; the answer
        comes back as ``{"type": "preview", "seq": n, ...}``. The latest
        request wins: one still waiting when a newer one arrives is dropped,
        and a ``seq`` no newer than the last is ignored. Like a plan, a
        preview keeps the arm clear of the 3D scene unless the request says
        ``"avoidScene": false``.
        """
        from ..jog.session import JogError

        await ws.accept()
        last_session: Any = None
        source = f"ws-{id(ws):x}"
        preview_wanted = asyncio.Event()
        preview_request: dict[str, Any] | None = None
        preview_seq = -math.inf

        async def receive() -> None:
            nonlocal last_session, preview_request, preview_seq
            while True:
                message = await ws.receive_json()
                session = _jog_session()
                if session is None or not isinstance(message, dict):
                    continue
                last_session = session
                if message.get("type") == "hold":
                    drive = message.get("drive") or [0.0, 0.0, 0.0]
                    try:
                        if not isinstance(drive, list) or len(drive) != 3:
                            raise JogError("drive must be [vx, vy, wz]")
                        session.hold(
                            *drive,
                            message.get("lift", 0),
                            source=source,
                            arms=message.get("arms"),
                            frame=message.get("armFrame", "torso"),
                            speed=message.get("armSpeed", 1.0),
                            head=message.get("head"),
                        )
                    except (JogError, TypeError) as exc:
                        await ws.send_json({"type": "error", "error": str(exc)})
                elif message.get("type") == "release":
                    session.release(source)
                elif message.get("type") == "preview":
                    seq = message.get("seq")
                    if (
                        not isinstance(seq, (int, float))
                        or isinstance(seq, bool)
                        or not math.isfinite(seq)
                        or seq <= preview_seq
                    ):
                        continue
                    preview_seq = seq
                    preview_request = message
                    preview_wanted.set()

        async def preview() -> None:
            nonlocal preview_request
            while True:
                await preview_wanted.wait()
                preview_wanted.clear()
                request, preview_request = preview_request, None
                session = _jog_session()
                if request is None or session is None:
                    continue
                reply: dict[str, Any] = {"type": "preview", "seq": request["seq"]}

                def _preview(session: Any, request: dict[str, Any]) -> dict[str, Any]:
                    obstacles = _scene_obstacles(request.get("avoidScene") is not False)
                    return session.preview(
                        request.get("arm"),
                        request.get("position") or [],
                        request.get("quaternion") or [],
                        obstacles=obstacles,
                    )

                try:
                    reply.update(await asyncio.to_thread(_preview, session, request))
                except (JogError, TypeError) as exc:
                    reply["error"] = str(exc)
                except Exception:  # noqa: BLE001 - keep the socket's holds alive
                    _logger.exception("jog: preview failed")
                    reply["error"] = "The preview failed. Try moving the target again."
                await ws.send_json(reply)

        async def send() -> None:
            while True:
                session = _jog_session()
                state = session.state() if session else {}
                await ws.send_json(
                    {"type": "state", "running": session is not None, **state}
                )
                await asyncio.sleep(0.05)

        tasks = [
            asyncio.create_task(receive()),
            asyncio.create_task(send()),
            asyncio.create_task(preview()),
        ]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(BaseException):
                    await task
            # The page is gone: if it was driving, the base and lift stop now.
            session = _jog_session()
            for candidate in {id(s): s for s in (session, last_session) if s}.values():
                candidate.disconnect(source)

    # -- robot model (URDF + meshes for the pose editor) ---------------------

    @app.get("/api/urdf/{asset_path:path}", response_model=None)
    async def urdf_asset(asset_path: str) -> FileResponse | JSONResponse:
        """Serve the robot URDF and its STL meshes to the web pose editor."""
        base = URDF_PATH.parent.resolve()
        target = (base / asset_path).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            return JSONResponse({"error": "not found"}, status_code=404)
        media = "model/stl" if target.suffix == ".stl" else "application/xml"
        if target.suffix == ".urdf":
            # The robot as Teleop models it: with its camera calibration, and
            # with the motorized head when this robot has one (the page asks
            # by the robot's settings, which don't say).
            from ..constants import with_head
            from ..kinematics.calibrated import live_urdf
            from ..robot.head_presence import attached

            def as_modeled(path: Path) -> Path:
                return live_urdf(with_head(path) if attached() else path)

            target = await asyncio.to_thread(as_modeled, target)
            return FileResponse(
                target, media_type=media, headers={"Cache-Control": "no-cache"}
            )
        return FileResponse(target, media_type=media)

    # -- Quest-over-USB (adb reverse pose tunnel) ---------------------------

    @app.get("/api/usb/status", response_model=None)
    async def usb_status() -> dict[str, Any] | JSONResponse:
        """adb device + reverse-tunnel status for the Quest-over-USB pose link."""
        async with session_launch_reservation:
            return _usb_status_dict(await asyncio.to_thread(adb.status))

    @app.post("/api/usb/connect", response_model=None)
    async def usb_connect() -> dict[str, Any] | JSONResponse:
        """Forward the headset's localhost:VR_PORT to this host via `adb reverse`.

        The first adb command against a freshly plugged-in headset also triggers
        the USB-debugging authorization popup on the device.
        """
        async with session_launch_reservation:
            return _usb_status_dict(await asyncio.to_thread(adb.connect))

    @app.post("/api/usb/proximity")
    async def usb_proximity(req: ProximityRequest) -> JSONResponse:
        """Disable/restore the headset's proximity sensor (`adb shell am broadcast`).

        Disabled, the headset stays awake with nobody wearing it — headless
        sessions driven from the panel keep their pose stream and camera relay.
        The override holds until restored or the headset reboots. Needs an
        attached, authorized headset (same requirement as the pose tunnel).
        """
        async with session_launch_reservation:
            ok, error = await asyncio.to_thread(
                adb.set_proximity_disabled, req.disabled
            )
        if not ok:
            return JSONResponse(
                {"error": error or "adb broadcast failed"}, status_code=502
            )
        return JSONResponse({"ok": True})

    # -- in-process operations (teleop / gravity / collect / policy) --------

    # The hardware-cleanup lockout clears itself once the motors can be
    # proven torque-free (the same probe as Re-check motors), checked at most
    # every _LOCKOUT_RECHECK_S while the control panel polls the status: the
    # operator only has to restore power after the E-Stop.
    lockout_recheck = {"t": 0.0, "task": None}

    async def _clear_lockout() -> str | None:
        """Lift the lockout if the motors read torque-free: the refusal, else None.

        The caller holds ``session_launch_reservation``.
        """
        if not runner.hardware_cleanup_lockout():
            return "no hardware cleanup lockout is active"
        if runner.is_running(ignore_cleanup_lockout=True):
            return "An operation is still running. Stop it first."
        refusal = await asyncio.to_thread(
            prove_motors_torque_free, robot, runner.lockout_power_lost()
        )
        if refusal is not None:
            return f"{refusal}; the lockout stands"
        runner.clear_hardware_cleanup_lockout()
        # The failed run borrowed the Jelly buses too and the lockout kept
        # them ``busy``; with it lifted, hand them back to the idle links.
        # A device that fails to reopen shows as ``error`` on its tile,
        # where Connect can retry — the lockout itself is already proven.
        try:
            await asyncio.to_thread(jelly.reacquire)
        except Exception as exc:  # noqa: BLE001 - devices left in error state
            _logger.warning("Jelly reacquire after lockout clear failed: %s", exc)
        return None

    async def _auto_recheck_lockout() -> None:
        if session_launch_reservation.locked():
            return
        async with session_launch_reservation:
            if runner.hardware_cleanup_lockout() and await _clear_lockout() is None:
                _logger.info("Motors read torque-free; the safety lockout is lifted")

    @app.get("/api/op/status")
    async def op_status() -> dict[str, Any]:
        task = lockout_recheck["task"]
        if (
            runner.hardware_cleanup_lockout()
            and (task is None or task.done())
            and time.monotonic() - lockout_recheck["t"] >= _LOCKOUT_RECHECK_S
        ):
            lockout_recheck["t"] = time.monotonic()
            lockout_recheck["task"] = asyncio.create_task(
                _auto_recheck_lockout(), name="lockout-recheck"
            )
        session = runner.current()
        return {
            "running": runner.is_running(),
            "session": session.to_dict() if session else None,
            "policy": runner.policy_state(),
            "lockout": runner.hardware_cleanup_lockout(),
            "keepReady": keeper.status(),
            "motors": _teleop_motors(),
        }

    def _teleop_motors() -> dict[str, Any] | None:
        """The running Teleop's arm motors, or None when no Teleop runs."""
        session = _jog_session()
        state = getattr(session, "motors_state", None)
        if state is None:
            return None
        try:
            return dict(state())
        except Exception:  # noqa: BLE001 - a status read never fails
            return None

    def _activity() -> Activity:
        """What the lights show. Read from the brain link's thread."""
        session = runner.current()
        failed = session is not None and session.status == "error"
        return Activity(
            running=runner.is_running(),
            holding_still=_idle_teleop(),
            helper_running=_diagnostic_session_active(),
            locked_out=runner.hardware_cleanup_lockout(),
            motor_fault=bool(robot.motor_faults()),
            command=session.command_id if session is not None else None,
            failed_id=session.id if session is not None and failed else None,
            episode=runner.policy_state(),
        )

    def _idle_teleop() -> bool:
        """The running operation is Teleop with its arm motors off: nothing
        moves, so anything else that needs the robot may stop it."""
        if _keep_ready_teleop_phase() is None:
            return False
        motors = _teleop_motors()
        if motors is None:
            # Still starting: idle only when it starts with the motors off.
            session = runner.current()
            return session is not None and not flag_value(
                session.args.get("teleop.start_motors"), True
            )
        return not motors.get("on", True)

    async def _free_robot() -> None:
        """Stop the idle Teleop (motors off) so something else gets the robot.

        Holds the keeper off while it stops, and waits up to 30 s for it to
        end. Nothing happens while another operation runs, or while a command
        beside Teleop uses it: an operator may be driving Jelly for it.
        """
        if not runner.is_running() or not _idle_teleop() or _listener_active():
            return
        keeper.hold_off(_FREE_ROBOT_HOLD_S)
        _logger.info("Stopping the idle Teleop for another task.")
        await asyncio.to_thread(runner.stop, None)
        deadline = time.monotonic() + 30.0
        while runner.is_running() and time.monotonic() < deadline:
            await asyncio.sleep(0.2)

    @app.post("/api/teleop/motors")
    async def teleop_motors(req: MotorsRequest) -> JSONResponse:
        """Turn the arm motors on (then move the arms to rest) or off (after
        moving them to rest). Teleop, the cameras and the scene keep running."""
        session = _jog_session()
        if session is None or not hasattr(session, "set_motors"):
            return JSONResponse(
                {"error": "Teleop is starting. Try again in a moment."},
                status_code=409,
            )
        try:
            state = await asyncio.to_thread(session.set_motors, req.on)
        except Exception as exc:  # noqa: BLE001 - reported on the switch
            return JSONResponse({"error": str(exc)}, status_code=409)
        if state.get("error"):
            return JSONResponse(
                {"error": state["error"], "motors": state}, status_code=409
            )
        return JSONResponse({"motors": state})

    @app.post("/api/op/clear-lockout")
    async def op_clear_lockout() -> JSONResponse:
        """Lift the hardware-cleanup lockout once the motors read torque-free.

        The lockout exists because an operation could not confirm it disabled
        the motors and the probe the runner ran right afterwards could not
        prove them torque-free either, so nothing may reopen the CAN buses
        behind it. Cutting motor power is exactly that case with the torque
        already gone, so this re-runs the same probe
        (:func:`prove_motors_torque_free`) rather than assuming: reacquire the
        idle link, ping every motor, and only release the reservation when
        each one reads disabled or does not answer at all. A motor that answers
        and is not disabled is still holding torque nobody supervises, and
        keeps the lockout; on refusal a link this call reconnected is handed
        back (``busy``) exactly as it was before the probe.
        """
        async with session_launch_reservation:
            refusal = await _clear_lockout()
            if refusal is not None:
                return JSONResponse({"error": refusal}, status_code=409)
            return JSONResponse({"cleared": True})

    # What the running Teleop was started with (_start_operation): its
    # session id, the request it answers (_teleop_start_key), whether the
    # keeper started it, and the start-only settings it read
    # (_teleop_start_settings).
    teleop_start: dict[str, Any] = {
        "id": None,
        "key": None,
        "keeper": False,
        "settings": None,
    }

    def _teleop_cameras(req: OpStartRequest) -> dict[str, Any] | None:
        """The camera spec a Teleop start runs with."""
        if req.cameras is not None:
            return req.cameras
        return streaming_camera_spec(settings.cameras())

    def _canonical_arg(value: Any) -> Any:
        """One launch value as a start compares it (true / "true", 3 / "3")."""
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, dict):
            return {
                str(k): _canonical_arg(v) for k, v in value.items() if v is not None
            }
        if isinstance(value, (list, tuple)):
            return [_canonical_arg(v) for v in value]
        return str(value).strip()

    def _teleop_start_key(
        args: dict[str, Any], cameras: dict[str, Any] | None
    ) -> str | None:
        """What one Teleop start asks for, motors aside: its normalized,
        settings-merged args and its camera spec. None for a bad value."""
        cmd = COMMANDS["teleop"]
        try:
            flags = {
                flag: flag_value(args.get(flag), flag_default(cmd, flag))
                for flag in safety_flags(cmd)
            }
        except ValueError:
            return None
        kept = {
            key: value
            for key, value in args.items()
            if key != "teleop.start_motors"
            and value is not None
            and not (isinstance(value, str) and not value.strip())
        }
        kept.update(flags)
        return json.dumps(
            {"args": _canonical_arg(kept), "cameras": _canonical_arg(cameras or {})},
            sort_keys=True,
        )

    # The settings Teleop reads only when it starts. A change restarts the
    # keeper's idle Teleop (ReadyHooks.teleop_stale).
    _TELEOP_START_SETTINGS = (
        "axol.gripper",
        "axol.has_gripper",
        "axol.wrist_camera",
        "kinematics.backend",
        "kinematics.mount",
        "kinematics.use_calibration",
        "jelly.design",
        "jelly.lift",
        "jelly.wheels",
        "robot.arms",
        "robot.left_channel",
        "robot.right_channel",
    )

    def _teleop_start_settings() -> str:
        values = settings.snapshot()["values"]
        cameras = settings.cameras() or {}
        return json.dumps(
            {
                "values": {key: values.get(key) for key in _TELEOP_START_SETTINGS},
                "serials": cameras.get("serials"),
                "mantis_serials": cameras.get("mantis_serials"),
            },
            sort_keys=True,
            default=str,
        )

    async def _answer_with_running_teleop(req: OpStartRequest) -> JSONResponse | None:
        """A Teleop Start that the running Teleop on Axol already answers.

        Only a Start that asks for the same run (args, settings, cameras) is
        answered with it. One that differs only in asking for the motors on
        turns them on in it, as the Motors switch does. None: it differs (or
        nothing runs), and the caller stops the idle Teleop or refuses.
        """
        if req.op != "teleop" or _keep_ready_teleop_phase() not in (
            "starting",
            "ready",
        ):
            return None
        session = runner.current()
        if session is None or session.id != teleop_start["id"]:
            return None
        try:
            args = normalize_boolean_args(
                "teleop", settings.merged_args("teleop", req.args)
            )
            wants_motors = flag_value(args.get("teleop.start_motors"), True)
        except ValueError:
            return None
        key = _teleop_start_key(args, _teleop_cameras(req))
        if key is None or key != teleop_start["key"]:
            return None
        if wants_motors and not flag_value(
            session.args.get("teleop.start_motors"), True
        ):
            # The same Teleop, asked for with the motors on.
            response = await teleop_motors(MotorsRequest(on=True))
            if response.status_code != 200:
                return response
        return JSONResponse(session.to_dict())

    @app.post("/api/op/start")
    async def op_start(req: OpStartRequest) -> JSONResponse:
        # An operator's Start ends the pause their Stop began (see .ready).
        keeper.resume()
        answer = await _answer_with_running_teleop(req)
        if answer is not None:
            return answer
        # A Teleop that differs from this Start (or anything else) stops only
        # while its motors are off. One with them on gets the usual refusal.
        await _free_robot()
        if not _start_wants_prepare(req):
            return await _start_operation(req)
        # One bring-up at a time: a Start pressed while the keep-ready
        # supervisor is mid-attempt waits for it instead of connecting the
        # hardware a second time or losing the race to start.
        async with keeper.lock:
            if runner.is_running():
                # The keeper may have started Teleop while this Start waited.
                answer = await _answer_with_running_teleop(req)
                if answer is not None:
                    return answer
                await _free_robot()
            running = runner.is_running()
            # With something else holding the hardware the start below gives
            # its usual refusal; there is nothing to connect behind it.
            if not running and not _diagnostic_session_active():
                reason = await keeper.prepare()
                if reason is not None:
                    return JSONResponse({"error": reason}, status_code=409)
            return await _start_operation(req)

    def _start_wants_prepare(req: OpStartRequest) -> bool:
        """Whether a Start asked for a bring-up that applies to its run.

        The bring-up connects Axol, so it is for a run on Axol's hardware: not
        a sim run, and not one on the Mantis rigs.
        """
        cmd = COMMANDS.get(req.op)
        if not req.prepare or cmd is None or req.op not in operation_ids():
            return False
        try:
            args = normalize_boolean_args(
                req.op, settings.merged_args(req.op, req.args)
            )
            sim = cmd.sim_flag is not None and flag_enabled(args.get(cmd.sim_flag))
            mantis = cmd.supports_mantis and flag_enabled(args.get("mantis"))
        except ValueError:
            # A bad value: the start itself reports it.
            return False
        return cmd.uses_can_bus and not sim and not mantis

    async def _start_operation(
        req: OpStartRequest, *, by_keeper: bool = False
    ) -> JSONResponse:
        """Start an in-process operation behind every launch gate.

        Every reservation, link survey and motor-fault check a launch passes
        is here. ``by_keeper``: the keep-ready supervisor's own start.
        """
        if req.op not in operation_ids():
            return JSONResponse(
                {"error": f"unknown operation: {req.op}"}, status_code=400
            )
        async with camera_reservation, session_launch_reservation:
            if _diagnostic_session_active():
                return JSONResponse(
                    {
                        "error": "A setup or diagnostics session is running. "
                        "Stop it first."
                    },
                    status_code=409,
                )
            # A faulted motor (over-temp, stall, encoder error, unreachable, …)
            # must block every hardware operation — driving through a fault risks
            # the arm. A sim run never touches the motors, and a robot-free run
            # (teleop with the arms switched off) never touches the *arms*, so
            # both stay allowed.
            cmd = COMMANDS[req.op]
            try:
                launch_args = normalize_boolean_args(
                    req.op, settings.merged_args(req.op, req.args)
                )
                requested_mantis = flag_enabled(launch_args.get("mantis"))
                # A strict per-run field (a task catalog, say) takes only a
                # value from its pick list; the provider may do I/O, so it
                # runs off the loop. Refused here, before any hardware
                # survey, as a plain form error.
                await asyncio.to_thread(check_strict_fields, req.op, launch_args)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            # As asked, before the link survey binds the channels.
            requested_args = dict(launch_args)

            sim_run = cmd.sim_flag is not None and flag_enabled(
                launch_args.get(cmd.sim_flag)
            )
            if not sim_run and await asyncio.to_thread(_zed_sdk_installing):
                return JSONResponse(
                    {
                        "error": "The robot is installing the ZED camera "
                        "software. Wait a few minutes, then try again."
                    },
                    status_code=409,
                )

            if requested_mantis and not cmd.supports_mantis:
                return JSONResponse(
                    {
                        "error": f"{req.op} does not support Mantis; "
                        "use teleop or collect-data"
                    },
                    status_code=400,
                )
            mantis_mode = cmd.supports_mantis and requested_mantis
            launch_flags = {
                flag: flag_value(launch_args.get(flag), flag_default(cmd, flag))
                for flag in safety_flags(cmd)
            }
            robot_free = is_robot_free(cmd, launch_flags)
            hardware_profile = "mantis" if mantis_mode else "axol"
            needs_motor_survey = cmd.uses_can_bus and (
                not robot_free or hardware_profile == "mantis"
            )
            if needs_motor_survey:
                try:
                    if mantis_mode:
                        expected_channels = require_mantis_channels(
                            settings.effective_mantis_can_channels(req.op, launch_args)
                        )
                    else:
                        expected_channels = settings.effective_axol_can_channels(
                            req.op, launch_args
                        )
                except (KeyError, ValueError) as exc:
                    return JSONResponse({"error": str(exc)}, status_code=400)

                launch_args, link_error = _prepare_operation_launch_args(
                    req.op,
                    robot.status(),
                    launch_args,
                    expected_channels,
                    expected_profile=hardware_profile,
                )
                if link_error is not None:
                    return JSONResponse({"error": link_error}, status_code=409)

            if mantis_mode and needs_motor_survey:
                try:
                    expected_channels = require_mantis_channels(expected_channels)
                except ValueError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=400)
                interfaces = {
                    item["name"]: bool(item["up"]) for item in _list_can_interfaces()
                }
                missing_interfaces = [
                    channel
                    for channel in expected_channels
                    if channel not in interfaces
                ]
                if missing_interfaces:
                    return JSONResponse(
                        {
                            "error": "Configured Mantis CAN interface not present: "
                            + ", ".join(missing_interfaces)
                            + ". Plug in the hub (or run `axol can.setup`), then "
                            "reconnect Mantis before starting."
                        },
                        status_code=409,
                    )
                down_interfaces = [
                    channel for channel in expected_channels if not interfaces[channel]
                ]
                if down_interfaces:
                    return JSONResponse(
                        {
                            "error": "Configured Mantis CAN interface is down: "
                            + ", ".join(down_interfaces)
                            + ". Reconnect Mantis to bring both channels up before "
                            "starting."
                        },
                        status_code=409,
                    )
            if needs_motor_survey:
                fault_response = await _motor_fault_response()
                if fault_response is not None:
                    return fault_response
            cameras = req.cameras
            start_settings: str | None = None
            if req.op == "teleop":
                # Teleop always shows the cameras: where the saved spec has
                # streaming switched off it streams at the default resolution.
                # A camera opted out of streaming stays out.
                cameras = _teleop_cameras(req)
                start_settings = _teleop_start_settings()
            try:
                session = runner.start(
                    req.op,
                    launch_args,
                    cameras=cameras,
                    loop=asyncio.get_running_loop(),
                )
            except RuntimeError as exc:
                return JSONResponse({"error": str(exc)}, status_code=409)
            if session.status == "error":
                from ..cli.can.wiring import CABLES_MOVED

                if session.error == CABLES_MOVED:
                    return _refuse_moved_cables()
            if req.op == "teleop":
                teleop_start.update(
                    id=session.id,
                    key=_teleop_start_key(requested_args, cameras),
                    keeper=by_keeper,
                    settings=start_settings,
                )
            # OperationRunner records synchronous config failures in the
            # session, but a RobotLink release failure is also a bus-ownership
            # lockout. Surface that one as an actionable HTTP failure while
            # retaining the terminal session for status/log inspection.
            if (
                session.status == "error"
                and needs_motor_survey
                and robot.status().get("state") == STATE_ERROR
            ):
                return JSONResponse(
                    {
                        "error": "Could not release the robot CAN link; the "
                        "operation was not started and hardware remains locked. "
                        "Reconnect the robot link before retrying: "
                        f"{session.error or 'unknown release failure'}",
                        "session": session.to_dict(),
                    },
                    status_code=409,
                )
            return JSONResponse(session.to_dict())

    def _note_operator_stop() -> None:
        """Tell the keeper an operator is stopping the running operation."""
        if _keep_ready_teleop_phase() is not None:
            # Stopping Teleop frees the robot (for a terminal command, say):
            # it stays stopped until the next Start.
            keeper.pause()
        elif runner.is_running():
            # Teleop comes back once the other operation ends.
            keeper.note_stop()

    @app.post("/api/op/stop")
    async def op_stop(req: OpStopRequest | None = None) -> JSONResponse:
        arms = req.arms if req is not None else None
        if arms == "ask":
            if runner.arms_need_stop_choice():
                return JSONResponse({"needsChoice": True})
            arms = None
        _note_operator_stop()
        session = await asyncio.to_thread(runner.stop, arms)
        if session is None:
            return JSONResponse({"error": "no operation running"}, status_code=404)
        return JSONResponse(session.to_dict())

    @app.post("/api/op/episode")
    async def op_episode(req: EpisodeRequest) -> JSONResponse:
        ok = runner.episode_command(req.command)
        if not ok:
            return JSONResponse({"error": "no episode control active"}, status_code=409)
        return JSONResponse({"ok": True})

    # -- keep ready (serve/ready.py) ----------------------------------------
    #
    # The supervisor that keeps Teleop running with no page open: it connects
    # Axol and Jelly, then starts Teleop with the arm motors off (cameras,
    # scene and IK running). It never enables an arm motor; the page's Motors
    # switch does (/api/teleop/motors). Its steps call the endpoint coroutines
    # above, the ones a page's own requests run, so every reservation,
    # discovery rule and manual-disconnect pause they hold applies to it
    # unchanged. A Start with ``prepare`` runs the same connect steps, and
    # anything else that needs the robot stops the idle Teleop (_free_robot).

    def _response_body(response: JSONResponse) -> dict[str, Any]:
        """The JSON object one of this app's own responses carries."""
        try:
            body = json.loads(bytes(response.body))
        except ValueError:
            return {}
        return body if isinstance(body, dict) else {}

    def _keep_ready_teleop_phase() -> TeleopPhase | None:
        session = runner.current()
        if session is None or session.command_id != "teleop":
            return None
        # A sim run or the Mantis rigs are not Axol standing ready.
        if flag_enabled(session.args.get("sim")) or flag_enabled(
            session.args.get("mantis")
        ):
            return None
        if session.status == "starting":
            return "starting"
        if session.status == "running":
            progress = session.progress
            return "ready" if progress is None or progress.is_ready else "starting"
        return "stopping"

    def _keep_ready_profile() -> str:
        value = settings.snapshot()["values"].get("system.hardware_profile")
        return "mantis" if str(value or "").strip().lower() == "mantis" else "axol"

    def _keep_ready_uses_arms() -> bool:
        """Whether Teleop on this robot drives Axol's arms.

        Classified with the helpers the start gate uses. Teleop with the arms
        switched off drives Jelly alone and needs no Axol link.
        """
        cmd = COMMANDS["teleop"]
        try:
            args = normalize_boolean_args(
                # ``sim`` is a per-run field, so it is named here rather than
                # left to a saved value.
                "teleop",
                settings.merged_args("teleop", dict(TELEOP_ARGS)),
            )
            flags = {
                flag: flag_value(args.get(flag), flag_default(cmd, flag))
                for flag in safety_flags(cmd)
            }
        except ValueError:
            # A bad saved value: the start itself reports it.
            return True
        return not is_robot_free(cmd, flags)

    async def _keep_ready_discover() -> str | None:
        """Identify the attached CAN hardware, as an open page's check does."""
        inventory = await can_interfaces()
        assert isinstance(inventory, dict)
        link = robot.status()
        # A pass takes the idle link down, so it only runs while the link is
        # closed, failed, or open on hardware that is no longer there. A link
        # that is up on present hardware has nothing left to identify.
        link_free = link["state"] in (STATE_DISCONNECTED, STATE_ERROR) or (
            link["state"] == STATE_CONNECTED
            and not inventory["profiles"][link.get("profile") or "axol"]["present"]
        )
        if not link_free:
            return None
        status = inventory["discovery"]["status"]
        root = os.geteuid() == 0
        if root:
            result: dict[str, Any] | JSONResponse | None = None
            if status in {"needed", "running"}:
                result = await can_discover()
            elif status in {"unidentified", "partial", "error"}:
                # Switching hardware on changes nothing the host can see, so
                # a pass that found it silent is repeated.
                result = await can_discover(force=True)
            if result is not None:
                status = can_discovery.status
        if status not in _CAN_DISCOVERY_BLOCKING:
            return None
        if status == "unidentified":
            return "Hardware is plugged in but not answering. Turn on its power."
        if status == "error":
            return (
                "The Host Computer could not check its hardware. "
                "If this keeps happening, restart it."
            )
        if status == "needed" and not root:
            return "New CAN hardware needs setup. Run `axol can.setup`."
        return "The Host Computer is checking its hardware."

    async def _keep_ready_link_axol() -> str | None:
        link = robot.status()
        channels = link.get("channels") or {}
        on_target = (
            link["state"] == STATE_CONNECTED
            and link.get("profile") == "axol"
            and (channels.get("left"), channels.get("right")) == settings.can_channels()
        )
        if not on_target:
            inventory = await can_interfaces()
            assert isinstance(inventory, dict)
            if not inventory["profiles"]["axol"]["present"]:
                return "Axol isn't plugged in. Check its USB cable."
            result = await robot_connect(RobotConnectRequest(automatic=True))
            if isinstance(result, JSONResponse):
                body = _response_body(result)
                if body.get("automaticConnectSuppressed"):
                    return "Axol was disconnected by hand. Connect it again."
                _logger.info("keep-ready: Axol connect refused: %s", body.get("error"))
                return _KEEP_READY_NO_LINK
            if result.get("state") != STATE_CONNECTED:
                _logger.info("keep-ready: Axol connect failed: %s", result.get("error"))
                return _KEEP_READY_NO_LINK
        # A link that just opened has no motor survey yet, and the start gate
        # refuses to judge the motors on anything older.
        deadline = time.monotonic() + _KEEP_READY_SURVEY_WAIT_S
        while not _survey_timestamp_is_fresh(robot.status().get("lastPing")):
            if time.monotonic() >= deadline:
                return _KEEP_READY_SILENT
            await asyncio.sleep(0.2)
        # Motors that do not answer are nearly always switched off. Say that
        # rather than leave the operator to find it in the motor list. Any
        # other fault is the start gate's to report.
        link = robot.status()
        faults = link.get("faults") or []
        if faults and all(fault.get("problem") == "unreachable" for fault in faults):
            if not link.get("reachableCount"):
                return _KEEP_READY_SILENT
            return _KEEP_READY_SOME_SILENT
        return None

    async def _keep_ready_connect_robot() -> str | None:
        """Connect the idle Axol link and wait for its first motor survey."""
        reason = await _keep_ready_link_axol()
        if reason is not None and not _keep_ready_uses_arms():
            return None
        return reason

    async def _keep_ready_connect_jelly() -> None:
        """Connect Jelly's wheels and lift where they are present and idle."""
        inventory = await can_interfaces()
        assert isinstance(inventory, dict)
        states = jelly.status()
        for device in JELLY_DEVICES:
            presence = inventory["devices"][device]
            if (
                not presence["present"]
                or presence["automaticConnectSuppressed"]
                or presence["discoveryBlocked"]
            ):
                continue
            if states[device]["state"] not in (STATE_DISCONNECTED, STATE_ERROR):
                continue
            result = await jelly_connect(device, JellyConnectRequest(automatic=True))
            if isinstance(result, JSONResponse):
                _logger.info(
                    "keep-ready: Jelly %s connect refused: %s",
                    device,
                    _response_body(result).get("error"),
                )

    async def _keep_ready_start_teleop() -> str | None:
        # No camera spec of its own: the start streams the saved cameras.
        response = await _start_operation(
            OpStartRequest(op="teleop", args=dict(TELEOP_ARGS)), by_keeper=True
        )
        body = _response_body(response)
        if response.status_code == 200 and body.get("status") != "error":
            return None
        _logger.info("keep-ready: Teleop did not start: %s", body.get("error"))
        if response.status_code == 200:
            # The run failed while it was set up. Its session keeps the detail.
            return MSG_UNEXPECTED
        # Motors that do not answer are nearly always switched off. Say that
        # rather than list them; any other refusal is passed on as it is.
        link = robot.status()
        faults = link.get("faults") or []
        if link.get("connected") and faults:
            if not link.get("reachableCount"):
                return _KEEP_READY_SILENT
            if all(fault.get("problem") == "unreachable" for fault in faults):
                return _KEEP_READY_SOME_SILENT
        return str(body.get("error") or MSG_UNEXPECTED)

    def _keep_ready_teleop_stale() -> bool:
        """The keeper's Teleop runs with its motors off, and a setting it
        reads only at start changed since it started."""
        session = runner.current()
        if (
            session is None
            or not teleop_start["keeper"]
            or session.id != teleop_start["id"]
            or _keep_ready_teleop_phase() != "ready"
        ):
            return False
        # Only motors that read off: never a Teleop whose motors are on.
        motors = _teleop_motors()
        if motors is None or motors.get("on", True) or motors.get("changing"):
            return False
        return _teleop_start_settings() != teleop_start["settings"]

    async def _keep_ready_stop_stale_teleop() -> None:
        if not _keep_ready_teleop_stale():
            return
        _logger.info("A setting Teleop reads at start changed. Restarting Teleop.")
        await asyncio.to_thread(runner.stop, None)
        deadline = time.monotonic() + 30.0
        while runner.is_running() and time.monotonic() < deadline:
            await asyncio.sleep(0.2)

    keeper = ReadyKeeper(
        ReadyHooks(
            operation_running=lambda: runner.is_running(),
            teleop_phase=_keep_ready_teleop_phase,
            session_active=_diagnostic_session_active,
            # A provision rewrites the host as an update does.
            updating=lambda: bool(updater.updating or updater.installing),
            lockout=lambda: runner.hardware_cleanup_lockout(),
            hardware_profile=_keep_ready_profile,
            discover=_keep_ready_discover,
            connect_robot=_keep_ready_connect_robot,
            connect_jelly=_keep_ready_connect_jelly,
            start_teleop=_keep_ready_start_teleop,
            teleop_stale=_keep_ready_teleop_stale,
            stop_stale_teleop=_keep_ready_stop_stale_teleop,
        ),
        enabled=keep_ready,
    )
    # For a process that embeds the app (and the tests) to reach.
    app.state.keep_ready = keeper

    @app.get("/api/commands")
    async def get_commands() -> list[dict[str, Any]]:
        return command_specs()

    @app.get("/api/commands/{command_id}/suggestions/{field}")
    async def get_field_suggestions(command_id: str, field: str) -> JSONResponse:
        """The pick list a command declares for one of its per-run fields.

        Runs the ``CommandDef.field_suggestions`` provider on a worker thread
        (it may list a remote registry). A provider failure is a 200 with an
        empty list and the error text, so the panel keeps its plain input and
        can say why the list is missing; only an undeclared field is a 404.
        """
        try:
            rows = await asyncio.to_thread(field_suggestions, command_id, field)
        except NoSuggestionProvider:
            return JSONResponse(
                {"error": f"no suggestions declared for {command_id}.{field}"},
                status_code=404,
            )
        except Exception as exc:  # noqa: BLE001 - a provider must not break the form
            _logger.warning(
                "suggestions for %s.%s failed: %s: %s",
                command_id,
                field,
                type(exc).__name__,
                exc,
            )
            return JSONResponse(
                {"suggestions": [], "error": f"{type(exc).__name__}: {exc}"}
            )
        return JSONResponse({"suggestions": rows, "error": None})

    @app.get("/api/sessions")
    async def get_sessions() -> list[dict[str, Any]]:
        sessions = manager.list()
        current = runner.current()
        if current is not None:
            sessions.append(current.to_dict())
        return sessions

    @app.post("/api/run")
    async def run(req: RunRequest) -> JSONResponse:
        # Legacy/plain command launch shares exactly the same reservation as
        # the diagnostics dashboard; otherwise it would be an API-level bypass
        # around the operation/diagnostic single-owner guarantee.
        launched = await _launch_subprocess_command(
            req.command, req.args, stdin_pipe=False
        )
        if isinstance(launched, JSONResponse):
            return launched
        _command, session, uses_can_bus, uses_cameras = launched
        if session.status != "error":
            asyncio.create_task(
                _watch_diagnostics_run(None, session, uses_can_bus, uses_cameras)
            )
        return JSONResponse(session.to_dict())

    @app.post("/api/sessions/{session_id}/stop")
    async def stop(session_id: str) -> JSONResponse:
        # In-process operation sessions are stopped through the runner, as
        # POST /api/op/stop stops them.
        if runner.get(session_id) is not None:
            current = runner.current()
            if current is not None and current.id == session_id:
                _note_operator_stop()
            session = await asyncio.to_thread(runner.stop)
            return JSONResponse(session.to_dict() if session else {"ok": True})
        ok = await manager.stop(session_id)
        if not ok:
            return JSONResponse({"error": "unknown session"}, status_code=404)
        session = manager.get(session_id)
        return JSONResponse(session.to_dict() if session else {"ok": True})

    @app.post("/api/sessions/{session_id}/input")
    async def session_input(session_id: str, req: SessionInputRequest) -> JSONResponse:
        """Answer a session's interactive prompt (the diagnostics Continue button)."""
        session, _owner = _find_session(session_id)
        if session is None:
            return JSONResponse({"error": "unknown session"}, status_code=404)
        ok = await session.send_input(req.line)
        if not ok:
            return JSONResponse(
                {"error": "session is not accepting input"}, status_code=409
            )
        return JSONResponse({"ok": True})

    @app.get("/api/sessions/{session_id}/log")
    async def get_log(session_id: str, offset: int = 0) -> JSONResponse:
        """Offset-based log poll (HTTP alternative to the WebSocket below)."""
        session, _owner = _find_session(session_id)
        if session is None:
            return JSONResponse({"error": "unknown session"}, status_code=404)
        lines, next_offset = session.read_log(offset)
        return JSONResponse(
            {
                "lines": lines,
                "nextOffset": next_offset,
                "status": session.status,
                "exitCode": session.exit_code,
            }
        )

    @app.websocket("/api/sessions/{session_id}/logs")
    async def logs(ws: WebSocket, session_id: str) -> None:
        await ws.accept()
        session, owner = _find_session(session_id)
        if session is None:
            await ws.send_json({"type": "error", "message": "unknown session"})
            await ws.close()
            return

        queue = owner.subscribe(session)
        try:
            # Replay the buffered backlog first.
            for line in list(session.log):
                await ws.send_json({"type": "log", "line": line})
            await ws.send_json({"type": "status", "session": session.to_dict()})

            async with contextlib.aclosing(
                _stream_until_disconnect(ws, queue)
            ) as stream:
                async for line in stream:
                    if line is None:
                        await ws.send_json(
                            {"type": "status", "session": session.to_dict()}
                        )
                        break
                    await ws.send_json({"type": "log", "line": line})
        except WebSocketDisconnect:
            pass
        finally:
            owner.unsubscribe(session, queue)

    @app.on_event("startup")
    async def _startup() -> None:
        # Poll the paired packs and, on a Jelly, pair them by itself.
        battery.start()
        brain.start()
        # Keep the idle links connected (a no-op unless keep_ready is on).
        keeper.start()

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        # First, so nothing connects or starts behind the teardown below.
        await keeper.close()
        if arm_identification is not None:
            arm_identification.cancel()
        if can_discovery_task is not None and not can_discovery_task.done():
            try:
                await asyncio.wait_for(
                    asyncio.shield(can_discovery_task),
                    _CAN_DISCOVERY_SHUTDOWN_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                _logger.warning(
                    "CAN hardware discovery did not finish within %.0fs; "
                    "shutting down without it",
                    _CAN_DISCOVERY_SHUTDOWN_TIMEOUT_SECONDS,
                )
        await agent_chat.close()
        await asyncio.to_thread(servo_runner.close)
        await runner.shutdown()
        await manager.shutdown()
        await asyncio.to_thread(robot.shutdown)
        await asyncio.to_thread(jelly.shutdown)
        await asyncio.to_thread(safety.shutdown)
        await asyncio.to_thread(brain.shutdown)
        await asyncio.to_thread(scene_hub.shutdown)
        await asyncio.to_thread(lidar_hub.shutdown)
        clear_process_hubs(lidar_hub, scene_hub)
        await asyncio.to_thread(battery.shutdown)

    if static_dir is not None:
        _mount_spa(app, static_dir)

    return app


# Where the release bundle carries the agent page (web/agent), under the
# control panel's build (web/scripts/stage-agent.mjs).
AGENT_PAGE_DIR = "agent"


def _mount_spa(app: FastAPI, static_dir: Path) -> None:
    """Serve the built web bundle with client-side-routing fallback.

    Vite emits content-hashed files under ``assets/`` (safe to cache forever);
    everything else — crucially ``index.html`` — is served ``no-cache`` so a
    rebuild is picked up immediately instead of the browser serving a stale
    ``index.html`` that points at deleted asset hashes.
    """
    # Resolve the boundary once, then delegate file lookup to StaticFiles. Its
    # lookup resolves every candidate and checks ``commonpath`` before returning
    # a FileResponse, so an asset symlink cannot escape the bundle directory.
    # Keep the explicit validation below as a fail-closed boundary for raw ASGI
    # paths as well: clients such as ``curl --path-as-is`` can send ``..``
    # components that ordinary browsers normalize before making a request.
    static_root = static_dir.resolve(strict=True)
    static_files = StaticFiles(directory=static_root, follow_symlink=False)
    immutable = {"Cache-Control": "public, max-age=31536000, immutable"}
    no_cache = {"Cache-Control": "no-cache"}

    def safe_relative_path(full_path: str) -> bool:
        if os.path.isabs(full_path) or "\\" in full_path:
            return False
        if any(component in {".", ".."} for component in full_path.split("/")):
            return False
        try:
            candidate = (static_root / full_path).resolve(strict=False)
            candidate.relative_to(static_root)
        except (OSError, RuntimeError, ValueError):
            return False
        return True

    @app.get("/{full_path:path}", response_model=None)
    async def spa(full_path: str, request: Request) -> Response:
        if full_path.startswith("api/"):
            return JSONResponse({"error": "not found"}, status_code=404)
        if not safe_relative_path(full_path):
            return JSONResponse({"error": "not found"}, status_code=404)
        # The agent page is its own app, staged at agent/ in the bundle. Its
        # asset URLs are relative, so it must load from /agent/, not /agent.
        agent_page = full_path == AGENT_PAGE_DIR or full_path.startswith(
            f"{AGENT_PAGE_DIR}/"
        )
        if full_path == AGENT_PAGE_DIR:
            return RedirectResponse(f"/{AGENT_PAGE_DIR}/", status_code=307)

        if full_path and not full_path.endswith("/"):
            try:
                response = await static_files.get_response(full_path, request.scope)
            except StarletteHTTPException as exc:
                if exc.status_code != 404:
                    raise
            else:
                assets = full_path.startswith(("assets/", f"{AGENT_PAGE_DIR}/assets/"))
                response.headers.update(immutable if assets else no_cache)
                return response

        # Only safe, in-bound application routes receive the SPA fallback:
        # the agent page's own index under agent/, the control panel's
        # everywhere else.
        index = f"{AGENT_PAGE_DIR}/index.html" if agent_page else "index.html"
        try:
            response = await static_files.get_response(index, request.scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404:
                raise
            return JSONResponse({"error": "web bundle not built"}, status_code=404)
        response.headers.update(no_cache)
        return response
