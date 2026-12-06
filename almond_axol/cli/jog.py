"""
Jog Axol from the control panel's Jog page.

Runs a jog session that holds the arms where they are and waits for the
page: plan an IK move for one gripper and execute it, move a gripper while
a jog button is held, raise or lower the lift while a button is held, and
drive the Jelly base from the drive pad.
With ``--sim`` nothing touches the hardware, and the lift and base are
simulated with the real controllers' speeds and ramps.

Like teleop, a robot with Jelly attached and no arm hub jogs just Jelly, and
``--arms false`` (the Robot tab's "Axol arms" switch) leaves the arms
untouched even when the hub is plugged in.

The session is started and stopped by the control panel (``axol serve``),
which owns the page's connection to it. Run it from the panel.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from ..constants import CAN_LEFT, CAN_RIGHT
from ..kinematics.config import KinematicsConfig, apply_mantis_kinematics_profile
from ..robot.config import AxolConfig
from ..settings import resolve_robot_model
from .config import LogLevel

_logger = logging.getLogger(__name__)

# The camera slot whose live image colors the lidar scan in Jog's 3D view.
HEAD_CAMERA = "overhead"
NO_HEAD_CAMERA = (
    "Camera color needs the overhead camera. Turn on its Stream switch in Axol "
    "settings, under Cameras."
)
MONO_HEAD_CAMERA = "Camera color needs a stereo overhead camera."
NO_PREVIEW = "Couldn't read the overhead camera's image. See the Jog log."
CAMERAS_FAILED = "The cameras didn't start. Restart Jog to try again."


@dataclass
class JogCmdConfig:
    """Config for the ``jog`` operation.

    Arm gains and channels come from the shared robot settings, the same as
    gravity compensation and waypoints; the lift and base use the shared
    ``jelly.*`` settings, the same as teleop.
    """

    axol: AxolConfig = field(default_factory=AxolConfig)
    kinematics: KinematicsConfig = field(default_factory=KinematicsConfig)
    left_channel: str | None = CAN_LEFT
    right_channel: str | None = CAN_RIGHT
    sim: bool = False
    """Jog a simulated robot instead of the hardware."""
    arms: bool = True
    """Drive Axol's arms. Off jogs only Jelly and never opens the arm hub."""
    arm_speed: float = 0.6
    """Average speed (rad/s) of the furthest-moving joint along a planned move."""
    min_duration: float = 1.0
    """Shortest planned move, in seconds."""
    gripper_speed: float = 0.06
    """Gripper jog speed (m/s) at full speed."""
    gripper_turn_speed: float = 0.5
    """Gripper jog turn rate (rad/s) at full speed."""
    joint_speed: float = 1.0
    """Fastest any arm joint turns while jogging a gripper (rad/s)."""
    rate_hz: float = 125.0
    """Control-loop rate: arm commands and planned moves are streamed at it."""
    cameras: dict[str, int] = field(default_factory=dict)
    """Cameras streamed to the Jog page, by slot (filled from the camera
    settings by the control panel, as for teleop)."""
    camera_eyes: dict[str, str] = field(default_factory=dict)
    """Which eyes a stereo camera streams, by slot."""
    resolution: str | None = None
    """Camera stream resolution (the camera settings' stream resolution)."""
    kd: float = 0.25
    """Gravity compensation's hand-guiding damping. Shared with gravity
    compensation's settings; jogging never hand-guides."""
    log_level: LogLevel = "INFO"


def build_session(cfg: JogCmdConfig) -> Any:
    """The :class:`~almond_axol.jog.session.JogSession` this config describes."""
    from ..jog.backends import HardwareBackend, SimBackend
    from ..jog.planner import JogPlanner
    from ..jog.servo import JogLimits
    from ..robot.jelly import JellyConfig
    from ..settings import shared_config

    jelly_cfg = shared_config(JellyConfig, "teleop", "jelly")
    kinematics = cfg.kinematics
    apply_mantis_kinematics_profile(kinematics)
    # The fitted gripper picks the mobile Axol's URDF. As for teleop, the
    # robot's axol.gripper decides it; a sim run sends the one it simulates.
    if kinematics.gripper is None:
        kinematics.gripper = cfg.axol.gripper
    # Likewise which Jelly this is (jelly.design).
    if kinematics.jelly_design is None:
        kinematics.jelly_design = jelly_cfg.design

    def planner() -> JogPlanner:
        # Jogging solves one arm at a time in NumPy (kinematics.arm_ik): the
        # same URDF, joint limits and collision capsules as the teleop IK
        # solver, with nothing to compile.
        from ..kinematics.arm_ik import ArmKinematics

        return JogPlanner(
            ArmKinematics(
                kinematics.robot_model,
                gripper=kinematics.gripper,
                jelly=kinematics.jelly_design,
                mount=kinematics.mount,
                collision=kinematics.self_collision,
                collision_margin=kinematics.self_collision_margin,
            )
        )

    if cfg.sim:
        if not cfg.arms:
            raise ValueError(
                "Sim needs the arms. Turn on Axol arms in Settings (or pass "
                "--arms true), or turn off sim."
            )
        model = resolve_robot_model(kinematics.robot_model, mount=kinematics.mount)
        backend: Any = SimBackend(model, jelly_cfg)
    else:
        from ..robot import Axol
        from ..robot.jelly import Jelly, detect_jelly
        from .teleop import arm_channels_present

        detected = detect_jelly(jelly_cfg)
        channels = (cfg.left_channel, cfg.right_channel)
        arms = cfg.arms and any(c is not None for c in channels)
        # As in teleop: Jelly attached without the arm hub jogs just Jelly.
        # With no Jelly either, the arms stay requested so the Axol
        # connection's "CAN interface not found" names the missing hub.
        if arms and detected is not None and not arm_channels_present(*channels):
            _logger.warning(
                "jog: no Axol arm CAN interface found (%s), jogging Jelly only",
                ", ".join(c for c in channels if c),
            )
            arms = False
        if not arms and detected is None:
            if not cfg.arms:
                problem = "Axol arms is off"
                fix = "Turn on Axol arms in Settings (or pass --arms true)"
            else:
                problem = "Both arm CAN channels are off"
                fix = "Set an arm CAN channel in Settings"
            raise ValueError(
                f"Nothing to jog. {problem} and Jelly is not attached. {fix}, "
                "or connect Jelly, then start Jog again."
            )
        axol = (
            Axol(
                config=cfg.axol,
                left_channel=cfg.left_channel,
                right_channel=cfg.right_channel,
            )
            if arms
            else None
        )
        # Jelly's axis snap is fixed when it starts. Jog snaps the drive
        # controls itself, so navigation can steer exact headings.
        jelly = (
            Jelly(dataclasses.replace(detected, axis_snap_deg=0.0))
            if detected is not None
            else None
        )
        backend = HardwareBackend(
            axol,
            jelly,
            snap_deg=detected.axis_snap_deg if detected is not None else 0.0,
        )

    from ..jog.session import JogSession

    return JogSession(
        backend,
        planner,
        rate=cfg.rate_hz,
        arm_speed=cfg.arm_speed,
        min_duration=cfg.min_duration,
        jog_limits=JogLimits(
            linear_speed=cfg.gripper_speed,
            angular_speed=cfg.gripper_turn_speed,
            joint_speed=cfg.joint_speed,
        ),
    )


def _run(cfg: JogCmdConfig, stop_event: threading.Event | None = None) -> None:
    """Run a jog session until the panel stops it."""
    import asyncio

    speeds = (cfg.arm_speed, cfg.gripper_speed, cfg.gripper_turn_speed, cfg.joint_speed)
    if cfg.rate_hz <= 0 or min(speeds) <= 0 or cfg.min_duration < 0:
        raise ValueError(
            "rate_hz and every speed must be positive and min_duration non-negative."
        )
    session = build_session(cfg)
    asyncio.run(_run_with_cameras(cfg, session, stop_event))


async def _run_with_cameras(
    cfg: Any, session: Any, stop_event: threading.Event | None, name: str = "jog"
) -> None:
    """Run ``session``, streaming the configured cameras to the Jog page.

    The page plays them over WebRTC, negotiated on the same VR server and
    relay teleop uses (:func:`.teleop._start_video_relay`). The relay starts
    alongside the session, since opening the cameras can take tens of
    seconds, and a camera that fails never stops jogging. A sim run, or one
    with no cameras, streams nothing. The VR server takes no poses: nothing
    a headset sends moves the robot.

    ``cfg`` needs ``cameras``, ``camera_eyes`` and ``resolution`` (and may
    have ``sim``); the Sensors operation streams through this too, under
    ``name`` in the log.

    Jog on the robot also publishes the overhead camera's live preview
    (:mod:`almond_axol.video.preview`), which colors the lidar scan in the
    3D view, or why there is none.
    """
    from ..video import preview as camera_preview

    sim = bool(getattr(cfg, "sim", False))
    owner = object()
    colors = name == "jog" and not sim
    head = colors and HEAD_CAMERA in (cfg.cameras or {})
    if colors:
        if head:
            camera_preview.starting(owner)
        else:
            camera_preview.failed(owner, NO_HEAD_CAMERA)
    try:
        if sim or not cfg.cameras:
            await session.run(stop_event)
            return
        await _stream_cameras(cfg, session, stop_event, name, owner if head else None)
    finally:
        camera_preview.clear(owner)


async def _stream_cameras(
    cfg: Any,
    session: Any,
    stop_event: threading.Event | None,
    name: str,
    preview_owner: object,
) -> None:
    """Run ``session`` beside the video relay (see :func:`_run_with_cameras`).

    With ``preview_owner``, the relay also opens the overhead camera's live
    preview, published under that owner.
    """
    import asyncio

    from ..video import preview as camera_preview
    from ..vr import VRServer
    from ..vr.config import VRServerConfig
    from .teleop import _start_video_relay, _stereo_serials_for

    server = VRServer(VRServerConfig())
    server.set_video_expected(True)
    relay: Any = None

    async def start_relay() -> None:
        nonlocal relay
        stereo: set[int] = set()
        try:
            stereo = await asyncio.to_thread(_stereo_serials_for, cfg)
            preview = HEAD_CAMERA if preview_owner is not None else None
            relay = await asyncio.to_thread(_start_video_relay, cfg, stereo, preview)
        except Exception:  # noqa: BLE001 - jogging goes on without video
            _logger.exception("%s: camera streaming unavailable", name)
            relay = None
        server.set_video_manager(relay)
        if relay is not None:
            _logger.info("%s: streaming %s", name, ", ".join(sorted(cfg.cameras)))
        if preview_owner is not None:
            source = getattr(relay, "preview", None)
            if source is not None:
                camera_preview.ready(preview_owner, source)
            elif relay is None:
                camera_preview.failed(preview_owner, CAMERAS_FAILED)
            elif int(cfg.cameras[HEAD_CAMERA]) not in stereo:
                camera_preview.failed(preview_owner, MONO_HEAD_CAMERA)
            else:
                camera_preview.failed(preview_owner, NO_PREVIEW)

    async with server:
        cameras = asyncio.create_task(start_relay())
        try:
            await session.run(stop_event)
        finally:
            # Opening the cameras can't be interrupted: let it finish, then
            # close them.
            await asyncio.shield(cameras)
            if preview_owner is not None:
                camera_preview.clear(preview_owner)
            if relay is not None:
                await asyncio.to_thread(relay.shutdown)


def main(argv: list[str]) -> None:
    from .config import normalize_bool_flags, parse

    cfg = parse(JogCmdConfig, normalize_bool_flags(argv, "sim"), settings_op="jog")
    logging.basicConfig(level=getattr(logging, cfg.log_level), force=True)
    try:
        _run(cfg)
    except KeyboardInterrupt:
        print("\nExiting jog ...")
