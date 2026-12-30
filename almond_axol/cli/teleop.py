"""
axol teleop [--sim]

Run a Teleop session: drive Axol from the control panel's Teleop page, from
a VR headset, or both. Drives the real Axol robot by default; pass ``--sim``
to use the browser visualizer instead (a mobile Axol then gets a simulated
Jelly). Every robot config field is reachable from the CLI (draccus-style)
or from a JSON/YAML file:

    axol teleop                                       # real robot
    axol teleop --sim                                 # browser visualizer
    axol teleop --mantis                              # Mantis rigs: triggers drive the grippers
    axol teleop --axol.left_stiffness 0.8
    axol teleop --axol.left.elbow.kp 60 --axol.right.gripper.torque_limit 0.7
    axol teleop --teleop.position_multiplier 2.0      # scale hand motion 2x
    axol teleop --page.arm_speed 0.4                  # slower planned moves on the page
    axol teleop --left_channel null                   # disable the left arm
    axol teleop --arms false                           # drive just Jelly, arms untouched
    axol teleop --jelly.wheels false                   # leave attached wheels cold
    axol teleop --head.follow false                    # keep the motorized head still
    axol teleop --sim --head.simulate true             # simulate a motorized head
    axol teleop --config_path my_teleop.json          # whole-config file
    axol teleop --no_settings                          # ignore ~/.almond/settings.json

Jelly (x-drive base + telescoping lift) needs no enabling: the wheels are
driven when their CAN interface (``can_alm_axol_b``) is present and the lift
when its bus is, unless switched off with ``--jelly.wheels`` / ``--jelly.lift``
(the control panel's Robot tab). Likewise the arms are skipped when their CAN
interfaces are absent but Jelly's are present. A motorized head is driven when
its motors answer on ``can_alm_axol_h`` and turns with the headset, unless
switched off with ``--head.enabled false``.

The robot's shared settings file (``~/.almond/settings.json``, the one the
control panel edits) is applied by default beneath the config file and the
flags, so a direct run uses the same values as a panel-launched one.
"""

import asyncio
import dataclasses
import functools
import logging
import os
import socket
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .. import progress
from ..utils import affinity
from ..utils.logquiet import quiet_noisy_loggers
from ..utils.network import local_ip
from .config import TeleopCmdConfig, normalize_bool_flags, parse

if TYPE_CHECKING:
    from ..jog.planner import JogPlanner
    from ..robot.jelly import JellyConfig
    from ..teleop import VRTeleop
    from ..teleop.page import TeleopArbiter

_logger = logging.getLogger(__name__)


def _prepare_mantis_teleop(cfg: TeleopCmdConfig) -> None:
    """Validate the Mantis teleop flags before touching live hardware.

    Mantis teleop is grippers-only by design: the rig triggers drive the two
    grippers over CAN and nothing else starts (no tracking, VR server,
    cameras, or transforms). Tracked Mantis runs belong to data collection.
    """
    if cfg.sim:
        raise ValueError("--mantis and --sim are mutually exclusive")


def mantis_rig_channels(cfg: TeleopCmdConfig) -> tuple[str | None, str | None]:
    """The two rig channels a Mantis run opens (Axol defaults map to the rig's)."""
    from ..constants import CAN_LEFT, CAN_MANTIS_LEFT, CAN_MANTIS_RIGHT, CAN_RIGHT

    left = cfg.left_channel
    right = cfg.right_channel
    if left == CAN_LEFT:
        left = CAN_MANTIS_LEFT
    if right == CAN_RIGHT:
        right = CAN_MANTIS_RIGHT
    return left, right


def main(argv: list[str]) -> None:
    """Parse the CLI config and run a VR teleop session."""
    normalized_argv = normalize_bool_flags(argv, "sim", "mantis")
    # The robot's shared settings (~/.almond/settings.json, the control
    # panel's file) sit beneath config-file/CLI overrides — see parse().
    cfg = parse(TeleopCmdConfig, normalized_argv, settings_op="teleop")
    if cfg.mantis:
        # A Mantis run inherits the host's saved rig CAN channel map
        # (Settings → Mantis) instead of the Axol arm map — the same
        # conditional fold the control panel applies.
        cfg = parse(
            TeleopCmdConfig,
            normalized_argv,
            settings_op="teleop",
            settings_args={"mantis": True},
        )
    # force=True: a dependency imported before this point may install a root
    # handler (leaving the level at WARNING), which would make this a no-op
    # and silently drop the INFO status lines.
    logging.basicConfig(level=getattr(logging, cfg.log_level), force=True)
    # The fitted gripper is a robot setting; teleop follows it (box mode).
    from ..teleop.config import adopt_robot_gripper

    adopt_robot_gripper(cfg.teleop, cfg.axol.gripper)
    quiet_noisy_loggers()

    # System setup (Jetson clock pinning, the GStreamer NVENC stack) is handled
    # by the host installer + its boot service, not here — see
    # `axol jetson.setup` / `axol gst.install`. This entry point just runs.

    if cfg.mantis:
        # Grippers-only: nothing to connect to (no VR server or tracking).
        _prepare_mantis_teleop(cfg)
        asyncio.run(_run(cfg))
        return

    hostname = socket.gethostname()
    host_ip = local_ip()
    print("Drive Axol from the Teleop page in the control panel, or connect")
    print("the VR app (https://axol.almond.bot) to this machine:")
    print(f"  Hostname : {hostname}.local")
    print(f"  IP       : {host_ip}")

    asyncio.run(_run(cfg))


def _stereo_serials_for(cfg: TeleopCmdConfig) -> set[int]:
    """Serials among the configured cameras that are stereo ZED X units.

    Auto-detected from each serial's device kind (see
    :func:`almond_axol.zed.stereo_serials`) so operators never flag stereo by
    hand — any camera slot (overhead or a wrist) opens through the stereo flow
    when its serial is a stereo ZED X. Best-effort: any enumeration failure
    treats every configured camera as mono.
    """
    if not cfg.cameras:
        return set()
    from ..zed import stereo_serials

    detected = stereo_serials()
    return {int(s) for s in cfg.cameras.values() if int(s) in detected}


def _stereo_eyes_for(name: str) -> tuple[list[str], bool]:
    """``(eyes, suffix)`` for a stereo camera slot under the wrist policy.

    Only the head (``overhead``) camera streams both eyes — packed side-by-side
    into a single ``{name}_sbs`` track on the gst pipeline (see ``stream_sbs``
    in ``_start_video_relay``), or per-lens ``{name}_left`` / ``{name}_right``
    tracks on the SDK fallback. Every other slot (the wrists) streams just its
    left eye under the plain ``{name}``, so a stereo wrist encodes and ships
    exactly one feed, costing the same as a mono one. This is what keeps the
    control loop's spare CPU regardless of wrist camera type.
    """
    if name == "overhead":
        return ["left", "right"], True
    return ["left"], False


def _stream_eyes_for(cfg: TeleopCmdConfig, name: str) -> tuple[list[str], bool]:
    """``(eyes, suffix)`` for a stereo slot's headset stream.

    Honours an explicit per-slot ``--camera_eyes`` override (``both`` streams
    both eyes per-lens, suffixed; ``left`` / ``right`` streams that single eye
    under the plain name), falling back to the default head/wrist policy
    (:func:`_stereo_eyes_for`) for slots the operator left unset.
    """
    eyes = (cfg.camera_eyes or {}).get(name)
    if eyes == "both":
        return ["left", "right"], True
    if eyes in ("left", "right"):
        return [eyes], False
    return _stereo_eyes_for(name)


def _start_video_relay(
    cfg: TeleopCmdConfig,
    stereo_set: set[int],
    *,
    depth: bool = False,
) -> Any | None:
    """Start the out-of-process video relay for the configured cameras.

    The relay subprocess opens the ZED cameras through the GPU-resident gst
    pipeline (``gst_zed``: ``zedxonesrc`` grab + NVENC encode on the GPU),
    falling back to the ZED SDK grab + in-Python NVENC path when the gst stack
    is unavailable, and ships WebRTC with aiortc — so video traffic can't
    contend with the teleop control loops (in-process sending measurably halves
    the IK rate). Returns ``None`` when the relay can't be used (no cameras, or
    aiortc isn't installed), in which case the caller uses the in-process path.

    With ``depth`` (Teleop only: nothing else builds a scene), every
    stereo camera with depth also computes the ZED SDK's neural depth for the
    3D scene (:func:`almond_axol.video.depth_specs.apply_depth_specs`).
    """
    if not cfg.cameras:
        return None
    try:
        from ..video.video import webrtc_available
        from ..video.video_proc import VideoRelayProcess
    except Exception as exc:  # noqa: BLE001 - aiortc missing
        _logger.debug("video relay unavailable: %s", exc)
        return None

    if not webrtc_available():
        return None

    resolution = cfg.resolution or "HD1200"
    specs: dict[str, dict[str, Any]] = {}
    for name, serial in cfg.cameras.items():
        spec: dict[str, Any] = {
            "serial": serial,
            "resolution": resolution,
            # Keep capture at the broadly-supported hardware rate. The encoded
            # WebRTC branch is independently capped at 30 fps; stereo HD1200
            # cameras may reject a native 30 fps capture mode.
            "fps": 60,
        }
        if int(serial) in stereo_set:
            spec["stereo"] = True
            spec["eyes"], spec["eye_suffix"] = _stream_eyes_for(cfg, name)
            # Both eyes ship packed side-by-side in one track (one decoder
            # session on the headset); the per-eye keys remain as the SDK
            # fallback, which can't pack.
            if len(spec["eyes"]) == 2:
                spec["stream_sbs"] = True
        specs[name] = spec

    plain = {name: dict(spec) for name, spec in specs.items()}
    if depth:
        from ..video.depth_specs import apply_depth_specs

        apply_depth_specs(
            specs,
            [name for name, serial in cfg.cameras.items() if int(serial) in stereo_set],
            getattr(cfg, "depth_models", None),
        )

    try:
        relay = VideoRelayProcess(specs)
    except RuntimeError as exc:
        if specs == plain:
            raise
        _logger.warning(
            "teleop: the cameras didn't start with depth (%s). Starting them "
            "without it: no 3D scene in this session.",
            exc,
        )
        relay = VideoRelayProcess(plain)
    if not relay.has_sources:
        relay.shutdown()
        return None
    return relay


def _connect_zed_cameras(
    cfg: TeleopCmdConfig, stereo_set: set[int]
) -> list[tuple[str, Any]]:
    """Open the local ZED cameras selected by ``cfg`` → ``(slot, camera)`` pairs.

    Opens each camera through the ZED Python SDK
    (:class:`~almond_axol.video.zed_sdk.ZedSdkCamera`, or
    :class:`~almond_axol.video.zed_sdk.ZedSdkStereoCamera` for any camera whose
    serial is a stereo ZED X) — no ``lerobot`` involved. Used for the
    in-process fallback when the relay subprocess can't run; the frames are
    encoded + sent by an in-process aiortc :class:`WebRTCManager`. Slots whose
    camera is absent are skipped (best-effort preview). Returns an empty list
    when no cameras are configured or no backend is available. Runs
    synchronously (blocks on camera startup), so call it off the event loop.
    """
    if not cfg.cameras:
        return []

    from ..video import zed_sdk

    # pyzed ships with the ZED SDK (``axol zed.install``), never from PyPI.
    sdk_exc = zed_sdk.sdk_import_error()

    # Capture at the requested resolution; without one, width/height of None
    # adopt each camera's SDK default (HD1200 on GMSL) on connect.
    width: int | None = None
    height: int | None = None
    if cfg.resolution:
        dims = zed_sdk.ZED_RESOLUTION_DIMS.get(cfg.resolution)
        if dims is None:
            _logger.warning(
                "unknown ZED resolution %r (expected one of %s); "
                "using the camera default",
                cfg.resolution,
                ", ".join(zed_sdk.ZED_RESOLUTION_DIMS),
            )
        else:
            width, height = dims

    def _connect(name: str, serial: int, **kwargs: Any) -> Any | None:
        """Open one camera through the SDK at its full capture rate.

        The WebRTC adapter independently caps delivery at 30 fps, so recording
        and policy capture rates do not become streaming settings.
        """
        if sdk_exc is not None:
            _logger.warning("teleop: %s camera unavailable (%s)", name, sdk_exc)
            return None
        cls = (
            zed_sdk.ZedSdkStereoCamera if kwargs.get("stereo") else zed_sdk.ZedSdkCamera
        )
        for fps in (60, None):
            cam = cls(
                zed_sdk.ZedSdkCameraConfig(
                    serial=serial, fps=fps, width=width, height=height, **kwargs
                )
            )
            try:
                cam.connect(warmup=False)
                return cam
            except RuntimeError as exc:
                # Live-parameter mismatch (unsupported fps/resolution) → retry
                # at the camera default.
                _logger.info("teleop: %s camera rejected %s fps (%s)", name, fps, exc)
            except Exception as exc:  # noqa: BLE001 - camera absent → skip it
                _logger.info("teleop: %s camera not available (%s)", name, exc)
                return None
        return None

    cameras: list[tuple[str, Any]] = []
    for name, serial in cfg.cameras.items():
        # A stereo camera carries both eyes on one grab. The head camera exposes
        # both per-lens ({name}_left / {name}_right); a wrist exposes only its
        # left eye under the plain {name} (see _stereo_eyes_for) so it streams
        # one feed like a mono camera.
        if int(serial) in stereo_set:
            stereo = _connect(name, serial, stereo=True)
            if stereo is None:
                continue
            eyes, suffix = _stream_eyes_for(cfg, name)
            for side in eyes:
                view = stereo.left_view if side == "left" else stereo.right_view
                cameras.append((f"{name}_{side}" if suffix else name, view))
            continue

        cam = _connect(name, serial)
        if cam is None:
            continue
        cameras.append((name, cam))
    if not cameras and sdk_exc is not None:
        _logger.error(
            "ZED camera preview unavailable: neither the gst pipeline nor the ZED "
            "SDK fallback could open a camera (%s). Run `axol zed.install` (and "
            "`axol gst.install`) on the robot.",
            sdk_exc,
        )
    return cameras


def _register_zed_video(teleop: "VRTeleop", cameras: list[tuple[str, Any]]) -> None:
    """Register connected ZED cameras as WebRTC sources for the headset.

    The bare ``ZedSdkCamera`` / stereo eyes are registered directly; the in-process
    aiortc relay samples each one on the fixed 30 fps headset clock (NVENC encode
    + aiortc RTP send) — see :func:`almond_axol.video.video._track_for_source`.
    """
    if not cameras:
        return

    sources = dict(cameras)
    try:
        teleop.set_video_sources(sources)
        _logger.info("teleop: streaming cameras to headset: %s", ", ".join(sources))
    except Exception as exc:  # noqa: BLE001
        _logger.warning("failed to enable camera video: %s", exc)


def _wire_jelly_imu(cfg: TeleopCmdConfig, jelly: Any) -> Any | None:
    """Feed Jelly's heading hold from the board BMI088 (``--jelly.imu``).

    The yaw reference is the carrier board's own IMU rather than a camera, so
    nothing here touches the video path — the overhead ZED keeps the relay's
    GStreamer pipeline.

    Returns a :class:`~almond_axol.robot.gyro.BoardYawRateSource` the caller
    must close on exit, or ``None``. Best-effort: any failure logs and leaves
    Jelly without a heading hold (which is inert when no yaw rates arrive,
    and says so once Jelly starts driving).
    """
    if jelly is None or not cfg.jelly.imu:
        return None
    try:
        from ..robot.gyro import BoardYawRateSource

        src = BoardYawRateSource(jelly.feed_yaw_rate)
        src.open()
        return src
    except Exception as exc:  # noqa: BLE001 - heading hold is best-effort
        _logger.warning(
            "Jelly IMU: could not start the board gyro (%s); heading hold disabled",
            exc,
        )
        return None


def arm_channels_present(*channels: str | None) -> bool:
    """Whether any of these arm CAN interfaces exists on this host.

    The Axol hub's channels are pinned to ``can_alm_axol_l`` / ``_r`` by
    ``axol can.setup`` (or the control panel's CAN discovery), so an interface
    existing under ``/sys/class/net`` is the hub being plugged in. A ``None``
    channel is an arm deliberately disabled and never counts.
    """
    from ..robot.jelly import _iface_exists

    return any(channel is not None and _iface_exists(channel) for channel in channels)


def _arm_channels_present(cfg: TeleopCmdConfig) -> bool:
    """Whether any of this session's configured arm CAN interfaces exists."""
    return arm_channels_present(cfg.left_channel, cfg.right_channel)


def select_hardware(cfg: TeleopCmdConfig) -> tuple[bool, "JellyConfig | None"]:
    """Decide what a session drives: ``(arms, jelly)``.

    The hardware is inferred from the CAN interfaces present, gated by the
    operator's switches (``arms``, ``jelly.wheels``, ``jelly.lift`` — the
    control panel's Robot tab). ``jelly`` is the narrowed Jelly config
    (:func:`~almond_axol.robot.jelly.detect_jelly`) or ``None`` when no
    Jelly bus is attached. Sim always models the arms, and models Jelly
    (:class:`~almond_axol.jog.sim.SimJelly`) when the robot is the mobile
    Axol and the Jelly wheels or lift switch is on.

    The arms are skipped (with a warning) when their interfaces are absent
    but Jelly's are present — a Jelly-only robot, or a hub left unplugged.
    With no Jelly attached the arms stay requested so the normal "CAN
    interface not found" error from the Axol connection names the problem.
    """
    if cfg.sim:
        if not cfg.arms:
            raise ValueError(
                "sim models the arms, so it needs --arms on. Drop --sim or "
                "--arms false."
            )
        from ..constants import AxolModel
        from ..settings import resolve_robot_model

        model = resolve_robot_model(
            cfg.kinematics.robot_model, mount=cfg.kinematics.mount
        )
        if model is AxolModel.MOBILE and (cfg.jelly.wheels or cfg.jelly.lift):
            return True, cfg.jelly
        return True, None

    from ..robot.jelly import detect_jelly

    jelly = detect_jelly(cfg.jelly)
    arms = cfg.arms
    if arms and jelly is not None and not _arm_channels_present(cfg):
        _logger.warning(
            "teleop: no Axol arm CAN interface found (%s) — driving Jelly only",
            ", ".join(c for c in (cfg.left_channel, cfg.right_channel) if c),
        )
        arms = False
    if not arms and jelly is None:
        raise ValueError(_nothing_to_drive(cfg))
    return arms, jelly


def _nothing_to_drive(cfg: TeleopCmdConfig) -> str:
    """Why :func:`select_hardware` found nothing to drive, and what to flip.

    Reports each switch against its interface separately, so a switch turned
    off with its hardware attached (the usual cause) is named as the fix
    rather than reading as missing hardware.
    """
    from ..robot.jelly import _iface_exists
    from ..robot.lift import resolve_lift_channel

    status: list[str] = []
    # (UI label, CLI flag) of each switched-off part whose hardware is attached.
    switch_on: list[tuple[str, str]] = []

    if _arm_channels_present(cfg):
        status.append("Axol arms is off, but the arm hub is attached.")
        switch_on.append(("Axol arms", "--arms true"))
    else:
        status.append("Axol arms is off.")

    wheels_bus = cfg.jelly.channel
    if not cfg.jelly.wheels:
        if wheels_bus is not None and _iface_exists(wheels_bus):
            status.append(f"Jelly wheels is off, but {wheels_bus} is attached.")
            switch_on.append(("Jelly wheels", "--jelly.wheels true"))
        else:
            status.append("Jelly wheels is off.")
    elif wheels_bus is None:
        status.append("Jelly wheels has no CAN interface set.")
    else:
        status.append(f"Jelly wheels is on, but {wheels_bus} is not attached.")

    lift_bus = resolve_lift_channel(cfg.jelly.lift_channel)
    if not cfg.jelly.lift:
        if _iface_exists(lift_bus):
            status.append(f"Jelly lift is off, but {lift_bus} is attached.")
            switch_on.append(("Jelly lift", "--jelly.lift true"))
        else:
            status.append("Jelly lift is off.")
    else:
        status.append(f"Jelly lift is on, but {lift_bus} is not attached.")

    if switch_on:
        labels = " or ".join(label for label, _ in switch_on)
        flags = " or ".join(flag for _, flag in switch_on)
        action = (
            f"Turn on {labels} in Settings (or pass {flags}), then start teleop again."
        )
    else:
        action = (
            "Connect Jelly or the arm hub, turn on its switch in Settings "
            "(Axol arms, Jelly wheels or Jelly lift), then start teleop again. "
            "Run `axol can.setup` if the CAN adapter does not appear."
        )
    return " ".join(["Nothing to drive.", *status, action])


def _open_jelly(cfg: TeleopCmdConfig, jelly_cfg: "JellyConfig") -> tuple[Any, float]:
    """``(jelly, snap_deg)``: Jelly (simulated in sim), opened with its snap off.

    Jelly's axis snap is fixed when it starts. The Teleop page and the
    headset share it through :class:`~almond_axol.teleop.page.TeleopArbiter`,
    which snaps the drive controls itself (``snap_deg``, the configured
    ``jelly.axis_snap_deg``), so navigation can steer exact headings.
    """
    snap = float(jelly_cfg.axis_snap_deg)
    opened = dataclasses.replace(jelly_cfg, axis_snap_deg=0.0)
    if cfg.sim:
        from ..jog.sim import SimJelly

        return SimJelly(opened, wheels=opened.wheels, lift=opened.lift), snap
    from ..robot.jelly import Jelly

    return Jelly(opened), snap


def _page_planner(cfg: TeleopCmdConfig) -> Callable[[], "JogPlanner"]:
    """The Teleop page's planner factory for this session's robot.

    The page solves one arm at a time in NumPy
    (:class:`~almond_axol.kinematics.arm_ik.ArmKinematics`): the same URDF,
    joint limits and collision capsules as the headset's IK solver, with
    nothing to compile. Built on its own thread when the session starts.
    """
    kinematics = cfg.kinematics
    model = kinematics.robot_model
    gripper = kinematics.gripper or cfg.axol.gripper
    jelly_design = kinematics.jelly_design or cfg.jelly.design
    wrist_camera = kinematics.wrist_camera or cfg.axol.wrist_camera

    def planner() -> "JogPlanner":
        from ..jog.planner import JogPlanner
        from ..kinematics.arm_ik import ArmKinematics

        return JogPlanner(
            ArmKinematics(
                model,
                gripper=gripper,
                jelly=jelly_design,
                wrist_camera=wrist_camera,
                mount=kinematics.mount,
                collision=kinematics.self_collision,
                collision_margin=kinematics.self_collision_margin,
                urdf=kinematics.model_urdf,
            )
        )

    return planner


def _make_arbiter(
    cfg: TeleopCmdConfig, jelly: Any | None, snap_deg: float, *, has_arms: bool
) -> "TeleopArbiter":
    """The arbiter sharing this session between the Teleop page and the headset."""
    from ..teleop.page import TeleopArbiter

    cfg.page.validate()
    return TeleopArbiter(
        _page_planner(cfg),
        jelly=jelly,
        mode="sim" if cfg.sim else "hardware",
        has_arms=has_arms,
        rate=cfg.teleop.frequency,
        page=cfg.page,
        snap_deg=snap_deg,
    )


async def _run_jelly_only(cfg: TeleopCmdConfig, jelly_cfg: "JellyConfig") -> None:
    """Drive only Jelly, from the Teleop page or the headset. The arms stay cold.

    No Axol construction, no IK, no arm CAN: just the VR server for the
    thumbstick stream, the Teleop page's arbiter (the drive pad, the lift
    and navigation) and the :class:`~almond_axol.robot.jelly.Jelly`. The
    stick mapping applies unchanged (stick deadman, reset stop, staleness
    timeout, see ``Jelly.vr_command``). ``jelly_cfg`` is the config narrowed
    to the attached hardware (see :func:`select_hardware`); the rest of the
    ``jelly.*`` parameters (speeds, imu, ...) apply as usual.
    """
    from ..robot.head import enable_or_warn, head_for_session
    from ..scene import feed
    from ..vr import VRServer

    head = await asyncio.to_thread(head_for_session, cfg.head)
    progress.plan(["jelly", *(["head"] if head is not None else []), "headset"])
    progress.step("jelly")
    jelly, snap = _open_jelly(cfg, jelly_cfg)
    arbiter = _make_arbiter(cfg, jelly, snap, has_arms=False)
    server = VRServer(cfg.vr_server)
    server.set_mode("teleop")
    _install_vr_routes(server)
    arbiter.bind(None, server)

    # headset_frame is thread-safe, and a frame.reset stops the base; with no
    # arms there is no reset trajectory to wait out (resetting stays False).
    def on_frame(frame: Any) -> None:
        arbiter.headset_frame(frame)
        if head is not None:
            head.apply_vr_frame(frame)

    server.set_on_frame(on_frame)

    await jelly.enable()
    imu_src = _wire_jelly_imu(cfg, jelly)
    _logger.info(
        "Driving Jelly only, from the control panel, the agent page or the headset thumbsticks. "
        "The arms are untouched."
    )
    try:
        if head is not None:
            progress.step("head")
            head = await enable_or_warn(head)
            arbiter.bind_head(head)
        progress.step("headset")
        async with server, arbiter.running():
            progress.ready()
            await asyncio.Event().wait()  # until Ctrl-C / supervisor stop
    finally:
        if imu_src is not None:
            await asyncio.to_thread(imu_src.close)
        try:
            await jelly.disable()
        finally:
            if head is not None:
                await head.disable()
            feed.clear_history()


def _install_vr_routes(server: Any) -> None:
    """Serve the lidar (map, navigation) on the VR port too.

    The headset reaches the VR port over USB and Funnel as well as the LAN.
    Best-effort: without the serve stack the headset just shows no map.
    """
    try:
        from ..serve.sockets import install_vr_routes

        install_vr_routes(server)
    except Exception as exc:  # noqa: BLE001 - the headset still drives the arms
        _logger.warning("teleop: the headset won't get the map (%s)", exc)


def _session_urdf(cfg: TeleopCmdConfig) -> str | None:
    """This session's robot URDF, for the 3D scene (None when unknown): the
    calibrated model the session resolved at its start, else the bundled one."""
    return cfg.kinematics.model_urdf or _bundled_urdf(cfg)


def _bundled_urdf(cfg: TeleopCmdConfig) -> str | None:
    """The bundled URDF of this session's robot model (None when unknown)."""
    from ..constants import AxolModel, urdf_path

    model = cfg.kinematics.robot_model
    if model is None:
        return None
    try:
        mobile = AxolModel(model) is AxolModel.MOBILE
        return str(
            urdf_path(
                model,
                gripper=(cfg.kinematics.gripper or cfg.axol.gripper)
                if mobile
                else "parallel",
                jelly=(cfg.kinematics.jelly_design or cfg.jelly.design)
                if mobile
                else "v1",
                wrist_camera=cfg.kinematics.wrist_camera or cfg.axol.wrist_camera,
            )
        )
    except (ValueError, KeyError):
        return None


def _with_urdf(sources: list[Any], urdf: str | None) -> list[Any]:
    """Name the session's URDF in each depth source (the scene poses with it)."""
    if urdf is None:
        return list(sources)
    return [
        dataclasses.replace(s, shm_meta={**(s.shm_meta or {}), "urdf": urdf})
        for s in sources
    ]


def _follow_relay(relay: Any, owner: object, urdf: str | None) -> None:
    """Keep the 3D scene in step with the video relay's cameras.

    The relay reconnects a camera that stops (an Argus restart on the
    Jetson), and starts over as a whole when it can't: the scene shows
    which cameras are reconnecting, and reads the new depth blocks after a
    restart.
    """
    from ..scene import feed

    def on_states(states: dict[str, dict]) -> None:
        feed.set_camera_health(owner, states)

    def on_depth(depth: list[Any]) -> None:
        feed.set_depth_sources(owner, _with_urdf(depth, urdf))

    relay.on_camera_states = on_states
    relay.on_depth_sources = on_depth


def _start_sim_scene(
    cfg: TeleopCmdConfig, arbiter: "TeleopArbiter", owner: object
) -> None:
    """Simulated depth (and on Jelly v2, a simulated lidar) for ``--sim``.

    The sim robot starts at :data:`~almond_axol.nav.sim.TELEOP_START` in
    :func:`~almond_axol.nav.sim.teleop_world`, facing a table. The head
    camera renders that room into the 3D scene; on Jelly v2 (the one
    Jelly with a lidar) the lidar scans the same room, so the scene and the
    lidar map line up. Undo with :func:`_stop_sim_scene`.
    """
    from ..constants import AxolModel, has_wrist_depth, normalize_jelly_design
    from ..nav.sim import TELEOP_START, teleop_world
    from ..scene import feed
    from ..scene.sim import sim_spec

    mobile = (
        cfg.kinematics.robot_model is not None
        and AxolModel(cfg.kinematics.robot_model) is AxolModel.MOBILE
    )
    design = normalize_jelly_design(cfg.kinematics.jelly_design or cfg.jelly.design)
    if mobile and design == "v2" and arbiter.sim_jelly is not None:
        from ..serve.lidar_link import set_sim_lidar

        set_sim_lidar(
            owner, arbiter.base_pose, world=teleop_world(), origin=TELEOP_START
        )
        _logger.info("teleop: simulated lidar on Jelly v2")
    specs = [sim_spec("overhead", world="teleop", origin=list(TELEOP_START))]
    nano = cfg.kinematics.robot_model is not None and has_wrist_depth(
        cfg.kinematics.robot_model,
        gripper=cfg.kinematics.gripper or cfg.axol.gripper,
        jelly=design,
        wrist_camera=cfg.kinematics.wrist_camera or cfg.axol.wrist_camera,
    )
    if nano:
        # The Nano wrist cameras, for the arm-camera scan.
        from ..scene.posing import SLOT_LINKS

        specs += [
            sim_spec(
                slot,
                world="teleop",
                model_name="ZED X Nano",
                origin=list(TELEOP_START),
                link=SLOT_LINKS[slot],
            )
            for slot in ("left_arm", "right_arm")
        ]
    feed.set_depth_sources(owner, _with_urdf(specs, _session_urdf(cfg)))
    arbiter.set_sim_touch(_sim_touch(cfg, arbiter))


def _sim_touch(cfg: TeleopCmdConfig, arbiter: "TeleopArbiter") -> Any:
    """The sim arms' made-up touch (:class:`~almond_axol.jog.touch.SimTouch`)
    on the table and the items in :func:`~almond_axol.nav.sim.teleop_world`,
    so a guarded agent move feels them as on the robot."""
    import math

    import numpy as np

    from ..jog.touch import SimTouch, Solid
    from ..nav.geometry import planar_matrix
    from ..nav.sim import TELEOP_START, teleop_world
    from ..scene.posing import RobotPoser

    near = [
        b
        for b in teleop_world().boxes
        if math.hypot(b.cx - TELEOP_START[0], b.cy - TELEOP_START[1]) < 2.5
    ]
    poser = RobotPoser.from_urdf(_session_urdf(cfg))
    origin = planar_matrix(*TELEOP_START)

    def solids() -> list[Solid]:
        pose = arbiter.base_pose() or (0.0, 0.0, 0.0)
        raised = arbiter.lift_raised()
        T_world_torso = (
            origin
            @ planar_matrix(*pose)
            @ poser.base_from("root", lift_raised=1.0 if raised is None else raised)
        )
        T = np.linalg.inv(T_world_torso)
        out = []
        for box in near:
            lo, hi = box.bounds()
            out.append(
                Solid(
                    T[:3, :3] @ ((lo + hi) / 2.0) + T[:3, 3],
                    T[:3, :3],
                    (hi - lo) / 2.0,
                )
            )
        return out

    def tips(q: np.ndarray) -> Any:
        planner = arbiter.controller.planner
        return None if planner is None else planner.tips(q)

    def levers(q: np.ndarray, side: str) -> np.ndarray:
        kin = arbiter.controller.planner.kinematics
        frames = kin.frames(q[kin.indices(side)], side)
        return frames.jacobian(frames.tip[0])[2]

    return SimTouch(tips, solids, levers=levers)


def _stop_sim_scene(owner: object, arbiter: "TeleopArbiter | None" = None) -> None:
    from ..serve.lidar_link import clear_sim_lidar

    clear_sim_lidar(owner)
    if arbiter is not None:
        arbiter.set_sim_touch(None)


async def _run(cfg: TeleopCmdConfig) -> None:
    """Run teleop under the same CPU-affinity guard as ``collect-data``.

    The 120 Hz control loop, the VR pose thread and the IK dispatch thread
    all start inside :func:`_run_session`, so pinning the calling thread here
    puts every one of them on the control core (children inherit the mask)
    exactly as ``collect-data`` / ``collect-dagger`` do. Until 2026-09-15 plain
    teleop skipped this and its loop floated across all cores as an ordinary
    CFS thread — which the kernel then parked on whichever core looked idle,
    including the two SCHED_FIFO CAN cores, the ``nice -10`` IK core and the
    camera cores' FIFO capture chain. Runnable-but-waiting time on that thread
    measured 60–120 ms per second with the headset streaming (near zero with
    the cameras off), i.e. one in twelve ticks landed 15–65 ms late, which the
    operator felt as the arms hitching and lunging. The Rust core, IK solve
    time and the pose transport were all clean in the same sessions.

    Pinned, the loop then shared its single core as an equal CFS peer with the
    VR pose thread, the IK dispatch thread and the diagnostics scanners and
    still waited 300 ms of every second for the CPU (one tick in fifty late),
    so the control thread also runs ``SCHED_FIFO`` — thread-scoped, with the
    threads and processes it spawns reset to CFS — see
    :func:`~almond_axol.utils.affinity.prioritize_control_thread`.

    A host that offers ``SCHED_FIFO`` and denies it raises
    :exc:`~almond_axol.utils.affinity.ControlSchedulingError` before the
    session starts, rather than running a loop that hitches: the denial is
    almost always an rtprio grant that never reached this login, which is
    invisible from the code and looks exactly like a regression.

    The original mask and policy are restored on exit so a long-lived
    ``serve`` worker is never left narrowed or FIFO; when the mask cannot be
    captured the pin is skipped rather than risk that.
    """
    try:
        original_affinity = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        original_affinity = None
    fifo = False
    try:
        # Inside the guard: a denied real-time class raises, and the mask
        # pin_realtime() just narrowed still has to be handed back.
        if original_affinity is not None:
            affinity.pin_realtime()
            fifo = affinity.prioritize_control_thread()
        await _run_session(cfg)
    finally:
        if fifo:
            affinity.release_control_thread()
        if original_affinity is not None:
            try:
                os.sched_setaffinity(0, original_affinity)
            except (AttributeError, OSError):
                _logger.warning(
                    "teleop: could not restore the original CPU affinity",
                    exc_info=True,
                )


async def _run_session(cfg: TeleopCmdConfig) -> None:
    if cfg.mantis:
        # Grippers-only Mantis teleop: no VR server, tracker bridge, or
        # cameras — the rig triggers drive the grippers over CAN until Stop.
        # Tracked Mantis runs belong to data collection.
        _prepare_mantis_teleop(cfg)
        from ..teleop.mantis_grippers import run_grippers_only
        from ..utils.can_channels import require_mantis_channels

        left, right = require_mantis_channels(mantis_rig_channels(cfg))
        print(f"Mantis grippers only (no tracking): left={left} right={right}")
        await run_grippers_only(
            left,
            right,
            left_trigger_full_scale=cfg.mantis_left_trigger_full_scale,
            right_trigger_full_scale=cfg.mantis_right_trigger_full_scale,
        )
        return

    # What this session drives follows the CAN interfaces attached (and the
    # operator's arms / wheels / lift switches) — nothing is enabled by hand.
    arms, jelly_cfg = select_hardware(cfg)
    if not arms:
        assert jelly_cfg is not None  # select_hardware refuses "nothing"
        await _run_jelly_only(cfg, jelly_cfg)
        return

    if cfg.kinematics.robot_model is None:
        from ..settings import resolve_robot_model

        if cfg.sim:
            # The sim models the robot the settings describe (select_hardware
            # decided Jelly from the same model).
            cfg.kinematics.robot_model = resolve_robot_model(
                mount=cfg.kinematics.mount
            ).value
        else:
            # Enabling Jelly means this is the mobile Axol: its URDF (the body
            # the arms are kept clear of, and its joint limits) follows this
            # session's own Jelly decision, per-run --jelly.* switches
            # included.
            cfg.kinematics.robot_model = resolve_robot_model(
                jelly_enabled=jelly_cfg is not None, mount=cfg.kinematics.mount
            ).value
    # Which Jelly this is picks the mobile Axol's URDF, per-run --jelly.design
    # included.
    if cfg.kinematics.jelly_design is None:
        cfg.kinematics.jelly_design = cfg.jelly.design
    # And the wrist camera its parallel grippers carry.
    if cfg.kinematics.wrist_camera is None:
        cfg.kinematics.wrist_camera = cfg.axol.wrist_camera
    if cfg.kinematics.robot_model is not None:
        # The arms clip commands to the same version's joint limits the IK
        # solves against.
        cfg.axol.robot_model = cfg.kinematics.robot_model
    # Whether this robot has the motorized head, which its model follows. A
    # head that is there but can't run now (switched off, no power) is still
    # part of the model.
    from ..robot import head_presence
    from ..robot.head import head_for_session

    head = await asyncio.to_thread(head_for_session, cfg.head, sim=cfg.sim)
    has_head = head is not None or (
        not cfg.sim and await asyncio.to_thread(head_presence.attached)
    )
    held = head_presence.hold(has_head)
    try:
        # This robot's camera calibration: resolved once, here, and loaded by
        # every part of the session (IK, the page's planner, the 3D scene).
        calibrated_model = _resolve_calibrated_model(cfg)
        try:
            await _run_arms(cfg, jelly_cfg, head)
        finally:
            _release_calibrated_model(cfg, calibrated_model)
    finally:
        head_presence.release(held)


def _resolve_calibrated_model(cfg: TeleopCmdConfig) -> Any | None:
    """Put this session's calibrated model in ``cfg.kinematics.model_urdf``.

    Returns the model, or None when the config already names a URDF (or the
    robot model is unknown), which is then used as it is.
    """
    from ..kinematics import calibrated

    bundled = _bundled_urdf(cfg)
    if bundled is None or cfg.kinematics.model_urdf:
        return None
    model = calibrated.start_session(
        bundled,
        enabled=cfg.kinematics.use_calibration,
        sim=cfg.sim,
        camera_serials=calibrated.camera_frame_serials(cfg.cameras),
    )
    cfg.kinematics.model_urdf = model.urdf
    return model


def _release_calibrated_model(cfg: TeleopCmdConfig, model: Any | None) -> None:
    if model is None:
        return
    from ..kinematics import calibrated

    calibrated.end_session(model)
    cfg.kinematics.model_urdf = None


async def _run_arms(
    cfg: TeleopCmdConfig, jelly_cfg: "JellyConfig | None", head: Any | None = None
) -> None:
    """Run a session that drives the arms (with Jelly and the motorized
    ``head``, when attached)."""
    from ..robot import Axol, Sim
    from ..teleop import VRTeleop

    if cfg.sim:
        robot = Sim(
            robot_model=cfg.kinematics.robot_model,
            mount=cfg.kinematics.mount,
            gripper=cfg.axol.gripper,
            jelly=cfg.kinematics.jelly_design,
        )
    else:
        # The Rust realtime core is the sole hardware control backend. Python
        # owns VR/IK/model math and streams targets; Rust owns both CAN buses.
        robot = Axol(
            config=cfg.axol,
            left_channel=cfg.left_channel,
            right_channel=cfg.right_channel,
            max_vel=cfg.teleop.teleop_max_vel,
            max_accel=cfg.teleop.teleop_max_accel,
            record=cfg.teleop.record,
        )
    # A robot with Jelly attached gets the base + lift driven by the Teleop
    # page and the headset thumbsticks; VRTeleop owns Jelly's lifecycle. The
    # sim's mobile Axol drives a simulated Jelly.
    jelly = None
    snap = 0.0
    if jelly_cfg is not None:
        jelly, snap = _open_jelly(cfg, jelly_cfg)
    arbiter = _make_arbiter(cfg, jelly, snap, has_arms=True)
    teleop = VRTeleop(
        robot,
        config=cfg.teleop,
        kinematics_config=cfg.kinematics,
        vr_server_config=cfg.vr_server,
        jelly=jelly,
        arbiter=arbiter,
        head=head,
    )
    _install_vr_routes(teleop.vr_server)
    progress.plan(
        ["headset", "arms"]
        + (["jelly"] if jelly is not None else [])
        + (["head"] if head is not None else [])
        + ["ik"]
        + (["cameras"] if cfg.cameras else [])
    )
    if cfg.cameras:
        # The VR server accepts headsets long before the cameras finish
        # opening (IK compile + relay bring-up can take minutes). Declare
        # video as expected so an early headset request waits for the offer
        # instead of being told there is no video — which would silently hide
        # the camera screens until the operator re-enters VR.
        teleop.set_video_expected(True)
    from ..scene import feed

    # The relay's depth cameras feed the Teleop page's 3D scene.
    owner = object()
    try:
        if cfg.sim:
            _start_sim_scene(cfg, arbiter, owner)
        await _run_teleop(cfg, teleop, jelly, arbiter, owner)
    finally:
        if cfg.sim:
            _stop_sim_scene(owner, arbiter)
        feed.clear(owner)
        feed.clear_history()


async def _run_teleop(
    cfg: TeleopCmdConfig,
    teleop: "VRTeleop",
    jelly: Any | None,
    arbiter: "TeleopArbiter",
    owner: object,
) -> None:
    """Bring the session up, stream the cameras, and run until stopped."""
    from ..scene import feed

    async with teleop:
        # While the cameras open: the control loop hasn't begun yet.
        arbiter.controller.start_planner()
        # Prefer the out-of-process relay (gst-native cameras + WebRTC in
        # a subprocess, isolated from the control loops); fall back to
        # in-process sources when it isn't applicable.
        if cfg.cameras:
            progress.step("cameras")
        stereo_set = await asyncio.to_thread(_stereo_serials_for, cfg)
        relay = await asyncio.to_thread(
            functools.partial(_start_video_relay, cfg, stereo_set, depth=True)
        )
        cameras: list[tuple[str, Any]] = []
        if relay is not None:
            teleop.set_video_manager(relay)
            _logger.info(
                "teleop: streaming cameras (isolated process): %s",
                ", ".join(relay.sources),
            )
            depth = getattr(relay, "depth_sources", None)
            if depth:
                feed.set_depth_sources(owner, _with_urdf(depth, _session_urdf(cfg)))
                _logger.info(
                    "teleop: 3D scene from %s",
                    ", ".join(f"{d.slot} ({d.model_name})" for d in depth),
                )
            _follow_relay(relay, owner, _session_urdf(cfg))
        else:
            cameras = await asyncio.to_thread(_connect_zed_cameras, cfg, stereo_set)
            _register_zed_video(teleop, cameras)
            if not cameras:
                # Camera setup concluded with nothing to stream: release any
                # headsets parked on webrtc-pending with an honest
                # unavailable instead of leaving them connecting forever.
                teleop.set_video_sources(None)
        imu_src = _wire_jelly_imu(cfg, jelly)
        try:
            async with arbiter.running():
                await teleop.run()
        finally:
            if imu_src is not None:
                await asyncio.to_thread(imu_src.close)
            if relay is not None:
                # Stop the scene reading the relay's depth before it goes, and
                # keep a relay restart from bringing it back.
                relay.on_camera_states = None
                relay.on_depth_sources = None
                feed.clear(owner)
                await asyncio.to_thread(relay.shutdown)
            for _name, cam in cameras:
                try:
                    cam.disconnect()
                except Exception:  # noqa: BLE001 - best-effort cleanup
                    pass
