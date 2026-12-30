"""
axol collect-data

Record teleoperation episodes with the Axol robot and its local ZED cameras.
Episode boundaries are driven by VR controller commands:
  - DATA_COLLECTION → RECORDING:              start collecting frames
  - RECORDING → DATA_COLLECTION:              stop; save episode (success)
  - RECORDING → DATA_COLLECTION + failure:    stop; save episode (failure)
  - RECORDING → DATA_COLLECTION + reset btn:  stop; discard episode (rerecord)

and/or, when launched from the web control panel (``axol serve``), by episode
commands pushed through :class:`_QueueCollectControl` (``POST
/api/op/episode``): ``start`` begins recording after a logged 3-second
countdown, ``s`` terminates + saves, ``r`` discards + re-records, ``q`` quits
the session. Both sources are live at once — either can start or end an
episode.

While saving, the VR headset is pushed into the SAVING state so recording
controls are blocked until save_episode() completes.

At save time each episode passes a data-quality gate (see
:func:`evaluate_episode_qa`): episodes with a mid-recording re-engage, too
many frozen-TCP/disengaged/untracked frames, or a stale Mantis trigger
heartbeat are discarded and re-recorded instead of silently saved
(``--qa_gate false`` disables the refusal, except for a tracking fault under the
strict Lighthouse policy; the QA summary is always logged).

After an episode ends the arms return to rest automatically, but *guarded*:
a torque-residual watchdog compares measured torque against the gravity
model while the move plays. Unexpected contact — a gripper still hooked on
the scene, or the operator grabbing an arm — trips the watchdog: the move
stops where it is and the arms drop into a limp gravity-compensation hold
so they can be hand-guided clear (the episode saves in the background
meanwhile). Pressing reset (X) then replans the collision-aware
return-to-rest from wherever the arms were left.

A fault never sends the arms home on its own. When a capture fault ends a
take (a camera with no frame for a second, a control loop that stopped
publishing state, a capture that failed to close), the take is discarded and
the arms go straight into that same limp hold until the operator presses
reset. An error that ends the whole session during a take leaves the motors
holding where the arms are instead of parking them.

Recording continues until Ctrl+C.

When run from the web control panel (``axol serve``), an injected
``_QueueCollectControl`` merges dashboard commands with the VR events each
control tick, so a session can be driven with the headset off: Start opens a
3 s countdown to recording (mirroring the in-headset one), and the Save /
Discard buttons end the episode with the same outcomes as the VR record and
reset+record presses. The control's ``snapshot()`` mirrors the headset HUD to
the panel — phase, episode number, saved count, a status line, and the buttons
valid right now — and the panel additionally shows the relay's camera streams
(it joins the VR WebSocket server as one more WebRTC client). A contact hold is
one of those phases: without it the panel sat on "Saving…" (no buttons) for as
long as the arms stayed limp, which reads as a stuck save, and a headset-off
session had no way out of the hold but Stop.

The teleop loop runs at ``--teleop_hz`` and publishes a timestamped
``(joint_obs, action)`` snapshot every tick. The dataset itself — frame
capture, row assembly, encoding, ``save_episode`` — is owned by a separate
recorder (see :mod:`almond_axol.recording.record_proc`): a subprocess when the video
relay is up (so the per-frame work never shares the GIL with the control loop),
or in-process as a fallback when there is no relay. Either way each recorded
frame is aligned to the joint sample by its shared ``perf_counter`` capture
timestamp.
"""

import asyncio
import logging
import math
import os
import queue
import signal
import socket
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lerobot.robots.config import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig

from .. import progress
from ..constants import PARK_TIMEOUT_S, PARK_ZERO_TIMEOUT_S, Joint
from ..lerobot.camera.configuration_zed import (
    ZED_RESOLUTION_DIMS,
    ZedCameraConfig,
    resolution_for_dims,
)
from ..lerobot.robot.config_axol import (
    AxolRobotConfig,
    require_bundled_ik_model,
    require_matching_ik_backend,
)
from ..lerobot.rollout import arms_reporting
from ..lerobot.teleop.config_vr import AxolVRTeleopConfig
from ..mantis.quality import EpisodeTrackingQuality, quality_ready
from ..recording import (
    DatasetRecorderProcess,
    InProcessRecorder,
    RecorderCaptureError,
    RecorderDatasetSaveError,
    default_vcodec,
    restore_dataset_ownership,
)
from ..robot.base import HardwareCleanupError, mark_hardware_cleanup_uncertain
from ..robot.control import ContactWatchdog
from ..robot.start_pose import StartPoseError, check_start_pose
from ..teleop.config import adopt_robot_gripper
from ..teleop.core import TCPPoseSnapshot
from ..teleop.recorder import resolve_prefix
from ..teleop.shutdown import (
    HELD_HINT,
    OUTCOME_MESSAGES,
    abort_on_sigint,
    park_held,
    register_arms_probe,
    take_stop_choice,
)
from ..teleop_activity import TeleopActivityMarker
from ..utils import affinity
from ..utils.control_loop import run_blocking_with_control_ticks
from ..utils.jetson_diag import TegraStatsDiag
from ..utils.logquiet import quiet_noisy_loggers
from ..utils.proc_diag import SystemDiag
from ..utils.stall_diag import (
    GcHold,
    StallWatchdog,
    freeze_startup_heap,
    install_gc_pause_logger,
    unfreeze_heap,
)
from .config import (
    DatasetResolution,
    LogLevel,
    MantisSource,
    McapVideoCodec,
    RecordingFormat,
    normalize_bool_flags,
    parse,
)

if TYPE_CHECKING:
    from ..lerobot.robot.robot_axol import AxolRobot

_logger = logging.getLogger(__name__)

# Longest MCAP keyframe interval, in frames (10 s at 60 fps). Each camera's
# video in an episode starts at its first keyframe, and a lost frame drops
# the rest of its interval, so a longer one would lose too much.
MAX_MCAP_KEYFRAME_INTERVAL = 600


def _apply_mantis_profile(cfg: "CollectDataConfig") -> None:
    """Rewrite the parsed config for Mantis collection (``--mantis``).

    Robot side: swap a plain :class:`AxolRobotConfig` for
    :class:`MantisRobotConfig` (handheld grippers on ``can_mantis_l/r``, virtual
    arms), carrying over every field the operator may have set and only
    replacing CAN channels still at the robot-arm defaults. Teleop side: force
    the Mantis mapping/faithfulness profile —

    - ``absolute_mode``: controllers map to world-anchored absolute targets
      (the engage squeeze is the start-pose alignment act);
    - ``ik_alpha = 1.0`` and effectively-unbounded trapezoid limits: those
      filters exist to protect a physical arm and only add lag between the
      recorded action and where the hand actually was — with no arm to
      protect, the recorded joints should follow the raw IK solution.

    Applied after parsing, so it overrides these specific teleop fields even if
    set on the CLI (a warning is logged); other teleop knobs (One Euro, rest
    poses, frequency) pass through untouched. Jelly (powered base + lift)
    control is always disabled: Mantis is a handheld rig, and a Jelly bus
    attached to the same host must not be opened or moved during collection.
    """
    from dataclasses import fields, replace

    from ..constants import CAN_LEFT, CAN_MANTIS_LEFT, CAN_MANTIS_RIGHT, CAN_RIGHT
    from ..lerobot.robot.config_mantis import MantisRobotConfig

    if isinstance(cfg.robot_config, AxolRobotConfig) and not isinstance(
        cfg.robot_config, MantisRobotConfig
    ):
        kwargs = {
            f.name: getattr(cfg.robot_config, f.name)
            for f in fields(cfg.robot_config)
            if f.init
        }
        # ``axol.has_gripper`` is a shared Axol setting and may be false for a
        # gripperless robot SKU. Mantis hardware always has two real grippers;
        # copy rather than mutate the inherited Axol config object, then force
        # the schema/hardware invariant for this run.
        kwargs["axol_config"] = replace(kwargs["axol_config"], has_gripper=True)
        if kwargs.get("left_channel") == CAN_LEFT:
            kwargs["left_channel"] = CAN_MANTIS_LEFT
        if kwargs.get("right_channel") == CAN_RIGHT:
            kwargs["right_channel"] = CAN_MANTIS_RIGHT
        # Keep the same head/wrist camera slots as Axol. Recording preparation
        # prunes unassigned placeholders for both hardware profiles.
        kwargs["cameras"] = dict(kwargs.get("cameras") or {})
        cfg.robot_config = MantisRobotConfig(**kwargs)

    if isinstance(cfg.robot_config, MantisRobotConfig):
        # Also normalize an explicitly supplied Mantis config. Its own
        # ``__post_init__`` rejects false, but keeping the assignment here makes
        # the collection invariant explicit before feature construction.
        cfg.robot_config.axol_config.has_gripper = True

    # Mantis datasets are Cartesian: state/action are absolute base-frame EE
    # poses (+ gripper), the same schema on-robot collection produces with
    # ``observe_cartesian`` — so rig and robot episodes mix in one dataset,
    # train with ``axol mantis.train``, and deploy with ``run-policy``. The
    # rig's virtual joints are IK artifacts and are not recorded.
    if not getattr(cfg.robot_config, "observe_cartesian", False):
        _logger.info("--mantis: forcing observe_cartesian (EE-pose dataset schema).")
    cfg.robot_config.observe_cartesian = True

    if isinstance(cfg.teleop_config, AxolVRTeleopConfig):
        from ..kinematics.config import apply_mantis_kinematics_profile
        from ..teleop.config import apply_mantis_teleop_profile

        if cfg.teleop_config.jelly.wheels or cfg.teleop_config.jelly.lift:
            _logger.info("--mantis: disabling Jelly (powered base + lift) control.")
            cfg.teleop_config.jelly.wheels = False
            cfg.teleop_config.jelly.lift = False
        cfg.teleop_config.has_gripper = True
        # Recording consumes calibrated tracker TCPs, so publishing them must
        # not wait for the virtual arm's IK solve.
        cfg.teleop_config.record_raw_tcp = True
        tc = cfg.teleop_config.vr_teleop_config
        if not tc.absolute_mode or tc.hold_to_engage or tc.ik_alpha != 1.0:
            _logger.info(
                "--mantis: forcing absolute_mode, hold_to_engage=false, "
                "ik_alpha=1.0, and transparent trapezoid limits on the "
                "teleop config."
            )
        apply_mantis_teleop_profile(
            tc,
            tracker_source=cfg.mantis_source,
        )
        cfg.teleop_config.vr_server_config.pose_source_kind = (
            "webxr" if cfg.mantis_source == "quest" else "tracker"
        )
        apply_mantis_kinematics_profile(cfg.teleop_config.kinematics_config)


def _prepare_mantis_collection(cfg: "CollectDataConfig") -> None:
    """Apply Mantis defaults and fail deterministic calibration preflight."""
    _apply_mantis_profile(cfg)
    _validate_mantis_calibration(cfg)


def _validate_mantis_calibration(cfg: "CollectDataConfig") -> None:
    """Reject transforms whose tracker identity/datum is not production-safe."""
    from ..mantis.calibration import (
        INVALID_TRANSFORM_ENTRY,
        MANTIS_TCP_TRANSFORM_FILE,
        design_transform_for,
        has_conflicting_transform_override,
        load_tcp_transforms,
        parse_quest_tracker_key,
        tracker_key_for_side,
        validate_tcp_transform,
    )

    vrt = cfg.teleop_config.vr_teleop_config
    # Do not trust presence alone here: this is the last deterministic gate
    # before hardware and recording start, and callers/tests may invoke it
    # without first applying the normal Mantis profile. In particular,
    # explicit Advanced/CLI values never pass through the JSON file loader.
    for side in ("left", "right"):
        attr = f"tcp_transform_{side}"
        transform = getattr(vrt, attr)
        if transform is None:
            continue
        try:
            setattr(vrt, attr, validate_tcp_transform(transform))
        except ValueError as exc:
            raise ValueError(
                f"Mantis {side} tracker→gripper TCP transform is invalid: {exc}"
            ) from exc

    # The bring-up escape hatch permits *missing* transforms, not malformed
    # transforms that could crash the worker or create invalid rotations.
    if cfg.mantis_allow_uncalibrated:
        return

    def quest_error() -> ValueError:
        return ValueError(
            "Mantis Quest production collection requires factory or measured "
            "left and right transforms under one profile-scoped "
            "`quest:<WebXR-profile>:grip` key. Bare `quest`, target-ray, "
            "missing, or conflicting datum metadata is unsafe because the "
            "controller-local frame differs. Quest 3 Touch Plus controllers "
            "(`quest:meta-quest-touch-plus:grip`) ship a factory transform; "
            "for other controllers add the constants to "
            f"{MANTIS_TCP_TRANSFORM_FILE}; the live WebXR profile is "
            "reported by the updated Quest client. Use "
            "--mantis_allow_uncalibrated true only for a bring-up capture "
            "that will not be used for training."
        )

    if cfg.mantis_source == "quest":
        datum = parse_quest_tracker_key(vrt.tracker_key or "")
        datum_ready = (
            datum is not None
            and datum[1] == "grip"
            and vrt.quest_controller_profile == datum[0]
            and vrt.quest_pose_space == datum[1]
        )
        if not datum_ready:
            raise quest_error()

    # A valid seven-float value is not sufficient provenance for production:
    # an Advanced/CLI value can survive a source or tracker swap. Re-resolve
    # the authoritative measured/factory value for each active tracker and
    # require the final value sent to IK to match it. This also keeps the
    # server's readiness gate and the last CLI preflight equivalent.
    entry_statuses: dict[tuple[str, str], str] = {}
    document_errors: list[str] = []
    saved = load_tcp_transforms(
        entry_statuses=entry_statuses,
        document_errors=document_errors,
    )
    missing: list[tuple[str, str]] = []
    mismatched: list[tuple[str, str]] = []
    for side in ("left", "right"):
        if cfg.mantis_source == "quest":
            key = vrt.tracker_key or "quest"
        else:
            # Hardware trackers are independently bound. Do not reuse the
            # singular config.tracker_key override for both sides here; doing
            # so would let one device identity authorize the other rig.
            key, _ = tracker_key_for_side(side, source=cfg.mantis_source)

        entries = saved.get(side, {})
        # Saved hardware measurements must name the bound device. A bare
        # family key has unknown provenance; only a factory design constant is
        # allowed to cover a whole hardware family.
        device_scoped = cfg.mantis_source == "quest" or bool(key.partition(":")[2])
        authoritative = entries.get(key) if device_scoped else None
        blocked_override = (
            bool(document_errors)
            or entry_statuses.get((side, key)) == INVALID_TRANSFORM_ENTRY
            or has_conflicting_transform_override(
                side,
                key,
                saved,
                entry_statuses,
            )
        )
        if authoritative is None and not blocked_override:
            authoritative = design_transform_for(side, key)
        if authoritative is None:
            missing.append((side, key))
            continue
        authoritative = validate_tcp_transform(authoritative)
        actual = getattr(vrt, f"tcp_transform_{side}")
        if actual is None:
            missing.append((side, key))
            continue
        position_matches = all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
            for a, b in zip(actual[:3], authoritative[:3], strict=True)
        )
        # Unit quaternions q and -q encode the same rotation.
        quat_dot = sum(
            a * b for a, b in zip(actual[3:], authoritative[3:], strict=True)
        )
        orientation_matches = math.isclose(
            abs(quat_dot), 1.0, rel_tol=1e-9, abs_tol=1e-9
        )
        if not position_matches or not orientation_matches:
            mismatched.append((side, key))

    if cfg.mantis_source == "quest" and (missing or mismatched):
        raise quest_error()
    if missing:
        details = ", ".join(f"{side} ({key})" for side, key in missing)
        raise ValueError(
            f"Mantis {cfg.mantis_source} collection has no verified "
            f"tracker→gripper TCP transform for {details}. Add measured "
            "constants keyed to each bound tracker in "
            f"{MANTIS_TCP_TRANSFORM_FILE}, or use "
            "--mantis_allow_uncalibrated true only for a calibration/bring-up "
            "capture that will not be used for training."
        )
    if mismatched:
        details = ", ".join(f"{side} ({key})" for side, key in mismatched)
        raise ValueError(
            "Mantis production collection refused an unproven transform "
            f"override for {details}. Remove the stale Advanced/CLI value or "
            "make it exactly match the active tracker entry in "
            f"{MANTIS_TCP_TRANSFORM_FILE}."
        )


def _mantis_tcp_transform_provenance(cfg: "CollectDataConfig") -> dict[str, object]:
    """The ``meta/axol.json`` record of this run's tracker→gripper transforms."""
    from ..mantis.calibration import tcp_transform_provenance

    vrt = cfg.teleop_config.vr_teleop_config
    return tcp_transform_provenance(
        vrt.tcp_transform_left,
        vrt.tcp_transform_right,
        source=cfg.mantis_source,
    )


def _reach_soft_start_m(cfg: "CollectDataConfig") -> float:
    """Shoulder-to-TCP distance past which the IK reach clamp engages."""
    return float(cfg.teleop_config.kinematics_config.reach_soft_start)


def _require_mantis_resume_transform(
    dataset_root: Path, cfg: "CollectDataConfig"
) -> None:
    """Refuse to append to a Mantis dataset recorded with retired constants.

    The recorded EE poses of every row pass through the tracker→gripper
    transform, so appending episodes mapped through a different rotation
    would mix two incompatible pose conventions in one dataset — and the
    row-level data carries nothing that could tell them apart afterwards.
    Datasets predating the ``mantis_tcp_transform`` marker field were recorded
    with the Rx(+90°) Vive rotation; ``axol migrate-dataset
    --mantis-tcp-rotation`` repairs the rotation (and stamps the field).
    Factory Vive datasets from axol 0.2.5–0.2.16 carry the retired
    92 mm-forward translation and stay refused under the current constants.
    """
    from ..mantis.calibration import (
        LEGACY_DESIGN_TCP_TRANSFORM_ID,
        MEASURED_TCP_TRANSFORM_ID,
        UNCALIBRATED_TCP_TRANSFORM_ID,
        same_tcp_transform,
    )
    from ..recording.cartesian_frame import (
        MANTIS_TCP_TRANSFORM_KEY,
        read_cartesian_frame_marker,
    )

    marker = read_cartesian_frame_marker(dataset_root)
    if marker is None:
        # Pre-v0.1.32 or joint-space; the schema check elsewhere decides.
        return
    recorded = marker.get(MANTIS_TCP_TRANSFORM_KEY)
    current = _mantis_tcp_transform_provenance(cfg)
    if recorded is None and cfg.mantis_source == "quest":
        # Quest had no factory constant before the marker existed, so the old
        # rows used a per-unit measurement this run cannot check against.
        _logger.warning(
            "Resuming a Mantis Quest dataset (%s) recorded before axol stamped "
            "its tracker→gripper transforms into meta/axol.json; make sure the "
            "measured Quest transforms are the ones the earlier episodes used.",
            dataset_root,
        )
        return
    if recorded is None:
        raise ValueError(
            f"Cannot resume the Mantis dataset at {dataset_root}: it was recorded "
            "by axol <= 0.2.4 with the retired Rx(+90°) Vive tracker→gripper "
            "rotation, and this run would append poses mapped through the "
            "corrected Ry(180°) constant. Repair it first with "
            "`axol migrate-dataset --repo_id <id> --mantis-tcp-rotation` "
            "(add --swap-sides if the left/right trackers were bound to the "
            "opposite rigs), or record to a new repo_id."
        )
    if not isinstance(recorded, dict):
        raise ValueError(
            f"Cannot resume the Mantis dataset at {dataset_root}: its "
            f"meta/axol.json {MANTIS_TCP_TRANSFORM_KEY} field is malformed."
        )
    recorded_id = recorded.get("id")
    current_id = current["id"]
    if UNCALIBRATED_TCP_TRANSFORM_ID in (recorded_id, current_id):
        # Bring-up captures are explicitly not training data; nothing to protect.
        return
    if recorded_id == current_id != MEASURED_TCP_TRANSFORM_ID:
        # Factory ids are versioned per constant: equal ids, equal transforms.
        return
    if MEASURED_TCP_TRANSFORM_ID in (recorded_id, current_id):
        # Compare as rigid transforms (q and -q are the same rotation), the
        # same equality tcp_transform_provenance uses to classify a transform
        # as factory vs measured, so a re-saved override cannot fail resume.
        if all(
            same_tcp_transform(recorded.get(side), current[side])
            for side in ("left", "right")
        ):
            return
    if recorded_id == LEGACY_DESIGN_TCP_TRANSFORM_ID:
        raise ValueError(
            f"Cannot resume the Mantis dataset at {dataset_root}: it was recorded "
            "with the axol 0.2.5–0.2.16 factory Vive tracker→gripper transform, "
            "whose translation put the tracker 92 mm in front of the gripper "
            "instead of 47 mm behind it. This run resolved "
            f"{current['id']!r}, and appending would mix two pose conventions "
            "in one dataset. Record to a new repo_id."
        )
    raise ValueError(
        f"Cannot resume the Mantis dataset at {dataset_root}: it was recorded "
        f"with tracker→gripper transforms {recorded_id!r} but this run resolved "
        f"{current['id']!r} (left={current['left']}, right={current['right']}). "
        "Appending would mix two pose conventions in one dataset. Use the "
        "dataset's transforms, migrate it, or record to a new repo_id."
    )


def _prepare_recording_cameras(cfg: "CollectDataConfig") -> None:
    """Prune placeholders and require a real dataset camera, without I/O."""
    if not isinstance(cfg.robot_config, AxolRobotConfig):
        return
    cfg.robot_config.select_assigned_cameras(minimum=1)
    if not cfg.robot_config.observation_cameras():
        raise ValueError(
            "collect-data has no camera with recording enabled — every "
            "assigned camera is set to stream-only (or recording is turned "
            "off). Enable recording for at least one camera in the Cameras "
            "dialog (or set its record_resolution / eyes)."
        )


def _default_robot_config() -> AxolRobotConfig:
    """Default Axol robot config for data collection: local ZED cameras.

    All three slots (overhead, left_arm, right_arm) are seeded with the
    unassigned sentinel serial ``0`` so each stays reachable as a dotted
    ``--robot_config.cameras.<slot>.serial`` override (or control-panel field),
    but only the slots you assign a serial to are recorded — the rest are
    pruned by ``AxolRobotConfig.select_assigned_cameras`` (at least one must be
    assigned). draccus takes dict fields as one inline YAML/JSON value, so
    assign serials with e.g. ``--robot_config.cameras "{overhead: {serial:
    41234567}}"``. Other fields are overridable too, e.g.
    ``--robot_config.axol_config.left.elbow.kp 60``.
    """
    return AxolRobotConfig(
        cameras={
            "overhead": ZedCameraConfig(serial=0),
            "left_arm": ZedCameraConfig(serial=0),
            "right_arm": ZedCameraConfig(serial=0),
        },
    )


def _register_camera_video(robot: "AxolRobot", teleop: Any) -> None:
    """Register the ZED cameras as WebRTC video sources for the headset.

    Relays every camera the robot exposes (overhead — or ``overhead_left`` /
    ``overhead_right`` when stereo — plus both wrist cameras) so the headset can
    show them. Each camera is registered bare and the relay picks the right
    WebRTC track per source (see :func:`almond_axol.video.video._track_for_source`):
    a gst camera/eye already produces GPU-encoded H.264 access units (its
    ``subscribe()`` feeds a pre-encoded track — the same grab/encode serves the
    dataset), while an SDK camera samples its newest frame on the fixed 30 fps
    headset clock. These reads are non-consuming, so the independently paced
    dataset capture pipeline is never blocked.
    """
    if not robot.cameras:
        return

    try:
        teleop.set_video_sources(dict(robot.cameras))
    except Exception as exc:
        _logger.warning("failed to enable camera video: %s", exc)


def check_resume_consistency(dataset_root: "Path") -> None:
    """Make sure a resumed dataset didn't lose episodes to a killed recorder.

    A recorder subprocess killed before flushing (its "recorder subprocess
    exited … before shutdown" error is in that session's log) loses the
    episodes still buffered in its parquet writer, while ``info.json``'s
    ``total_episodes`` — already bumped per save — survives. Resuming such a
    dataset as-is would number the next episode past the lost ones, leaving a
    permanent index gap. That gap is poison downstream: LeRobot's episode
    metadata lookups are positional (``meta.episodes[i]`` is a row position,
    not a key), so on a gapped dataset every episode after the gap silently
    resolves to a *different* episode's video span.

    Since the lost episodes' frames are unrecoverable anyway, the torn tail
    is repaired in place: the dataset is truncated back to the longest
    verified contiguous prefix of episodes and its totals rewritten to match
    (see :mod:`almond_axol.recording.repair`), so the session resumes cleanly
    right after the last intact episode. Raises only when not a single
    complete episode survives.
    """
    from ..recording.repair import ensure_resume_consistency

    ensure_resume_consistency(dataset_root)


def _existing_dataset_resolution(dataset_root: "Path") -> str | None:
    """Resolution name of an existing dataset's recorded images, or ``None``.

    On resume the dataset's image feature shape is fixed (baked into
    ``meta/info.json`` when the dataset was created), so the relay must deliver
    frames at that resolution — a differently-sized frame fails LeRobot's
    ``validate_frame`` and kills the capture thread mid-episode. The caller reads
    this to pin the relay to the existing resolution. Returns ``None`` if the
    file/shape can't be read or doesn't map to a known ZED resolution.
    """
    import json

    try:
        data = json.loads((dataset_root / "meta" / "info.json").read_text())
        features = data.get("features", {})
    except (OSError, ValueError):
        return None
    for key, spec in features.items():
        if not key.startswith("observation.images."):
            continue
        shape = spec.get("shape")
        if not shape or len(shape) != 3:
            continue
        dims = [int(x) for x in shape]
        # Stored as HWC ((H, W, 3)); tolerate a leading channel dim (CHW) too.
        h, w = (dims[1], dims[2]) if dims[0] == 3 else (dims[0], dims[1])
        try:
            return resolution_for_dims(w, h)
        except ValueError:
            return None
    return None


def _start_video_relay(
    cfg: "CollectDataConfig",
    dataset_resolution: str,
    raw_transport: str | None = None,
    policy_fps: int | None = None,
    dataset_codec: str | None = None,
    record_imu: bool = False,
    dataset_keyframe_interval: int = 1,
) -> Any | None:
    """Start the out-of-process video relay for data collection.

    The relay subprocess opens the ZED cameras on the GPU-resident gst pipeline,
    streams the headset view over WebRTC (aiortc), **and** publishes each
    camera's dataset feed through shared memory (PTS-preserving encoded H.264 on
    the primary path, raw RGB on the fallback; see
    :mod:`almond_axol.video.shm_frames`). This keeps the control process off the
    camera grab/encode/RTP path entirely, so the teleop and IK loops stay as fast
    as ``axol teleop`` — even while recording.

    ``dataset_resolution`` is the effective downscale target for the dataset (raw)
    branch — the configured value for a fresh dataset, or the existing dataset's
    resolution when resuming (the caller resolves this; see _run).

    ``raw_transport`` optionally forces the relay's raw-branch transport for
    every camera (see :class:`~almond_axol.video.video_proc.VideoRelayProcess`):
    ``collect-dagger`` passes ``"gstshm+pyshm"`` so the raw frames are readable
    by the control process (policy observations) from a ring beside the
    relay-encoded dataset branch the recorder subprocess muxes; ``"pyshm"``
    puts the recorder on the ring too (it re-encodes). ``None`` keeps the
    relay's default (gst shm where available). ``policy_fps`` decimates that
    control-process ring (``gstshm+pyshm`` only): the policy reads an
    observation a few times a second and the control loop re-serves the
    newest frame set between ring frames, so a capture-rate ring only spent
    a third VIC pass per camera plus a 60 Hz RGB copy per source on frames
    nobody looked at — on the Orin, the core the dataset encode branch was
    short of (see ``gst_zed._policy_rate_limit``). ``None``/``0`` keeps the
    ring at capture rate.

    ``dataset_codec`` picks the recording encoder: ``None`` keeps the relay's
    H.264 (LeRobot datasets); MCAP recording passes its chosen codec.
    ``dataset_keyframe_interval`` is how many frames apart that encoder's
    keyframes are: 1 (every frame, which LeRobot and calibration need) unless
    MCAP recording passes its **MCAP keyframe interval**.
    ``record_imu`` (MCAP) asks each stereo camera to send its IMU samples to a
    socket the recorder reads (see :mod:`almond_axol.recording.mcap.imu`).

    Returns the :class:`VideoRelayProcess`, or ``None`` when it can't be used
    (no cameras or aiortc unavailable), in which case the caller uses the
    in-process camera path. The caller must still verify the relay exported raw
    frames for every observation camera before relying on it.
    """
    cameras = getattr(cfg.robot_config, "cameras", {})
    if not cameras:
        return None
    try:
        from ..video.video import webrtc_available
        from ..video.video_proc import VideoRelayProcess
    except Exception as exc:  # noqa: BLE001 - aiortc / gst module missing
        _logger.debug("video relay unavailable: %s", exc)
        return None
    if not webrtc_available():
        return None

    specs: dict[str, dict[str, Any]] = {}
    for name, camcfg in cameras.items():
        # Each camera opts into either branch: ``stream`` (headset) and ``record``
        # (dataset). A camera in neither is dropped — never opened by the relay.
        wants_record = bool(getattr(camcfg, "record", True))
        wants_stream = bool(getattr(camcfg, "stream", True))
        if not (wants_record or wants_stream):
            continue
        serial = int(camcfg.serial)
        spec: dict[str, Any] = {
            "serial": serial,
            # Physical capture and dataset output are independent. The camera
            # may stay at 60 Hz for low-latency policy/raw access while the
            # encoded recorder branch decimates to cfg.fps. Headset streaming
            # is fixed separately at 30 fps.
            "fps": camcfg.fps or 60,
            "dataset_fps": cfg.fps,
            "record": wants_record,
            "stream": wants_stream,
        }
        res = camcfg.resolution_name() if hasattr(camcfg, "resolution_name") else None
        if res:
            spec["resolution"] = res
        # Downscale targets, each clamped to the capture in the relay: the
        # dataset (raw) branch, and the headset branch when it streams smaller.
        spec["dataset_resolution"] = dataset_resolution
        stream_resolution = getattr(cfg, "stream_resolution", None)
        if stream_resolution:
            spec["stream_resolution"] = stream_resolution
        if raw_transport is not None:
            spec["raw_transport"] = raw_transport
        if policy_fps:
            spec["policy_fps"] = int(policy_fps)
        if dataset_codec:
            spec["dataset_codec"] = dataset_codec
        if dataset_keyframe_interval > 1:
            spec["dataset_keyframe_interval"] = int(dataset_keyframe_interval)
        # The recorded eyes (``eyes``) must match observation_cameras() so the
        # relay's raw branch exports exactly the keys the recorder expects; the
        # streamed eyes (``stream_eyes``) drive the headset feed independently, so
        # the operator can e.g. stream both eyes for depth while recording only
        # one. Physically-stereo cameras are already flagged stereo on the config
        # (see AxolRobotConfig.apply_detected_stereo, applied in _run before this).
        # For each branch: ``"both"`` records/streams both eyes suffixed
        # (overhead_left / overhead_right); a single eye is cropped and exported
        # under the plain name, so it costs and reads like a mono camera.
        if bool(getattr(camcfg, "stereo", False)):
            record_eyes = getattr(camcfg, "eyes", "both")
            stream_eyes = (
                camcfg.streaming_eyes()
                if hasattr(camcfg, "streaming_eyes")
                else getattr(camcfg, "stream_eyes", None) or record_eyes
            )
            spec["stereo"] = True
            spec["record_eyes"] = (
                ["left", "right"] if record_eyes == "both" else [record_eyes]
            )
            spec["record_suffix"] = record_eyes == "both"
            spec["stream_eyes"] = (
                ["left", "right"] if stream_eyes == "both" else [stream_eyes]
            )
            spec["stream_suffix"] = stream_eyes == "both"
            # Both streamed eyes ship packed side-by-side in one track
            # ({name}_sbs — one decoder session on the headset); the per-eye
            # keys remain as the SDK fallback, which can't pack. Recording
            # (record_eyes) is per-eye regardless.
            spec["stream_sbs"] = stream_eyes == "both"
            if record_imu and wants_record:
                spec["imu_socket"] = os.path.join(
                    tempfile.gettempdir(), f"axol-imu-{os.getpid()}-{serial}.sock"
                )
        else:
            spec["stereo"] = False
        specs[name] = spec

    relay = VideoRelayProcess(specs, want_raw=True)
    # Keep the relay if it can serve *either* branch: raw frames for the dataset
    # (the primary purpose for collect-data) or encoded streams for the headset.
    # A record-only setup (streaming disabled for every camera) has no encoded
    # sources but still needs the relay's raw export, so don't discard it just
    # because nothing streams — otherwise we fall back to the in-process path and
    # open every camera a second time.
    if not (relay.has_sources or relay.raw_cameras):
        relay.shutdown()
        return None
    return relay


def mcap_setup_problem(
    cfg: "CollectDataConfig", *, dataset_root: Path, dataset_resolution: str
) -> str | None:
    """Why an MCAP session can't record what it was asked to, or ``None``.

    Pure config and file checks, run before any hardware opens.
    """
    if cfg.mantis:
        return (
            "MCAP recording works with Axol only. Set Recording format to lerobot "
            "to record with Mantis."
        )
    if (dataset_root / "meta" / "info.json").exists():
        return (
            f"{dataset_root} holds a LeRobot dataset. Choose another dataset "
            "name for MCAP recording."
        )
    from ..recording.mcap.custom_metadata import parse_episode_metadata
    from ..recording.mcap.topics import parse_frame_names, parse_topic_names

    try:
        parse_topic_names(getattr(cfg, "mcap_topics", ""))
        parse_frame_names(getattr(cfg, "mcap_frames", ""))
        parse_episode_metadata(getattr(cfg, "episode_metadata", ""))
    except ValueError as exc:
        return str(exc)
    keyframes = getattr(cfg, "mcap_keyframe_interval", 1)
    if (
        isinstance(keyframes, bool)
        or not isinstance(keyframes, int)
        or not 1 <= keyframes <= MAX_MCAP_KEYFRAME_INTERVAL
    ):
        return (
            f"MCAP keyframe interval must be a whole number from 1 to "
            f"{MAX_MCAP_KEYFRAME_INTERVAL}, not {keyframes}. Change it under "
            "Settings, then Recording."
        )
    rec_w, rec_h = ZED_RESOLUTION_DIMS[dataset_resolution]
    for name, camcfg in getattr(cfg.robot_config, "cameras", {}).items():
        if not bool(getattr(camcfg, "record", True)):
            continue
        capture = (
            camcfg.resolution_name() if hasattr(camcfg, "resolution_name") else None
        )
        if capture is None:
            continue  # the relay opens it at full resolution
        cap_w, cap_h = ZED_RESOLUTION_DIMS[capture]
        if cap_w < rec_w or cap_h < rec_h:
            return (
                f"The {name} camera captures at {capture}, smaller than the "
                f"Recording resolution ({dataset_resolution}). Capture at "
                f"{dataset_resolution} or more, or lower Recording resolution."
            )
    return None


def _hardware_record(
    robot_serial: str, axol: Any, jelly: Any, gripper: str
) -> dict[str, Any]:
    """Each part's hardware ID and firmware, as read at bring-up (see
    :mod:`almond_axol.robot.hardware_ids`). Never raises."""
    from ..constants import CAN_LEFT, CAN_RIGHT
    from ..hub.firmware import format_version, hubs_for_channels
    from ..robot import hardware_ids

    try:
        hubs = hubs_for_channels([CAN_LEFT, CAN_RIGHT])
        hub_firmware = format_version(hubs[0].version) if hubs else ""
    except Exception:  # noqa: BLE001 - informational
        hub_firmware = ""
    arms = getattr(axol, "hardware_ids", None)
    jelly_ids = getattr(jelly, "hardware_ids", None) if jelly is not None else None
    jelly_ids = jelly_ids if isinstance(jelly_ids, dict) else {}
    doc = hardware_ids.document(
        robot_serial=robot_serial,
        hub_firmware=hub_firmware,
        arms=arms if isinstance(arms, dict) else {},
        jelly=jelly_ids.get("base"),
        lift=jelly_ids.get("lift"),
    )
    for side in ("left", "right"):
        if f"{side}_gripper" in doc:
            doc[f"{side}_gripper"]["type"] = gripper
    for problem in hardware_ids.duplicate_ids(doc):
        _logger.warning(
            "Two motors on this robot gave the same hardware ID: %s", problem
        )
    return doc


def _start_mcap_recorder(
    cfg: "CollectDataConfig",
    robot: Any,
    teleop: Any,
    relay: Any,
    expected: set[str],
    dataset_root: Path,
    teleop_hz: int,
    *,
    share_ik_core: bool = False,
) -> Any:
    """Spawn the MCAP recorder and feed it the Rust core's 240 Hz joint states.

    ``share_ik_core``: the relay also runs the policy ring, so the recorder
    keeps the idle IK core (see :func:`affinity.pin_background_and_ik`).
    """
    from ..camera_calibration.file import DEFAULT_PATH as CALIBRATION_PATH
    from ..constants import camera_urdf_path
    from ..recording.mcap.custom_metadata import parse_episode_metadata
    from ..recording.mcap.mounts import read_calibration
    from ..recording.mcap.recorder import McapRecorderProcess
    from ..recording.mcap.topics import parse_frame_names, parse_topic_names
    from ..robot.identity import hub_serial
    from ..robot.jelly import WHEEL_SIGNS, drive_settings
    from ..settings import resolve_gripper, resolve_jelly_design, resolve_robot_model
    from ..zed.calibration import SETTINGS_DIR

    axol = getattr(robot, "axol", None)
    if not callable(getattr(axol, "add_state_listener", None)):
        raise RuntimeError(
            "MCAP recording needs the realtime core's joint feedback, which this "
            "robot connection doesn't provide."
        )
    kin = getattr(cfg.teleop_config, "kinematics_config", None)
    vrt = getattr(cfg.teleop_config, "vr_teleop_config", None)
    jelly = teleop.jelly
    model = resolve_robot_model(
        getattr(kin, "robot_model", None),
        jelly_enabled=jelly is not None,
        mount=getattr(kin, "mount", None),
    )
    axol_cfg = cfg.robot_config.axol_config
    gripper = resolve_gripper(axol_cfg.gripper)
    try:
        from importlib.metadata import version

        software_version = version("almond-axol")
    except Exception:  # noqa: BLE001 - informational
        software_version = ""
    robot_serial = hub_serial() or ""
    hardware = _hardware_record(robot_serial, axol, jelly, gripper)
    allow_failed = bool(cfg.allow_failed_camera_calibration)
    calibration, problem = read_calibration(
        CALIBRATION_PATH, robot_serial or None, allow_failed
    )
    if calibration is None:
        _logger.warning(
            "Camera calibration not used: %s. Episodes record the camera positions "
            "from CAD. Run `axol calibration.cameras` to calibrate.",
            problem,
        )
    else:
        _logger.info(
            "Camera calibration %s from %s.",
            calibration.calibration_id,
            calibration.calibrated_at or "an unknown date",
        )
    recorder = McapRecorderProcess(
        raw_meta={src: m for src, m in relay.raw_meta.items() if src in expected},
        config={
            "dataset_root": str(dataset_root),
            "motorized_head": getattr(teleop, "head", None) is not None,
            "urdf_path": str(
                camera_urdf_path(
                    model,
                    gripper=gripper,
                    jelly=resolve_jelly_design(),
                    wrist_camera=axol_cfg.wrist_camera,
                )
            ),
            "calibration_dir": str(SETTINGS_DIR),
            "has_gripper": bool(axol_cfg.has_gripper),
            "jelly_wheels": bool(jelly is not None and jelly.has_wheels),
            "jelly_lift": bool(jelly is not None and jelly.has_lift),
            "wheel_signs": dict(WHEEL_SIGNS),
            "jelly_drive": drive_settings(jelly.config) if jelly is not None else {},
            "topic_names": parse_topic_names(cfg.mcap_topics),
            "frame_names": parse_frame_names(cfg.mcap_frames),
            "operator": cfg.operator,
            "episode_metadata": parse_episode_metadata(cfg.episode_metadata),
            "camera_calibration_path": str(CALIBRATION_PATH),
            "allow_failed_calibration": allow_failed,
            "robot_serial": robot_serial,
            "robot_model": model.value,
            "gripper": gripper,
            "hardware": hardware,
            "software_version": software_version,
            "teleop_hz": teleop_hz,
            "arm_disengage_timeout_s": getattr(vrt, "disengage_timeout", ""),
            "arm_holdover_s": getattr(axol, "holdover_s", ""),
            "log_level": cfg.log_level,
            "share_ik_core": share_ik_core,
        },
    )
    axol.add_state_listener(recorder.publish_joint_state)
    return recorder


@dataclass
class CollectDataConfig:
    """Config for ``axol collect-data``.

    ``robot_config`` and ``teleop_config`` are the full lerobot subsystem
    configs (cameras, per-joint gains, IK, VR server); nest into
    them from the CLI (e.g. ``--robot_config.axol_config.left_stiffness
    0.8``) or supply a whole-config file with ``--config_path``.

    ``--mantis true`` records with the Mantis instead of the robot:
    grippers on ``can_mantis_l/r``, head and wrist cameras, absolute
    (world-anchored) pose mapping, dataset rows stamped with the VR pose
    capture time, and the Cartesian EE-pose schema (state/action are absolute
    base-frame poses from the tracker, same schema as on-robot
    ``observe_cartesian`` collection). See :func:`_apply_mantis_profile`.
    """

    repo_id: str
    task: str
    robot_config: RobotConfig = field(default_factory=_default_robot_config)
    teleop_config: TeleoperatorConfig = field(default_factory=AxolVRTeleopConfig)
    # Record with the Mantis handheld rig instead of the robot: its grippers
    # on can_mantis_l/r, head and wrist cameras, absolute pose mapping, and the
    # Cartesian EE-pose dataset schema. The Axol arms are not involved.
    mantis: bool = False
    # Normalized trigger position at full squeeze, calibrated per handheld rig.
    mantis_left_trigger_full_scale: float = 1.0
    mantis_right_trigger_full_scale: float = 1.0
    mantis_source: MantisSource = "lighthouse"
    """Pose source for Mantis mode. Direct Mantis runs inherit the host's
    Settings → Mantis choice when saved; otherwise Lighthouse is the default.
    A config file or explicit CLI value wins. Quest connects through WebXR;
    Lighthouse starts the local tracker bridge."""
    mantis_allow_uncalibrated: bool = False
    """Allow a Mantis dataset when either tracker→TCP transform is missing.
    Intended only for bring-up/calibration captures: the resulting Cartesian
    TCP rows are mount-dependent and must not be mixed into training data."""
    # Mantis only: zero-phase low-pass cutoff (Hz) applied to the recorded EE
    # pose track at episode save, removing broadband tracker noise without lag
    # (intentional hand motion lives below ~10 Hz). 0 disables. Ignored for
    # on-robot collection, whose FK poses come from joint encoders.
    mantis_smooth_hz: float = 10.0
    # Dataset frame rate: the recorder samples observations/actions at this
    # rate and the relay decimates every recording camera's 60 fps capture to
    # it before the encoder. 30 halves the dataset encode/recorder load on the
    # Orin — with the headset streaming, 60 fps across four SVGA branches left
    # the encoders starving under any extra host load (2026-09-15: concealed
    # frames, the recorder's exposure budget tripping, the episode discarded).
    # Teleop motion itself runs at ``teleop_hz`` regardless. Policies must be
    # run at the fps they were trained on (run-policy checks).
    fps: int = 30
    teleop_hz: int = 120
    # Resolution the recorded dataset video is downscaled to (on the relay's VIC,
    # before frames cross to the control process). The headset/teleop stream
    # stays at the camera's full capture resolution. Defaults to SVGA (960x600):
    # full HD1200 frames are ~9 MB each and recording three of them at 60 fps
    # saturates the Jetson CPU moving raw bytes, collapsing the control loop.
    # Clamped to the capture resolution, so it only ever downscales.
    dataset_resolution: DatasetResolution = "SVGA"
    # Resolution of the headset stream when it is smaller than the capture:
    # the control panel's Streaming resolution, with the cameras capturing at a
    # larger Recording resolution. The relay scales the headset branch down on
    # the GPU. None streams at the capture resolution.
    stream_resolution: DatasetResolution | None = None
    # Video codec for the recorded LeRobot dataset; defaults per-platform (see
    # record_proc.default_vcodec). Override with any of LeRobot's
    # VALID_VIDEO_CODECS (e.g. auto, h264, libsvtav1).
    vcodec: str = field(default_factory=default_vcodec)
    # Every return-to-rest is guarded — and, opted in, the tracking phase
    # too: a torque watchdog drops the arms into a limp gravity-comp hold on
    # unexpected contact (reset replans from wherever they were left; a
    # recording episode is discarded). The knobs live on the shared teleop
    # config — ``--teleop_config.vr_teleop_config.reset_torque_threshold``
    # and ``.teleop_torque_threshold`` (the tracking watchdog; 0 disables
    # either, the tracking one defaults off) and ``.reset_gravity_comp_kd``
    # — the same fields `axol teleop` uses, so the two flows behave
    # identically.
    root: str | None = None
    push_to_hub: bool = False
    # Refuse to save episodes the quality gate marks corrupt — a mid-recording
    # re-engage (frame shift), over five percent frozen-TCP frames, or over one
    # percent disengaged
    # frames (see evaluate_episode_qa): the episode is discarded and
    # re-recorded with a loud logged explanation. Set false as an
    # escape hatch (debugging the gate, or deliberately recording unusual
    # sessions) — the per-episode QA summary is still logged, the bad episode
    # is just saved anyway. Only Mantis episodes can fail the gate; on-robot
    # episodes read poses from joint encoders and always pass. A tracking
    # fault under the strict Lighthouse policy is refused regardless.
    qa_gate: bool = True
    # Also record Jelly's lift height and wheel positions, as the
    # ``observation.jelly`` column (see almond_axol.recording.jelly_state).
    # Needs Axol on Jelly with its wheels and lift on. Ignored with Mantis.
    record_jelly: bool = False
    # Record the motorized head's angles when one is attached, as the
    # ``observation.head`` and ``observation.head_target`` columns (see
    # almond_axol.recording.head_state). MCAP episodes always have them.
    record_head: bool = True
    rerun_ip: str | None = None
    rerun_port: int = 9876
    log_level: LogLevel = "INFO"
    # Episode file format: ``lerobot`` (a LeRobot dataset, the default) or
    # ``mcap`` (one MCAP file per episode, see almond_axol.recording.mcap).
    # MCAP records video at the Recording resolution and fps, joints at
    # the realtime core's rate, and the calibration and TF tree. Axol only.
    format: RecordingFormat = "lerobot"
    operator: str = ""
    """Who is recording. Saved in each MCAP episode."""
    # MCAP only, off by default: an operator's discard (panel Discard,
    # headset reset+record) saves the take as an episode with
    # ``outcome: failure`` instead of deleting it, so failed attempts are
    # recorded too. The take is not trimmed: it keeps the frames up to the
    # discard. Automatic rejections (empty take, capture failure, contact, a
    # stop mid-take) still leave nothing behind. LeRobot datasets have no
    # outcome field and always delete discards. Set robot-wide by the
    # panel's Recording setting (recording.save_discards_as_failure).
    save_discards_as_failure: bool = False
    """Save each take you discard as an MCAP episode marked as a failure."""
    episode_metadata: str = ""
    """Extra key=value pairs saved in each MCAP episode, separated by commas."""
    mcap_topics: str = ""
    """Rename MCAP topics, as default=new pairs separated by commas."""
    mcap_frames: str = ""
    """Rename MCAP transform frames, as default=new pairs separated by commas."""
    mcap_video_codec: McapVideoCodec = "h264"
    """Video codec of MCAP episodes: h264, or h265 for smaller files."""
    mcap_keyframe_interval: int = 1
    """Frames between video keyframes in MCAP episodes. 1 makes every frame a
    keyframe. A longer interval makes smaller files."""
    allow_failed_camera_calibration: bool = False
    """Record MCAP episodes with a camera calibration that failed its checks.
    Each episode says the calibration failed. Use it for test recordings only."""


# ----------------------------------------------------------------------
# Episode quality gate
# ----------------------------------------------------------------------

# Maximum age of the capture represented by the current Mantis action. The
# timestamp advances on equal-valued live poses without an unnecessary IK
# solve, but stops on a transport or changing-pose IK stall. Pose *stillness*
# is valid data and must never be mistaken for a stale source.
_QA_STALE_POSE_S = 0.25
# Verdict thresholds, as fractions of recorded control ticks (ticks ≈ dataset
# rows — the loop publishes one snapshot per tick). Exceeding either marks the
# episode bad; a mid-recording re-engage is always fatal (frame shift).
_QA_MAX_STALE_FRACTION = 0.05
_QA_MAX_DISENGAGED_FRACTION = 0.01
_QA_MAX_UNTRACKED_FRACTION = 0.01


@dataclass
class EpisodeQAStats:
    """Per-episode data-quality counters, collected while recording.

    Populated by ``_episode_loop`` in Mantis mode, one increment per control
    tick while an episode is recording. On-robot collection leaves everything
    at zero — its poses come from joint encoders, so the tracker failure
    modes measured here can't occur and the episode always passes the gate.
    """

    # Control ticks recorded (denominator for the fractions below).
    total_frames: int = 0
    tracking_quality_faults: list[str] = field(default_factory=list)
    tracking_quality_report: dict[str, Any] | None = None
    # Ticks where the pose behind the latest action was older than
    # _QA_STALE_POSE_S: tracker transport or IK output stalled. A live hand
    # holding perfectly still continues to advance its equal-pose heartbeat.
    stale_frames: int = 0
    # Ticks recorded while teleop tracking was disengaged: the recorded pose
    # holds still while the operator's hands actually move.
    disengaged_frames: int = 0
    # Ticks where either side was held because its optical/SLAM tracking was
    # invalid. Counting sides explicitly catches the old failure mode where
    # one frozen hand passed the combined TCP-motion heuristic while the other
    # hand kept moving.
    untracked_frames: int = 0
    # Ticks where either managed Mantis trigger lacked its 100 Hz CAN
    # heartbeat. The bridge already waits 250 ms before declaring the input
    # stale, so even one such tick represents a meaningful grip-input dropout
    # and makes the recorded command stream untrustworthy.
    trigger_loss_frames: int = 0
    # Tracking re-engaged (False -> True) while recording. The engage squeeze
    # re-fits the world->base transform, silently shifting the frame of every
    # later row — the episode mixes two incompatible coordinate frames and is
    # unusable regardless of the other counters.
    reengaged_while_recording: bool = False
    # Worst pose-stream age (tick time minus pose capture time) seen while
    # recording, in seconds. Reported in the QA summary; not itself a gate.
    max_pose_lag_s: float = 0.0
    # Ticks where either hand was carried beyond the arm's reach soft-clamp
    # (``KinematicsConfig.reach_soft_start`` from the shoulder). The rig has
    # no arm to stop the operator, but the recorded pose is one Axol cannot
    # follow on replay. Reported and warned about; not a gate.
    out_of_reach_frames: int = 0
    # Host perf_counter instant the episode's data should end at, when the
    # operator ended it with the trigger x3 gesture: the moment the first
    # click began. Rows captured after it are trimmed before the save so the
    # clicks (gripper commands) stay out of the dataset. None keeps every row.
    end_t_host: float | None = None
    # How the operator ended the take: "success", or "failure" when the
    # headset marked it failed. Saved in MCAP episode metadata.
    outcome: str = "success"

    @property
    def stale_fraction(self) -> float:
        """Stale ticks as a fraction of recorded ticks (0.0 when empty)."""
        return self.stale_frames / self.total_frames if self.total_frames else 0.0

    @property
    def disengaged_fraction(self) -> float:
        """Disengaged ticks as a fraction of recorded ticks (0.0 when empty)."""
        return self.disengaged_frames / self.total_frames if self.total_frames else 0.0

    @property
    def untracked_fraction(self) -> float:
        """Invalid-per-side ticks as a fraction of recorded ticks."""
        return self.untracked_frames / self.total_frames if self.total_frames else 0.0

    @property
    def out_of_reach_fraction(self) -> float:
        """Beyond-reach ticks as a fraction of recorded ticks (0.0 when empty)."""
        return (
            self.out_of_reach_frames / self.total_frames if self.total_frames else 0.0
        )


def _newer_pose(
    snapshot: TCPPoseSnapshot | None, previous: TCPPoseSnapshot | None
) -> bool:
    """Whether ``snapshot`` should replace ``previous`` as the recorded pose.

    Falling back from the calibrated tracker pose to the IK snapshot (on a
    disengage) hands back an older capture; recording it would step the row
    timestamps backwards, which the recorder's snapshot ring cannot bracket.
    Keep the newer sample until the IK path catches up.
    """
    if snapshot is None:
        return False
    if previous is None or previous.pose_host_ts is None:
        return True
    if snapshot.pose_host_ts is None:
        return False
    return snapshot.pose_host_ts >= previous.pose_host_ts


def _tracking_capture_reason(
    stats: "EpisodeQAStats", capture_failure: str | None
) -> str | None:
    """The tracking loss behind a capture failure, when there was one.

    A Mantis row is stamped with its pose's capture time. Under the strict
    Lighthouse policy a held pose is never restamped, so once tracking stops
    delivering fresh samples the recorder has no robot-state row to pair with
    later camera exposures and reports a stalled control loop. Name the
    tracking failure instead, so the operator is not sent to debug cameras.
    """
    from ..recording.record_proc import ROBOT_STATE_STALLED

    if capture_failure is None or ROBOT_STATE_STALLED not in capture_failure:
        return None
    faults = stats.tracking_quality_faults
    if faults:
        # The first fault is the cause; later ones are usually the same loss
        # re-measured (e.g. a growing left/right skew). Keep the notice short.
        more = (
            f"; {len(faults) - 1} more in the tracking report"
            if len(faults) > 1
            else ""
        )
        return f"tracking failed mid-take ({faults[0]}{more})"
    lost = stats.untracked_frames + stats.disengaged_frames + stats.stale_frames
    if lost:
        return (
            "tracking was lost mid-take "
            f"({stats.untracked_frames} untracked, "
            f"{stats.disengaged_frames} disengaged and "
            f"{stats.stale_frames} stale control ticks)"
        )
    return None


def _take_ended_on_fault(
    *, recording: bool, capture_failure: str | None, mantis_mode: bool
) -> bool:
    """Whether a capture fault, not the operator, ended this take on Axol's arms.

    A camera with no frame for ``_CAMERA_LOSS_FATAL_S``, a control loop that
    stopped publishing state, or a capture that failed to close all set
    ``capture_failure``, mid-take or at the operator's Save. The arms then go
    limp in gravity comp and wait for a reset press instead of returning to
    rest on their own: the operator may be mid-task, with an object in the
    gripper. Mantis has no arms to send anywhere.
    """
    return recording and capture_failure is not None and not mantis_mode


def _hold_after_session_error(
    *, session_error: BaseException | None, take_active: bool, mantis_mode: bool
) -> bool:
    """Whether teardown leaves the arms holding instead of parking them.

    ``take_active`` is set from the moment a take starts recording until its
    arms are back at rest (or limp in a hold) and the next episode begins. An
    error that ends the session inside that window, such as a failed dataset
    write, must not send the arms home on its own: the motors keep holding
    where the arms are, as the panel's Hold position choice does, and a
    limp hold stays limp. Ctrl+C and the panel's Stop are operator choices
    and keep their park; an error between takes, with the arms at rest, parks
    as before.
    """
    return session_error is not None and take_active and not mantis_mode


def _session_error_alert(*, hold: bool, mantis_mode: bool) -> tuple[str, str]:
    """Headset alert (title, detail) for a session that an error ended."""
    if mantis_mode:
        return (
            "Collection stopped on an error",
            "Tracking is off. Check the control panel for what went wrong.",
        )
    if hold:
        return (
            "Collection stopped: arms holding",
            "An error stopped data collection. Tracking is off and the motors "
            "hold the arms where they are. Start Gravity compensation from the "
            "control panel to lower them.",
        )
    return (
        "Collection stopped: arms parking",
        "An error stopped data collection. Tracking is off and the arms park "
        "before the motors turn off. Stand clear.",
    )


# Panel/log reason for a take that ended because tracking was lost for good
# (see VRTeleopCore.stop_tracking_for_good), by alert kind.
_TRACKING_LOST_REASONS = {
    "limp": "the motors went limp and the arms stopped following the controllers",
    "ik": "the IK process stopped and the arms stopped following the controllers",
}


# Panel message while tracking is lost for good, by alert kind.
_TRACKING_LOST_PANEL = {
    "limp": (
        "The motors went limp and the arms no longer follow the controllers. "
        "Guide the arms down by hand, then press Stop."
    ),
    "ik": (
        "The IK process stopped. The arms are holding where they are and no "
        "longer follow the controllers. Press Stop, then start the session again."
    ),
}


def _tracking_lost(teleop: Any) -> str | None:
    """Why tracking ended for the rest of the session, or ``None``.

    ``getattr``: a downstream package may hand in its own teleoperator.
    """
    lost = getattr(teleop, "tracking_lost", None)
    return lost if isinstance(lost, str) else None


def _row_observation(
    robot: Any, live: dict[str, Any], pose_ts: float | None
) -> dict[str, Any]:
    """The measured state to record in a row stamped with ``pose_ts``.

    The live reading is taken at the control tick, up to one pose lag (tens of
    ms) after the pose capture the row is stamped with; the gripper position
    in it would lead the recorded pose by that much. Use the core's
    telemetry nearest the capture instead, and the live reading only when no
    such sample is retained.
    """
    if pose_ts is None:
        return live
    at = getattr(robot, "gripper_observation_at", None)
    if at is None:
        at = getattr(robot, "joint_observation_at", None)
    measured = at(pose_ts) if at is not None else None
    return measured if measured is not None else live


def evaluate_episode_qa(stats: EpisodeQAStats) -> tuple[bool, list[str]]:
    """Quality verdict for a recorded episode: ``(ok, reasons)``.

    ``ok`` is ``False`` when the episode is corrupt beyond use:

    - tracking re-engaged mid-recording (world->base re-fit shifts the frame
      of every later row — always fatal), or
    - stale-frame fraction above :data:`_QA_MAX_STALE_FRACTION` (5%), or
    - disengaged-frame fraction above :data:`_QA_MAX_DISENGAGED_FRACTION` (1%).
    - any managed-trigger liveness loss (the bridge only marks this after the
      CAN heartbeat has already been stale for its dropout threshold).

    ``reasons`` lists the human-readable failures (empty when ``ok``). A pure
    function of the counters so the verdict logic is unit-testable without
    hardware; the caller decides what the verdict means (save vs. discard —
    see ``CollectDataConfig.qa_gate``).
    """
    reasons: list[str] = list(stats.tracking_quality_faults)
    if stats.reengaged_while_recording:
        reasons.append(
            "tracking re-engaged mid-recording — the world-to-base transform "
            "was re-fit, so later rows are in a different frame than earlier "
            "ones"
        )
    if stats.stale_fraction > _QA_MAX_STALE_FRACTION:
        reasons.append(
            f"{100 * stats.stale_fraction:.1f}% of control samples used a pose "
            f"older than {_QA_STALE_POSE_S * 1000:.0f} ms "
            f"(limit {100 * _QA_MAX_STALE_FRACTION:.0f}%; "
            f"peak pose age {stats.max_pose_lag_s * 1000:.0f} ms)"
        )
    if stats.disengaged_fraction > _QA_MAX_DISENGAGED_FRACTION:
        reasons.append(
            f"{100 * stats.disengaged_fraction:.1f}% of frames were recorded "
            f"while tracking was disengaged (limit "
            f"{100 * _QA_MAX_DISENGAGED_FRACTION:.0f}%)"
        )
    if stats.untracked_fraction > _QA_MAX_UNTRACKED_FRACTION:
        reasons.append(
            f"{100 * stats.untracked_fraction:.1f}% of frames had a lost "
            f"left or right tracker (limit {100 * _QA_MAX_UNTRACKED_FRACTION:.0f}%)"
        )
    if stats.trigger_loss_frames:
        reasons.append(
            f"{stats.trigger_loss_frames} frames had a stale left or right "
            "Mantis trigger heartbeat; grip commands were held during the dropout"
        )
    return (not reasons, reasons)


# Episode control: lets the web control panel drive a session with the
# headset off.
#
# The VR flow stays authoritative when a headset is worn — the record button
# starts and ends episodes exactly as before. The panel is a parallel input:
# its commands arrive through a queue (pushed from /api/op/episode by the
# serve layer) and are merged with the VR events each control tick. The panel
# also mirrors everything the headset HUD would show — phase, episode number,
# saved count, a status line, and the buttons valid right now — through
# ``snapshot()``, which the serve layer polls.
# ----------------------------------------------------------------------

# Delay between the panel's "Start recording" click and recording actually
# starting, mirroring the in-headset record countdown so the operator has time
# to pick the controllers back up. A second click cancels.
_PANEL_START_COUNTDOWN_S = 3.0

# Control-tick heartbeat age that counts as a stall worth a stack trace: six
# ticks at 120 Hz. The recorder pairs each camera exposure with the state
# snapshot the control loop published within 50 ms of it and gives up after a
# 100 ms wait, so a tick gap this long is already enough to make the recorder
# drop a dataset row ("no retained robot-state snapshot brackets camera
# exposure") — no longer fatal to the episode (see record_proc.py), but still
# worth a stack trace so a chronic stall gets tracked down.
_TICK_STALL_S = 0.05

# Buttons the panel renders per phase (see EpisodeControls in the web app):
# ``confirm`` asks for a second, confirming click — the panel's stand-in for
# the headset's double-press save/discard confirmation. ``contact`` is the
# guarded return's limp hold, whose button stands in for the VR reset press
# that ends it (same label as the equivalent gate in run-policy, which reaches
# the same state through its continue gate). ``limp`` is the same hold after a
# fault ended a take (see _take_ended_on_fault).
_COLLECT_PHASE_CONTROLS: dict[str, tuple[dict[str, Any], ...]] = {
    "ready": ({"command": "start", "label": "Start recording"},),
    "countdown": ({"command": "start", "label": "Cancel countdown"},),
    "recording": (
        {"command": "s", "label": "Save episode", "confirm": True},
        {"command": "r", "label": "Discard episode", "confirm": True},
    ),
    "contact": ({"command": "continue", "label": "Return to rest"},),
    "limp": ({"command": "continue", "label": "Return to rest"},),
}
# The Discard button's label when Save discarded takes keeps the take as an
# ``outcome: failure`` episode (CollectDataConfig.save_discards_as_failure).
# The headset's discard popup uses the same words (web/app/src/App.tsx).
_SAVE_FAILURE_LABEL = "Save as failure"


class _NullCollectControl:
    """No-op episode control for the plain CLI (VR-only sessions)."""

    def poll_command(self) -> str | None:
        return None

    def note_ready(self, episode: int, message: str | None = None) -> None:
        pass

    def note_countdown(self, deadline: float) -> None:
        pass

    def note_recording(self) -> None:
        pass

    def note_saving(self) -> None:
        pass

    def note_saved(self) -> None:
        pass

    def note_saved_failure(self) -> None:
        pass

    def note_contact(self) -> None:
        pass

    def note_fault_hold(self) -> None:
        pass

    def note_faulted(self, message: str) -> None:
        pass

    def note_returning(self) -> None:
        pass

    def note_parking(self) -> None:
        pass

    def note_rejected(self, reason: str) -> None:
        pass

    def note_dataset(self, repo_id: str, root: Path) -> None:
        pass

    def note_tracking_quality(self, quality: dict[str, Any] | None) -> None:
        pass

    def enable_episode_metadata(self) -> None:
        pass

    def enable_discard_saves(self) -> None:
        pass

    def episode_metadata(self) -> dict[str, str]:
        return {}


# The panel's per-episode metadata field: ``meta <text>`` sets the text the
# next saved episode gets (``meta`` alone clears it). Shown while an episode
# can still be saved, for MCAP sessions only.
_EPISODE_META_COMMAND = "meta"
_EPISODE_META_PHASES = ("ready", "countdown", "recording")


class _QueueCollectControl:
    """Web episode control for ``collect-data``: panel-driven recording.

    Mirrors the VR controller flow with dashboard buttons so a session can be
    driven with the headset off: ``start`` opens a short countdown to
    recording (``start`` again cancels), and ``s`` / ``r`` end the episode
    saving / discarding it — the same outcomes as the VR record and
    reset+record presses.

    Constructed by the serve runner as ``cls(stop_event)``; ``push`` and
    ``snapshot`` are the API surface it uses (see the ``episode_control``
    argument of :class:`~almond_axol.serve.commands.CommandDef`). The
    loop-side surface (``poll_command`` plus the ``note_*`` phase updates) is
    what :func:`_run` drives.
    """

    def __init__(self, stop_event: threading.Event) -> None:
        self._q: queue.Queue[str] = queue.Queue()
        self._stop = stop_event
        self._lock = threading.Lock()
        self._phase = "preparing"
        self._message = "Preparing…"
        self._episode: int | None = None
        self._episodes_recorded = 0
        # perf_counter deadline of a pending panel-started countdown.
        self._countdown_deadline: float | None = None
        # The dataset this session records into (note_dataset), so the
        # panel's dataset preview can follow it.
        self._dataset: dict[str, str] | None = None
        # Why the last take was not saved (note_rejected). Unlike the phase
        # message it survives the return to "ready", so a refused take can't
        # read as a quiet success; the next take's recording start clears it.
        self._rejection: str | None = None
        self._tracking_quality: dict[str, Any] | None = None
        self._last_episode_fault: str | None = None
        # The per-episode metadata field (MCAP sessions): whether it shows,
        # and the text the episode being recorded gets when it is saved.
        self._episode_meta_enabled = False
        self._episode_meta = ""
        # Save discarded takes (MCAP): the Discard button saves the take as a
        # failure, so it is labeled that way. _failure_saved is the episode
        # just saved as a failure, announced in the next ready message.
        self._discard_saves = False
        self._failure_saved: int | None = None
        # Set once tracking is lost for the rest of the session (note_faulted):
        # the panel then stays on the "faulted" phase, with no episode
        # buttons, until Stop.
        self._faulted: str | None = None

    # -- serve API surface --------------------------------------------------

    def push(self, command: str) -> None:
        name, _, text = command.partition(" ")
        if name == _EPISODE_META_COMMAND:
            # Kept here, not queued: it changes no phase, and a Save pressed
            # right after it must see it.
            with self._lock:
                self._episode_meta = text.strip()
            return
        self._q.put(command)

    def snapshot(self) -> dict[str, Any]:
        """Thread-safe phase/count/message/buttons for ``/api/op/status``."""
        with self._lock:
            phase = self._phase
            message = self._message
            if self._faulted is not None:
                phase, message = "faulted", self._faulted
            if phase == "countdown" and self._countdown_deadline is not None:
                remaining = max(0.0, self._countdown_deadline - time.perf_counter())
                message = f"Recording starts in {math.ceil(remaining)} s…"
            snap: dict[str, Any] = {
                "phase": phase,
                "episodesRecorded": self._episodes_recorded,
                "message": message,
                "controls": [dict(c) for c in _COLLECT_PHASE_CONTROLS.get(phase, ())],
            }
            if self._discard_saves:
                for button in snap["controls"]:
                    if button["command"] == "r":
                        button["label"] = _SAVE_FAILURE_LABEL
            if self._episode_meta_enabled and phase in _EPISODE_META_PHASES:
                episode = f"Episode {self._episode}" if self._episode else "Episode"
                snap["controls"].append(
                    {
                        "command": _EPISODE_META_COMMAND,
                        "label": "Episode metadata",
                        "input": True,
                        "autoSubmit": True,
                        "allowEmpty": True,
                        "placeholder": (
                            f"{episode} metadata, such as object=mug, lighting=dim, "
                            "or a note"
                        ),
                        "value": self._episode_meta,
                    }
                )
            if self._episode is not None:
                snap["episode"] = self._episode
            if self._dataset is not None:
                snap["dataset"] = dict(self._dataset)
            if self._rejection is not None:
                snap["notice"] = {"level": "error", "message": self._rejection}
            if self._tracking_quality is not None:
                quality = dict(self._tracking_quality)
                if self._last_episode_fault:
                    quality["lastEpisodeFault"] = self._last_episode_fault
                snap["trackingQuality"] = quality
                if quality.get("retakeRequired"):
                    snap["controls"] = [
                        c for c in snap["controls"] if c["command"] != "s"
                    ]
                if not quality_ready(quality):
                    snap["controls"] = [
                        c
                        for c in snap["controls"]
                        if c["command"] != "start" or phase == "countdown"
                    ]
            return snap

    def note_tracking_quality(self, quality: dict[str, Any] | None) -> None:
        with self._lock:
            self._tracking_quality = dict(quality) if quality is not None else None
            if quality and quality.get("retakeRequired"):
                self._last_episode_fault = (
                    quality.get("lastFault") or "Tracking failed."
                )

    def enable_episode_metadata(self) -> None:
        """Show the per-episode metadata field (MCAP sessions)."""
        with self._lock:
            self._episode_meta_enabled = True

    def enable_discard_saves(self) -> None:
        """Label the Discard button for Save discarded takes (MCAP sessions)."""
        with self._lock:
            self._discard_saves = True

    def episode_metadata(self) -> dict[str, str]:
        """The metadata the panel gave the episode being saved."""
        from ..recording.mcap.custom_metadata import episode_notes

        with self._lock:
            return episode_notes(self._episode_meta)

    def note_dataset(self, repo_id: str, root: Path) -> None:
        """The dataset this session records into (the snapshot's ``dataset``)."""
        with self._lock:
            self._dataset = {"repoId": repo_id, "root": str(Path(root).resolve())}

    # -- loop-side surface --------------------------------------------------

    def poll_command(self) -> str | None:
        """Next panel command (``start``/``s``/``r``/``continue``), or ``None``.

        ``continue`` is only meaningful during a contact hold (it stands in
        for the VR reset press); the episode loop ignores it, so a stale one
        can't affect a recording.
        """
        while True:
            try:
                cmd = self._q.get_nowait()
            except queue.Empty:
                return None
            if cmd in ("start", "s", "r", "continue"):
                return cmd
            # Anything else (stray run-policy commands, typos) is ignored.

    def _set(self, phase: str, message: str) -> None:
        with self._lock:
            self._phase = phase
            self._message = message
            if phase != "countdown":
                self._countdown_deadline = None

    def note_ready(self, episode: int, message: str | None = None) -> None:
        with self._lock:
            self._episode = episode
            failure, self._failure_saved = self._failure_saved, None
        message = (
            message
            or f"Episode {episode}: press record on the VR controller, or "
            "start recording here."
        )
        if failure is not None:
            message = f"Episode {failure} saved as a failure. {message}"
        self._set("ready", message)

    def note_countdown(self, deadline: float) -> None:
        with self._lock:
            self._phase = "countdown"
            self._countdown_deadline = deadline

    def note_recording(self) -> None:
        with self._lock:
            self._rejection = None
            self._last_episode_fault = None
        self._set(
            "recording",
            "Recording. Save the episode, or save it as a failure."
            if self._discard_saves
            else "Recording. Save or discard the episode to end it.",
        )

    def note_saving(self) -> None:
        self._set("saving", "Saving episode…")

    def note_saved(self) -> None:
        with self._lock:
            self._episodes_recorded += 1
            self._rejection = None
            # Each episode gets its own: the next one starts empty.
            self._episode_meta = ""

    def note_saved_failure(self) -> None:
        """A discarded take was saved as a failure episode (Save discarded
        takes). The episode notes stay for the retake, as they do when a
        discard deletes the take."""
        with self._lock:
            self._episodes_recorded += 1
            self._rejection = None
            self._failure_saved = self._episode

    def note_contact(self) -> None:
        self._set(
            "contact",
            "The arms hit something and are now limp. Move them clear by hand, "
            "then press reset on the controller or Return to rest here.",
        )

    def note_faulted(self, message: str) -> None:
        """Tracking is lost for the rest of the session: only Stop is left."""
        with self._lock:
            self._faulted = message

    def note_fault_hold(self) -> None:
        self._set(
            "limp",
            "Recording stopped on a fault and the arms are limp. Move them clear "
            "by hand, then press reset on the controller or Return to rest here.",
        )

    def note_returning(self) -> None:
        self._set("resetting", "Returning to rest…")

    def note_parking(self) -> None:
        self._set(
            "parking",
            "Parking the arms (rest, then zero) before releasing the motors…",
        )

    def note_rejected(self, reason: str) -> None:
        """The take just ended was discarded or failed to save, and why."""
        with self._lock:
            self._rejection = reason


Control = _NullCollectControl | _QueueCollectControl


def _preserve_interrupted_tracking_attempt(
    attempts: list[EpisodeTrackingQuality],
    dataset_root: Path,
    *,
    episode_index: int,
    reason: str,
    termination: str,
    setup_validation: dict[str, Any] | None,
    captured_rows: int | None = None,
) -> None:
    """Retain failed-take evidence without replacing the original failure.

    A process failure or Stop can bypass the normal post-take QA/save path.
    This writes diagnostics only; partial dataset rows still follow the
    existing discard/cleanup transaction.
    """
    if not attempts:
        return
    monitor = attempts[-1]
    if not monitor.required or monitor.started_at is None:
        return
    try:
        from ..utils.state_files import secure_atomic_write_json

        # Native exception text can include a long log tail. Keep the attempt
        # bounded while preserving its failure category and leading evidence.
        reason = reason[:1000]
        monitor.reject(reason)
        report = monitor.report()
        report.update(
            episodeIndex=episode_index,
            capturedRows=captured_rows,
            saveRequested=False,
            episodeQAPassed=False,
            episodeQAReasons=list(monitor.faults),
            termination=termination,
            terminationReason=reason,
            setupValidation=setup_validation,
        )
        secure_atomic_write_json(
            dataset_root / "meta" / "tracking_quality" / f"{uuid.uuid4().hex}.json",
            report,
        )
    except Exception:
        _logger.exception("Could not preserve interrupted tracking-attempt diagnostics")


def _resolve_lighthouse_quality(cfg: CollectDataConfig) -> str:
    """The host's Lighthouse policy, resolved once for the whole session.

    Every entry point (this CLI and the control panel's runner) shares the
    first resolution, and its managed bridge is pinned to the same value.
    """
    quality = getattr(cfg, "_lighthouse_quality", None)
    if quality is None:
        from ..tracker.config import load_tracker_config

        quality = load_tracker_config().lighthouse_quality
        cfg._lighthouse_quality = quality
    return quality


def _strict_lighthouse(cfg: CollectDataConfig, *, mantis: bool | None = None) -> bool:
    """Whether this run records under the strict Lighthouse policy."""
    if mantis is None:
        mantis = cfg.mantis
    return (
        mantis
        and cfg.mantis_source == "lighthouse"
        and _resolve_lighthouse_quality(cfg) == "strict"
    )


def _require_mantis_tracking_validation(cfg: CollectDataConfig) -> None:
    """Check persisted setup evidence before any managed tracker is opened.

    Only the strict Lighthouse policy requires a passed validation; standard
    hosts may still run one, and its result is reported in the panel.
    """
    if not _strict_lighthouse(cfg):
        return
    if cfg.mantis_allow_uncalibrated:
        return
    from ..tracker.lighthouse_validation import require_lighthouse_validation

    cfg._lighthouse_validation_report = require_lighthouse_validation()


def main(argv: list[str]) -> None:
    """Parse the CLI config and run a data-collection session."""
    # Accept the bare ``--mantis`` / ``--mantis_allow_uncalibrated`` spelling
    # that ``axol teleop --mantis`` already takes.
    argv = normalize_bool_flags(argv, "mantis", "mantis_allow_uncalibrated")
    # The robot's shared settings (~/.almond/settings.json, the control
    # panel's file) sit beneath config-file/CLI overrides — see parse().
    cfg = parse(CollectDataConfig, argv, settings_op="collect-data")
    if cfg.mantis:
        # A Mantis run inherits the host's saved rig CAN channel map and, for
        # a Quest source, the saved Quest tracker key — the same conditional
        # fold the control panel applies. The source is resolved first so a
        # config-file/CLI override of it decides whether the key applies.
        cfg = parse(
            CollectDataConfig,
            argv,
            settings_op="collect-data",
            settings_args={"mantis": True, "mantis_source": cfg.mantis_source},
        )
    # force=True: importing lerobot (at module load) installs a root handler
    # and leaves the root level at WARNING, which would otherwise make this a
    # no-op and silently drop every _logger.info() status line.
    logging.basicConfig(level=getattr(logging, cfg.log_level), force=True)
    quiet_noisy_loggers()

    # System setup (Jetson clock pinning, the GStreamer NVENC stack) is handled
    # by the host installer + its boot service, not here — see
    # `axol jetson.setup` / `axol gst.install`. This entry point just runs.

    if cfg.mantis:
        # Deterministic source/transform errors must be raised before opening
        # a dongle, starting libsurvive, or waiting for live tracker inputs.
        _prepare_mantis_collection(cfg)
        _prepare_recording_cameras(cfg)
        lighthouse_quality = _resolve_lighthouse_quality(cfg)
        _require_mantis_tracking_validation(cfg)
        from .mantis_bridge import managed_mantis_bridge, set_managed_pose_source_id

        pose_source_id = (
            set_managed_pose_source_id(cfg) if cfg.mantis_source != "quest" else None
        )

        with managed_mantis_bridge(
            cfg.mantis_source,
            left_channel=cfg.robot_config.left_channel,
            right_channel=cfg.robot_config.right_channel,
            left_trigger_full_scale=cfg.mantis_left_trigger_full_scale,
            right_trigger_full_scale=cfg.mantis_right_trigger_full_scale,
            port=cfg.teleop_config.vr_server_config.port,
            pose_source_id=pose_source_id,
            lighthouse_quality=lighthouse_quality,
        ):
            _run(cfg)
    else:
        _run(cfg)


def _resolve_control_trace_prefix(record: str | None) -> str | None:
    """Resolve an explicitly requested flight-recorder prefix.

    ``VRTeleopConfig.record`` is an opt-in diagnostic. In particular, keep its
    documented ``None`` default disabled during data collection instead of
    silently turning every production session into a flight recording.
    """
    if not record:
        return None
    return resolve_prefix(record)


def _run(
    cfg: CollectDataConfig,
    stop_event: "threading.Event | None" = None,
    control: "Control | None" = None,
) -> None:
    """Run collection under one outer, exception-safe CPU-affinity guard."""
    try:
        original_affinity = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        # Never narrow a long-lived serve worker when its original mask cannot
        # be captured for restoration.
        original_affinity = None

    if original_affinity is not None:
        # Process-wide pin; the hot loop itself runs on AxolRobot's
        # `axol-event-loop` thread, which additionally goes SCHED_FIFO on
        # that core (affinity.enter_control_thread) so the VR/IK/diag threads
        # sharing the core cannot delay a tick.
        affinity.pin_realtime()

    session_error: BaseException | None = None
    try:
        _run_session(cfg, stop_event=stop_event, control=control)
    except BaseException as error:
        session_error = error
        raise
    finally:
        if original_affinity is not None:
            try:
                os.sched_setaffinity(0, original_affinity)
            except (AttributeError, OSError) as restore_error:
                if session_error is not None:
                    session_error.add_note(
                        "additional CPU-affinity restore failure: "
                        f"{type(restore_error).__name__}: {restore_error}"
                    )
                else:
                    raise RuntimeError(
                        "collect-data completed but the original CPU affinity "
                        "could not be restored"
                    ) from restore_error


_PREOPEN_POLL_S = 0.05


def _preopen_mantis_grippers(
    robot: Any,
    stop_event: "threading.Event | None",
    announce: Any,
) -> None:
    """Open both Mantis grippers all the way, then release torque, pre-record.

    Runs once right after ``robot.connect()`` in Mantis mode, before any take.
    The first gripper activation is the hard-stop calibration sweep, which
    physically drives the jaws open over a few seconds; doing it here (rather
    than inside the first take's ``_start_recording``) means the first episode
    starts with the grippers already wide open and its "Preparing Mantis
    grippers" step is instant, because the calibration is retained across the
    torque-off. Torque is dropped again so the handheld rig stays limp until an
    episode records, exactly as before.

    A Stop while the jaws are moving cancels the move, which force-disables
    both grippers on its way out (the same rollback ``_start_recording`` relies
    on), and returns once torque is confirmed off; the session then unwinds
    through its normal stop path. A hardware failure propagates as-is: a
    gripper that cannot open now could not have recorded either.
    """

    async def _open_unless_stopped() -> bool:
        task = asyncio.ensure_future(robot.open_grippers_async())
        while not task.done():
            if stop_event is not None and stop_event.is_set():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                return False
            await asyncio.sleep(_PREOPEN_POLL_S)
        await task  # surfaces a calibration / open / disable failure
        return True

    announce("Opening Mantis grippers.")
    opened = asyncio.run_coroutine_threadsafe(
        _open_unless_stopped(), robot.event_loop
    ).result()
    if opened:
        _logger.info("Mantis grippers opened fully and released (torque off).")
    else:
        _logger.info("stopped while opening the Mantis grippers; torque released.")


def _run_session(
    cfg: CollectDataConfig,
    stop_event: "threading.Event | None" = None,
    control: "Control | None" = None,
) -> None:
    """Run the collection session until quit/stop.

    ``stop_event`` (optional) aborts the session from another thread (the
    serve runner's Stop). ``control`` (optional) is a
    :class:`_QueueCollectControl` carrying web-panel episode commands, merged
    with the VR headset events inside the episode loop; ``None`` (plain CLI)
    leaves the VR headset as the only episode-control source.
    """
    import numpy as np
    from lerobot.processor import make_default_processors
    from lerobot.teleoperators.utils import TeleopEvents
    from lerobot.utils.constants import HF_LEROBOT_HOME
    from lerobot.utils.visualization_utils import init_rerun

    from ..lerobot.robot.robot_axol import _LEFT_EE_KEYS, _RIGHT_EE_KEYS, AxolRobot
    from ..lerobot.robot.robot_mantis import MantisRobot
    from ..lerobot.teleop.teleop_vr import AxolVRTeleop
    from ..mantis.relative import quat_xyzw_to_rotvec
    from ..vr.models import VRState

    if cfg.mantis:
        # Serve calls _run directly, while the plain CLI calls this a second
        # time after its pre-bridge check. The preparation is idempotent.
        _prepare_mantis_collection(cfg)

    # This is pure config validation/pruning. Direct Mantis CLI runs also call
    # it before entering their managed bridge so a missing/all-stream-only
    # camera setup cannot open trackers and wait for triggers before failing.
    _prepare_recording_cameras(cfg)

    # Default keeps the CLI path unchanged: episode decisions come from the VR
    # controller only. The web panel injects a _QueueCollectControl so the
    # session can also be driven (and followed) from the dashboard with the
    # headset off.
    if control is None:
        control = _NullCollectControl()

    repo_id = cfg.repo_id
    task = cfg.task
    fps = cfg.fps
    teleop_hz = cfg.teleop_hz
    vcodec = cfg.vcodec
    root = cfg.root
    push_to_hub = cfg.push_to_hub
    rerun_ip = cfg.rerun_ip
    rerun_port = cfg.rerun_port

    dataset_root = Path(root) if root else HF_LEROBOT_HOME / repo_id
    # MCAP writes one file per episode instead of a LeRobot dataset; see
    # almond_axol.recording.mcap. getattr: a downstream config may lack it.
    mcap_mode = getattr(cfg, "format", "lerobot") == "mcap"
    from ..recording.mcap.rings import pack_tick

    # Discards kept as ``outcome: failure`` episodes need MCAP's outcome
    # field (see CollectDataConfig.save_discards_as_failure). The switch is a
    # robot-wide setting, so a LeRobot run can have it on: say it does nothing.
    keep_discards = mcap_mode and bool(getattr(cfg, "save_discards_as_failure", False))
    if getattr(cfg, "save_discards_as_failure", False) and not mcap_mode:
        _logger.warning(
            "Save discarded takes works only with MCAP episodes. Discarded takes "
            "are deleted."
        )

    if mcap_mode:
        problem = mcap_setup_problem(
            cfg, dataset_root=dataset_root, dataset_resolution=cfg.dataset_resolution
        )
        if problem is not None:
            raise ValueError(problem)
        if push_to_hub:
            _logger.warning(
                "Push to HuggingFace Hub works with LeRobot datasets only; MCAP "
                "episodes stay in %s.",
                dataset_root,
            )
            push_to_hub = False
        rerun_ip = None
        # getattr: a downstream package may hand in its own control.
        if (enable := getattr(control, "enable_episode_metadata", None)) is not None:
            enable()
        if (
            keep_discards
            and (enable := getattr(control, "enable_discard_saves", None)) is not None
        ):
            enable()
    # Name the dataset for the panel's preview (LeRobot datasets only).
    # getattr: a downstream package may hand in its own control without it.
    elif (note_dataset := getattr(control, "note_dataset", None)) is not None:
        note_dataset(repo_id, dataset_root)

    # The upload runs when the session ends; check the login now, not then.
    if push_to_hub:
        from ..recording.hub_auth import require_hub_login

        require_hub_login(repo_id)

    # Flag physically-stereo ZED X before the relay/robot opens the cameras so
    # the relay and in-process fallback both use the stereo grab path. The pure
    # assigned/recording validation above already pruned placeholder slots.
    if isinstance(cfg.robot_config, AxolRobotConfig):
        from ..zed import stereo_serials

        cfg.robot_config.apply_detected_stereo(stereo_serials())

    from ..lerobot.robot.config_mantis import MantisRobotConfig

    mantis_mode = isinstance(cfg.robot_config, MantisRobotConfig)

    # Axol and Mantis alike: the robot and the teleop IK worker must name the
    # same backend (MantisRobotConfig is an AxolRobotConfig).
    if isinstance(cfg.robot_config, AxolRobotConfig) and isinstance(
        cfg.teleop_config, AxolVRTeleopConfig
    ):
        require_matching_ik_backend(
            cfg.robot_config, cfg.teleop_config.kinematics_config.backend
        )
        # And the same arm model: the robot's side uses the bundled one.
        require_bundled_ik_model(cfg.teleop_config.kinematics_config)

    # The teleop's action keys must match the robot's: propagate the SKU's
    # gripper capability so the gripperless SKU records no gripper channels.
    # The Mantis always has grippers, so only the real robot propagates.
    if (
        not mantis_mode
        and isinstance(cfg.robot_config, AxolRobotConfig)
        and isinstance(cfg.teleop_config, AxolVRTeleopConfig)
    ):
        cfg.teleop_config.has_gripper = cfg.robot_config.axol_config.has_gripper
        adopt_robot_gripper(
            cfg.teleop_config.vr_teleop_config, cfg.robot_config.axol_config.gripper
        )

        # Keep the optional teleop flight recorder coherent across Python and
        # Rust. An explicit name enables every stage; the documented ``None``
        # default stays off so production collection does not incur diagnostic
        # snapshot/compression work unless the operator asks for it. When
        # enabled, the IK/cmd taps gate themselves to actual tracking, while the
        # Rust/measured trace is enabled below only after PyRoKi startup and
        # remains active through guarded returns.
        vrt_cfg = cfg.teleop_config.vr_teleop_config
        trace_prefix = _resolve_control_trace_prefix(vrt_cfg.record)
        if trace_prefix is not None:
            vrt_cfg.record = trace_prefix
    else:
        trace_prefix = None

    # Jelly's lift and wheels are recorded only on the robot: a Mantis rig
    # has no Jelly. Check the hardware before anything opens.
    # getattr: a downstream package may hand in a config without the field.
    want_jelly = bool(getattr(cfg, "record_jelly", False))
    record_jelly = want_jelly and not mantis_mode
    if want_jelly and mantis_mode:
        _logger.warning("Record Jelly is on but ignored: Mantis has no Jelly.")
    jelly_extra_features: dict[str, dict[str, Any]] = {}
    jelly_state: Any = None
    if record_jelly:
        from ..recording.jelly_state import jelly_config_problem, jelly_features
        from ..robot.jelly import detect_jelly

        jelly_cfg = (
            detect_jelly(cfg.teleop_config.jelly)
            if isinstance(cfg.teleop_config, AxolVRTeleopConfig)
            else None
        )
        if (problem := jelly_config_problem(jelly_cfg)) is not None:
            raise ValueError(problem)
        jelly_extra_features = jelly_features()

    robot = (
        MantisRobot(cfg.robot_config, defer_gripper_enable=True)
        if mantis_mode
        else AxolRobot(cfg.robot_config)
    )
    robot.configure_control_trace(trace_prefix)
    teleop = AxolVRTeleop(cfg.teleop_config)
    # AxolVRTeleop has resolved the Axol version its IK runs. The arms are
    # built at connect, so they clip commands to the same version's joint
    # limits.
    teleop_model = getattr(
        getattr(cfg.teleop_config, "kinematics_config", None), "robot_model", None
    )
    if not mantis_mode and teleop_model is not None:
        cfg.robot_config.axol_config.robot_model = teleop_model
    if mcap_mode:
        # MCAP episodes record each part's hardware ID and firmware, read at
        # bring-up. Other sessions skip the extra CAN reads.
        robot.configure_hardware_ids(True)
        if teleop.jelly is not None:
            teleop.jelly.read_hardware_ids = True

    # Check resume eligibility before connecting (file check only)
    meta = dataset_root / "meta"
    # An MCAP session never resumes a LeRobot dataset (mcap_setup_problem
    # refused one already); its episodes are numbered from the files present.
    has_info = not mcap_mode and (meta / "info.json").exists()
    is_complete = (
        has_info and (meta / "tasks.parquet").exists() and (meta / "episodes").is_dir()
    )
    if has_info and not is_complete:
        raise RuntimeError(
            f"Incomplete dataset found at {dataset_root} (missing tasks.parquet or episodes/). "
            "Move or delete that exact dataset directory, then rerun to start fresh."
        )
    # The head's columns follow the hardware: recorded when a head is attached.
    # MCAP writes them from the tick ring instead.
    head_state: Any = None
    head_extra_features: dict[str, dict[str, Any]] = {}
    if not mcap_mode and not mantis_mode:
        from ..recording.head_state import session_head_features

        head_extra_features = session_head_features(
            bool(getattr(cfg, "record_head", True)),
            teleop.head,
            dataset_root if is_complete else None,
        )
    # A resumed dataset's image resolution is fixed by its existing metadata, so
    # the relay must record at it regardless of the configured dataset_resolution
    # — otherwise the downscaled frames mismatch the stored feature shape and
    # LeRobot's validate_frame kills the capture thread mid-episode. A fresh
    # dataset uses the configured resolution.
    dataset_resolution = cfg.dataset_resolution
    if is_complete:
        existing = _existing_dataset_resolution(dataset_root)
        if existing is None:
            # We can't read/map the resumed dataset's image resolution, so we
            # can't guarantee recorded frames match its stored feature shape —
            # recording would fail LeRobot's validate_frame mid-episode. Fail
            # fast with guidance instead of crashing the capture thread later.
            raise ValueError(
                f"Cannot resume the dataset at {dataset_root}: its recorded image "
                "resolution couldn't be read from meta/info.json or doesn't map to a "
                "ZED resolution the recorder produces (SVGA/HD1080/HD1200). Start a "
                "fresh dataset, or resume one recorded by this tool."
            )
        if existing != cfg.dataset_resolution:
            _logger.warning(
                "resuming a dataset recorded at %s; recording at %s to match it "
                "(start a new dataset to record at %s).",
                existing,
                existing,
                cfg.dataset_resolution,
            )
        dataset_resolution = existing

        # LeRobot.resume keeps the old schema and ignores the fresh feature
        # mapping. Prove semantic state/action names, camera set/shape, and fps
        # before opening the relay or any actuator. The relay records every
        # image at ``dataset_resolution`` even when the headset stream is larger.
        from ..recording.datasets import (
            RESUME_FILLABLE_FEATURES,
            dataset_features_for_robot,
            require_dataset_resume_schema,
        )

        width, height = ZED_RESOLUTION_DIMS[dataset_resolution]
        resume_extras = (
            {"observation.pose_lag": RESUME_FILLABLE_FEATURES["observation.pose_lag"]}
            if mantis_mode
            else {**jelly_extra_features, **head_extra_features} or None
        )
        expected_resume_features = dataset_features_for_robot(
            robot,
            image_shape=(height, width, 3),
            extra_features=resume_extras,
        )
        require_dataset_resume_schema(
            dataset_root,
            expected_resume_features,
            fps=fps,
            # Ordinary collection supplies false intervention labels when
            # appending to a DAgger dataset, and pose lag when appending to a
            # Mantis dataset.
            allowed_extra_features=frozenset({"intervention", "observation.pose_lag"}),
        )
        if mantis_mode:
            # Same pose convention as the existing rows, or refuse: the
            # tracker→gripper rotation is baked into every recorded pose.
            _require_mantis_resume_transform(dataset_root, cfg)
        # Only repair a torn episode tail after proving this is the exact
        # dataset schema the current run is authorized to append to.
        check_resume_consistency(dataset_root)

    from ..utils.network import local_ip

    hostname = socket.gethostname()
    host_ip = local_ip()
    if cfg.mantis and cfg.mantis_source != "quest":
        print(
            "Optional camera/episode UI (tracking comes from the local "
            f"{cfg.mantis_source} bridge):"
        )
    else:
        print("Connect the VR app (https://axol.almond.bot) to this machine:")
    print(f"  Hostname : {hostname}.local")
    print(f"  IP       : {host_ip}")

    if rerun_ip:
        init_rerun(session_name="axol_record", ip=rerun_ip, port=rerun_port)

    # Prefer the out-of-process video relay: it owns the cameras (gst grab +
    # NVENC + WebRTC) in a subprocess and ships raw frames back via shared
    # memory, so the control loops stay as fast as `axol teleop`. Only use it
    # when it exported raw frames for every observation camera; otherwise tear
    # it down and fall back to the in-process camera path (robot owns cameras).
    progress.plan(
        ["cameras", "arms"]
        + (["grippers"] if mantis_mode else [])
        + ["headset"]
        + (["head"] if teleop.head is not None else [])
        + ["ik", "dataset"]
    )
    progress.step("cameras")
    mcap_codec = getattr(cfg, "mcap_video_codec", "h264")
    mcap_keyframes = int(getattr(cfg, "mcap_keyframe_interval", 1) or 1)
    if mcap_mode:
        from ..video.gst_zed import _element_available

        if not _element_available(f"nvv4l2{mcap_codec}enc"):
            raise RuntimeError(
                f"MCAP recording needs the Jetson {mcap_codec.upper()} encoder, "
                "which isn't available. Run `axol gst.install`, then start again."
            )
    relay = _start_video_relay(
        cfg,
        dataset_resolution,
        dataset_codec=mcap_codec if mcap_mode else None,
        record_imu=mcap_mode,
        dataset_keyframe_interval=mcap_keyframes if mcap_mode else 1,
    )
    expected = set(cfg.robot_config.observation_cameras().keys())
    use_relay = relay is not None and expected <= set(relay.raw_cameras)
    if mcap_mode and use_relay:
        assert relay is not None
        unencoded = sorted(
            src
            for src, m in relay.raw_meta.items()
            if src in expected and m.get("transport") != f"gstshm-{mcap_codec}"
        )
        if unencoded:
            relay.shutdown()
            raise RuntimeError(
                "MCAP recording needs the GStreamer camera pipeline for every "
                f"recording camera, but {', '.join(unencoded)} fell back to "
                "another path. Run `axol gst.install`, then start again."
            )
    if mcap_mode and not use_relay:
        if relay is not None:
            relay.shutdown()
        raise RuntimeError(
            "MCAP recording needs the GStreamer camera pipeline, which didn't "
            "start. Run `axol gst.install`, then start again."
        )
    if mcap_mode:
        assert relay is not None
        from ..recording.mcap.scene import CameraSource, imu_topic
        from ..recording.mcap.topics import (
            default_topics,
            parse_topic_names,
            topic_names_problem,
        )

        sources = [
            CameraSource.from_meta(src, m)
            for src, m in sorted(relay.raw_meta.items())
            if src in expected
        ]
        problem = topic_names_problem(
            parse_topic_names(cfg.mcap_topics),
            default_topics(
                (s.topic for s in sources),
                (imu_topic(s.camera) for s in sources if s.imu_socket),
            ),
        )
        if problem is not None:
            relay.shutdown()
            raise ValueError(problem)
        for name in sorted({s.camera for s in sources if s.imu_requested}):
            if not any(s.imu_socket for s in sources if s.camera == name):
                _logger.warning(
                    "The %s camera's IMU won't be recorded: the ZED camera "
                    "plugins need updating. Run `axol gst.build-zed`, then start "
                    "again.",
                    name,
                )
    if use_relay:
        robot.set_external_cameras({k: relay.raw_cameras[k] for k in expected})
    elif relay is not None:
        _logger.info(
            "video relay exported raw frames for %s but the dataset needs %s; "
            "using the in-process camera path instead.",
            sorted(relay.raw_cameras),
            sorted(expected),
        )
        relay.shutdown()
        relay = None

    # The encoded dataset branch is independently rate-limited to the requested
    # recording fps. Verify the negotiated metadata anyway: a mismatch would
    # make the constant-fps MP4 timeline disagree with the dataset metadata and
    # replay/training would run at the wrong speed.
    if use_relay:
        mismatched = {
            src: int(m["fps"])
            for src, m in relay.raw_meta.items()
            if src in expected
            and str(m["transport"]).startswith("gstshm-h26")
            and int(m["fps"]) != fps
        }
        if mismatched:
            relay.shutdown()
            rates = ", ".join(
                f"{src} at {v} fps" for src, v in sorted(mismatched.items())
            )
            raise ValueError(
                f"Recording fps is {fps}, but dataset frames are captured at "
                f"different negotiated rates ({rates}); replay and training "
                f"would run at the wrong speed. Ensure each camera can capture "
                f"at least {fps} fps."
            )

    # Connect first — cameras auto-detect resolution and FPS on open, which
    # is then used to define the dataset observation features. With the relay
    # the robot's cameras are shared-memory proxies, so this only opens the arms.
    # If any of this setup fails, tear the relay subprocess down so it doesn't
    # leak a held camera (it is daemonic, but a long-lived parent could outlive
    # the failure).
    imu_src: Any | None = None  # board-gyro yaw source for Jelly, if wired
    activity = TeleopActivityMarker()

    def _cleanup_failed_setup(
        *,
        recorder: Any | None = None,
        diag: SystemDiag | None = None,
        tegra: TegraStatsDiag | None = None,
    ) -> BaseException | None:
        """Release every resource opened before the main teardown guard exists.

        This runs while another exception is already active, so cleanup errors
        are logged individually and must never replace the setup failure that
        explains why collection did not start.
        """
        cleanups: list[tuple[str, Any]] = []
        if diag is not None:
            cleanups.append(("system diagnostics", diag.stop))
        if tegra is not None:
            cleanups.append(("Tegra diagnostics", tegra.stop))
        if imu_src is not None:
            cleanups.append(("board gyro", imu_src.close))
        cleanups.append(("teleop activity marker", activity.stop))
        cleanups.extend(
            (
                ("teleop", teleop.disconnect),
                ("robot", robot.disconnect),
            )
        )
        if recorder is not None:
            cleanups.extend(
                (
                    ("recorder", recorder.close),
                    (
                        "dataset ownership restore",
                        lambda: restore_dataset_ownership(dataset_root),
                    ),
                )
            )
        if relay is not None:
            cleanups.append(("video relay", relay.shutdown))
        hardware_failure: BaseException | None = None
        for label, cleanup in cleanups:
            try:
                cleanup()
            except BaseException as exc:  # preserve the active setup failure
                _logger.exception("%s cleanup after failed setup failed", label)
                if label == "robot" or isinstance(exc, HardwareCleanupError):
                    hardware_failure = hardware_failure or exc
        return hardware_failure

    try:
        progress.step("arms")
        robot.connect()
        if not mantis_mode:
            # The teleop's startup move to rest plays unsupervised; refuse it
            # from far away (a Mantis rig has no arm joints to check). Arms
            # that far from zero may be raised, so the refusal keeps the
            # motors holding them through the teardown.
            try:
                check_start_pose(robot.positions)
            except StartPoseError:
                robot.hold_on_disconnect()
                raise
        if mantis_mode:
            # Open both grippers all the way (this is also the one-time
            # hard-stop calibration), then drop torque again, so the jaws are
            # already wide when the first take starts instead of finishing
            # their sweep in-shot. See _preopen_mantis_grippers.
            progress.step("grippers")
            _preopen_mantis_grippers(robot, stop_event, _logger.info)

        # The dataset lives in the recorder (subprocess or in-process), not here.
        # Its features come from the robot's joint features + the camera image
        # dims; the snapshot schema is the joint-observation keys (no images) +
        # action keys, in a fixed order shared with the recorder's SnapshotReader.
        from ..recording.datasets import (
            RESUME_FILLABLE_FEATURES,
            dataset_features_for_robot,
            require_dataset_resume_schema,
        )

        extra_features = (
            {"observation.pose_lag": RESUME_FILLABLE_FEATURES["observation.pose_lag"]}
            if mantis_mode
            else {**jelly_extra_features, **head_extra_features} or None
        )
        features = dataset_features_for_robot(robot, extra_features=extra_features)
        obs_keys = list(robot.get_joint_observation().keys())
        if record_jelly:
            from ..recording.jelly_state import JELLY_KEYS

            obs_keys += list(JELLY_KEYS)
        if head_extra_features:
            from ..recording.head_state import HEAD_KEYS

            obs_keys += list(HEAD_KEYS)
        action_keys = list(robot.action_features.keys())
        if is_complete:
            # External relay readers expose the actual downscaled dataset
            # dimensions. Recheck that final contract before the recorder is
            # spawned; this also catches an in-process fallback whose live
            # camera shape cannot honor the existing dataset resolution.
            require_dataset_resume_schema(
                dataset_root,
                features,
                fps=fps,
                allowed_extra_features=frozenset(
                    {"intervention", "observation.pose_lag"}
                ),
            )

        # The VR server accepts headsets during the IK worker's JAX compile
        # inside connect(), before the video registration below runs. Declare
        # video as expected so an early headset request waits for the offer
        # instead of being told there is no video.
        if use_relay or robot.cameras:
            teleop.set_video_expected(True)

        pos_l, pos_r = robot.positions
        teleop.connect(q_start_left=pos_l, q_start_right=pos_r)
        if keep_discards:
            # The headset's discard popup reads "Save as failure?" instead.
            teleop.send_feedback_discard_saves(True)
        # The headset's live settings act on the hardware too (grip force):
        # hand the teleoperator the arms now that the robot is up.
        teleop.live_settings.set_robot(robot.axol)
        teleop.measured_robot = robot.axol
        if record_jelly:
            # Jelly is up with the teleop. Every recorded row needs a lift and
            # wheel reading, so wait for the first of each now.
            from ..recording.jelly_state import JellyStateReader

            if teleop.jelly is None:
                raise RuntimeError("Record Jelly is on, but Jelly did not start.")
            jelly_state = JellyStateReader(teleop.jelly)
            jelly_state.wait_ready()
        if head_extra_features:
            from ..recording.head_state import HeadStateReader

            if teleop.head is None:
                raise RuntimeError(
                    "The head did not start, so its angles can't be recorded. Fix "
                    "the head and start again, or turn off Record head."
                )
            head_state = HeadStateReader(teleop.head)
            head_state.wait_ready()
        try:
            activity.start()
        except OSError as exc:
            _logger.warning("could not publish teleop timing boundary: %s", exc)
        if trace_prefix is not None:
            _logger.info(
                "collection control trace armed (tracking/reset only): %s_*",
                trace_prefix,
            )

        # Stream the overhead + wrist cameras to the headset so the operator can
        # see the scene and grippers. With the relay this is the subprocess's
        # WebRTC manager (out of process); otherwise fall back to the in-process
        # relay, which reuses the frames the robot's cameras already decode.
        if use_relay:
            teleop.set_video_manager(relay)
        else:
            _register_camera_video(robot, teleop)

        # Jelly heading hold: feed the carrier board's BMI088 yaw rate to the
        # Jelly, same as native teleop (see almond_axol.robot.gyro — nothing
        # here touches the video path). Best-effort: on failure the hold is
        # simply inert (no yaw rates arrive), which Jelly logs once driving.
        if teleop.jelly is not None and teleop.jelly.config.imu:
            try:
                from ..robot.gyro import BoardYawRateSource

                imu_src = BoardYawRateSource(teleop.jelly.feed_yaw_rate)
                imu_src.open()
            except Exception as exc:  # noqa: BLE001 - heading hold is best-effort
                _logger.warning(
                    "Jelly IMU: could not start the board gyro (%s); heading "
                    "hold disabled",
                    exc,
                )
    except BaseException as setup_error:
        # A stop or failure can land after any subset of robot, camera, IK,
        # teleop, gyro, and relay setup. This block precedes the main session's
        # finally guard, so it must release all of them here.
        if (cleanup_error := _cleanup_failed_setup()) is not None:
            # Keep the original setup exception as the visible failure while
            # carrying a machine-readable safety signal to OperationRunner.
            mark_hardware_cleanup_uncertain(setup_error, cleanup_error)
        raise

    # The dataset capture + encode runs OUT of the control process so its
    # per-frame numpy / add_frame / save_episode work never shares the GIL with
    # the 120 Hz control loop. With the relay up, a recorder subprocess attaches
    # its own readers to the relay's shared-memory frames and owns the dataset;
    # without a relay (no gst stack) we fall back to capturing in-process.
    recorder_config = {
        "repo_id": repo_id,
        "root": root,
        "dataset_root": str(dataset_root),
        "is_complete": is_complete,
        "features": features,
        "allowed_resume_features": ["intervention", "observation.pose_lag"],
        "robot_type": robot.name,
        "fps": fps,
        "vcodec": vcodec,
        "rerun_ip": rerun_ip,
        "rerun_port": rerun_port,
        "push_to_hub": push_to_hub,
        "log_level": cfg.log_level,
        # Tracked (VR) poses carry measurement noise the robot's encoder FK
        # doesn't — smooth only Mantis episodes (see record_proc._adjust_episode_rows).
        "smooth_ee_hz": cfg.mantis_smooth_hz if mantis_mode else 0.0,
        # Which tracker→gripper transforms the recorded poses were mapped
        # through (meta/axol.json). A later constant change is migrated from
        # this record instead of guessed (see migrate-dataset).
        "mantis_tcp_transform": (
            _mantis_tcp_transform_provenance(cfg) if mantis_mode else None
        ),
    }
    try:
        teleop_action_proc, robot_action_proc, robot_obs_proc = (
            make_default_processors()
        )
        if is_complete:
            _logger.info(f"Resuming existing dataset at {dataset_root}.")
        progress.step("dataset")
        recorder: Any
        if mcap_mode:
            assert relay is not None
            recorder = _start_mcap_recorder(
                cfg, robot, teleop, relay, expected, dataset_root, teleop_hz
            )
        elif use_relay:
            recorder = DatasetRecorderProcess(
                raw_cond=relay.raw_cond,
                raw_meta=relay.raw_meta,
                obs_keys=obs_keys,
                action_keys=action_keys,
                config=recorder_config,
            )
        else:
            recorder = InProcessRecorder(recorder_config, robot, robot_obs_proc)
    except BaseException as setup_error:
        # Processor/recorder construction still happens before the main
        # session's finally guard, but robot and teleop are already live.
        if (cleanup_error := _cleanup_failed_setup()) is not None:
            mark_hardware_cleanup_uncertain(setup_error, cleanup_error)
        raise

    # Background perf samplers (per-second /proc CPU + memory breakdown and
    # Jetson GPU/EMC/NVENC/thermal), started unconditionally as in `axol teleop`
    # so the two flows' lines line up and a collection session can be compared
    # against the teleop baseline. Both keep their heavy system-wide tiers at
    # DEBUG, so the default INFO output stays a couple of lines per second.
    # Labels map the known subprocesses (mp spawn children all report
    # comm=python) so the IK solver, video relay, and dataset recorder are
    # legible in the breakdown.
    diag_labels: dict[int, str] = {os.getpid(): "main"}
    ik_proc = getattr(teleop, "_ik_process", None)
    if ik_proc is not None and getattr(ik_proc, "pid", None):
        diag_labels[ik_proc.pid] = "ik"
    if relay is not None and getattr(relay, "_proc", None) is not None:
        relay_pid = getattr(relay._proc, "pid", None)
        if relay_pid:
            diag_labels[relay_pid] = "relay"
    if getattr(recorder, "pid", None):
        diag_labels[recorder.pid] = "recorder"  # type: ignore[union-attr]
    diag: SystemDiag | None = None
    tegra: TegraStatsDiag | None = None
    try:
        diag = SystemDiag(diag_labels, _logger)
        diag.start()
        tegra = TegraStatsDiag(_logger)  # no-op off-Tegra
        tegra.start()

        # Keep the relay's raw dataset branch closed until an episode records: the
        # raw VIC convert + shared-memory copy for every camera is the bulk of the
        # relay's CPU (~2 cores), and nothing reads raw frames during the pre-record
        # teleop phase. Closing it there makes that phase as light as `axol teleop`.
        if relay is not None:
            relay.set_raw_enabled(False)
    except BaseException as setup_error:
        # Robot, teleop, recorder, and possibly both sampler threads are already
        # live here, but the main session finally below has not started yet.
        if (
            cleanup_error := _cleanup_failed_setup(
                recorder=recorder,
                diag=diag,
                tegra=tegra,
            )
        ) is not None:
            mark_hardware_cleanup_uncertain(setup_error, cleanup_error)
        raise

    assert diag is not None and tegra is not None

    # Stall attribution for the control tick. The recorder ends an episode when
    # this loop stops publishing state for ~100 ms, but nothing so far said
    # *why* the tick stopped: the watchdog logs the tick thread's stack and
    # kernel scheduling state while it is stuck (armed only while a take is
    # starting/recording — resets and saves idle the loop on purpose), and the
    # gc hook names a stop-the-world collection if that is what paused it.
    # Cyclic GC is the prime suspect: this process (under `axol serve`, the
    # whole web server too) carries a large permanent heap, so a gen-2 pass
    # freezes every thread for hundreds of ms — the pause run-policy measured
    # at ~500 ms and the relay at ~100 ms, both of which disable the collector
    # for that reason. Here the permanent heap is frozen out of the collector's
    # reach once, automatic collection is held for each take, and the deferred
    # garbage is swept between episodes with the arms at rest.
    tick_watchdog = StallWatchdog("control tick", _TICK_STALL_S, logger=_logger)
    tick_watchdog.suspend()
    tick_watchdog.start()
    uninstall_gc_log = install_gc_pause_logger(_logger)
    take_gc = GcHold("control take", _logger)
    _logger.info(
        "gc: froze %d startup objects out of the collector's reach",
        freeze_startup_heap(),
    )

    episodes_recorded = 0
    episode_idx = recorder.episode_count()
    teleop_interval = 1.0 / teleop_hz

    # Rolling control-loop rate readout, mirroring `axol teleop`: the loop rate
    # is measured here; vr/ik come from the teleop's ~2s windows. Logged once a
    # second at INFO so collection-time perf can be compared against teleop.
    loop_times: list[float] = []
    last_rate_log = time.perf_counter()
    # Also break the per-step body into its sections so we can see where the
    # time goes (joint read, action read, robot send).
    time_sections = True
    # `proc` isolates the LeRobot action processors (which native teleop does
    # not run) from `send`, so `send` is now the pure CAN motion_control
    # round-trip — directly comparable to teleop's `send`.
    sect = {"obs": 0.0, "act": 0.0, "proc": 0.0, "send": 0.0}

    # Set when the on-loop coroutines must unwind (Ctrl+C): the hot loop now
    # runs on the robot's event loop, so a KeyboardInterrupt on the main thread
    # can't break it directly — it has to exit via this flag before teardown.
    loop_stop = threading.Event()

    def _stopped() -> bool:
        return (stop_event is not None and stop_event.is_set()) or loop_stop.is_set()

    # Box mode's squeeze torque cap (VRTeleopConfig.box_squeeze_torque): the
    # teleop core says which joints run under a per-command spring-torque
    # cap right now, and the robot is told on change only — same as native
    # teleop. The Mantis rig has no arms and no setter, so this is a no-op
    # there.
    caps_applied: dict[Joint, float] | None = None

    def _sync_spring_caps() -> None:
        nonlocal caps_applied
        axol = getattr(robot, "axol", None)
        set_caps = getattr(axol, "set_spring_caps", None)
        if set_caps is not None:
            caps = teleop.spring_caps()
            if caps != caps_applied:
                set_caps(caps)
                caps_applied = caps

    def _clear_spring_caps() -> None:
        # Session end: leave no squeeze cap on the robot object (as native
        # teleop does), whatever state the last tick left.
        nonlocal caps_applied
        set_caps = getattr(getattr(robot, "axol", None), "set_spring_caps", None)
        if set_caps is not None and caps_applied:
            set_caps(None)
        caps_applied = None

    # Worst single-iteration stall and scheduler slip within each window. `gap`
    # is the longest time between consecutive loop iterations (a starved control
    # thread shows up as gaps >> the 1/teleop_hz period); `slip` is how late the
    # loop woke past its absolute deadline. Both isolate "the thread lost the
    # CPU" from "the CAN call itself was slow" — jerk tracks the former.
    max_gap = {"v": 0.0}
    max_slip = {"v": 0.0}
    prev_t0 = {"v": 0.0}
    # Mantis only: worst pose-stream age (tick time minus pose capture time) in the
    # window — transit + playout delay + filter lag, the residual misalignment
    # between what the wrist cameras saw and the pose the row records.
    max_pose_lag = {"v": 0.0}

    def _maybe_log_rate(t0: float) -> None:
        nonlocal last_rate_log, sect
        tick_watchdog.beat()
        loop_times.append(t0)
        if prev_t0["v"]:
            gap = t0 - prev_t0["v"]
            if gap > max_gap["v"]:
                max_gap["v"] = gap
        prev_t0["v"] = t0
        if t0 - last_rate_log < 1.0 or len(loop_times) <= 1:
            return
        span = loop_times[-1] - loop_times[0]
        n = len(loop_times)
        loop_hz = (n - 1) / span if span > 0 else 0.0
        # maxgap/maxslip ("the thread lost the CPU") ride on the INFO line: an
        # average rate hides the single 300 ms gap that discards an episode.
        # Mantis adds the worst pose-stream age in the window.
        if mantis_mode:
            _logger.info(
                "loop: %.1f Hz  vr: %.1f Hz  ik: %.1f Hz  pose_lag: %.0f ms  "
                "maxgap: %.0fms  maxslip: %.0fms",
                loop_hz,
                teleop.vr_hz(),
                teleop.ik_hz(),
                1e3 * max_pose_lag["v"],
                1e3 * max_gap["v"],
                1e3 * max_slip["v"],
            )
            max_pose_lag["v"] = 0.0
        else:
            _logger.info(
                "loop: %.1f Hz  vr: %.1f Hz  ik: %.1f Hz  maxgap: %.0fms  maxslip: %.0fms",
                loop_hz,
                teleop.vr_hz(),
                teleop.ik_hz(),
                1e3 * max_gap["v"],
                1e3 * max_slip["v"],
            )
        # The per-section breakdown stays at DEBUG.
        if time_sections:
            _logger.debug(
                "loop sections (mean ms): obs=%.2f act=%.2f proc=%.2f send=%.2f",
                1e3 * sect["obs"] / n,
                1e3 * sect["act"] / n,
                1e3 * sect["proc"] / n,
                1e3 * sect["send"] / n,
            )
            sect = {"obs": 0.0, "act": 0.0, "proc": 0.0, "send": 0.0}
        loop_times.clear()
        max_gap["v"] = 0.0
        max_slip["v"] = 0.0
        last_rate_log = t0

    def _note_ready(episode: int) -> str:
        """Announce the episode using controls that exist for this source."""
        panel = isinstance(control, _QueueCollectControl)
        if mantis_mode and cfg.mantis_source != "quest":
            message = (
                f"Episode {episode}: Mantis is ready. Keep both trackers live; "
                "squeeze both triggers together, then release both, to engage "
                "at the rigs' pose and start recording"
                + (" (or select Start recording here)." if panel else ".")
                + " While recording: trigger x3 saves, x4 discards."
            )
        elif mantis_mode:
            message = (
                f"Episode {episode}: Mantis is ready. Hold both Quest controllers "
                "at the start pose and press both grip buttons to align; press A "
                "in Quest to start"
                + (" (or select Start recording here)." if panel else ".")
            )
        else:
            message = (
                f"Episode {episode}: robot is at rest pose. Press record on the "
                "VR controller" + (" or select Start recording here." if panel else ".")
            )
        control.note_ready(episode, message)
        return message

    # The outer failure/Stop paths need the active take's evidence even when
    # the episode coroutine cannot return its normal QA result.
    tracking_attempt: list[EpisodeTrackingQuality] = []
    # Set when a take starts recording, cleared once the next episode begins
    # (its arms back at rest). A session error inside that window holds the
    # arms instead of parking them (see _hold_after_session_error).
    take_active = threading.Event()
    # MCAP: arm commands sent this session; the latest is its command_id.
    mcap_commands_sent = [0]
    # Jelly stamps wheel samples and commands on time.monotonic(); the tick
    # ring's clock is perf_counter. Read the offset once: two clock reads per
    # tick wobble it by tens of ns, so one wheel sample came out with a new
    # time every tick and was written 2-5 times.
    perf_minus_monotonic = time.perf_counter() - time.monotonic()

    # The hot control loop runs *on the robot's event loop* (see
    # AxolRobot.event_loop) so motion_control is awaited inline — cooperatively
    # interleaved with CAN telemetry on one thread, exactly like `axol teleop`.
    # The main thread drives the episode lifecycle (dataset writes, rest-pose
    # moves) and blocks on each coroutine until the episode (or reset) finishes.
    async def _episode_loop() -> tuple[
        bool, bool, bool, int, str | None, EpisodeQAStats
    ]:
        recording = False
        capture_ready = False
        rerecord = False
        contact = False
        captured_rows = 0
        capture_failure: str | None = None
        # Per-episode data-quality counters (Mantis mode; see EpisodeQAStats).
        # Reset when recording actually starts so the pre-record phase never
        # pollutes the verdict.
        stats = EpisodeQAStats()
        quality_monitor = EpisodeTrackingQuality(
            required=_strict_lighthouse(cfg, mantis=mantis_mode)
        )
        tracking_attempt[:] = [quality_monitor]

        def live_quality() -> dict[str, Any] | None:
            getter = getattr(teleop, "tracking_quality", None)
            return getter() if callable(getter) else None

        def _check_tracking_quality() -> None:
            if not quality_monitor.required:
                return
            before = len(quality_monitor.faults)
            quality = quality_monitor.update(live_quality(), recording=recording)
            if recording:
                stats.tracking_quality_faults = list(quality_monitor.faults)
                if len(quality_monitor.faults) > before:
                    _logger.error(
                        "Tracking failed — RETAKE REQUIRED: %s",
                        "; ".join(quality_monitor.faults),
                    )
            control.note_tracking_quality(quality)

        # A Mantis row always uses a real tracked TCP and its capture timestamp.
        # Hold that immutable sample across ticks without restamping it; before
        # the first usable engage sample, publish no dataset row at all.
        last_tcp: TCPPoseSnapshot | None = None
        # Newest timestamp handed to the recorder (Mantis): rows must never
        # step backwards, including when a held pose was restamped.
        last_row_ts: float | None = None
        # perf_counter deadline of a panel-started record countdown, or None.
        pending_start: float | None = None
        # Capture-health ack: ~2 s into recording, poll the recorder's row
        # count once and shout if nothing has been captured (a silently dead
        # capture thread otherwise only surfaces at save).
        recording_started_at: float | None = None
        capture_checked = False
        # Engage-edge tracking for the re-engage-while-recording flag.
        was_engaged = teleop.is_engaged()
        # Tracking-phase contact watchdog (opt-in — the threshold defaults
        # to 0 = off): the same sustained-torque trip the guarded return
        # uses, active while the operator drives the arms. A trip ends the
        # loop (third element of the return tuple True); the caller discards
        # any recording and runs the limp contact hold.
        watchdog = (
            ContactWatchdog(vrt_cfg.teleop_torque_threshold)
            if vrt_cfg.teleop_torque_threshold > 0
            else None
        )
        last_robot_act: dict[str, Any] | None = None
        last_dataset_act: dict[str, Any] | None = None
        # The teleop's joint targets for the last tick (MCAP's /joint_command).
        last_command: dict[str, Any] | None = None

        class _TrackingContact(RuntimeError):
            pass

        async def _tracking_tick() -> None:
            """Run one normal teleop tick without consuming boundary events."""
            nonlocal capture_failure, last_robot_act, last_dataset_act
            nonlocal last_tcp, last_row_ts, was_engaged, last_command
            if _stopped() and last_robot_act is not None:
                # Ctrl+C/Stop during recorder startup must drain the bounded
                # worker before teardown, but must not keep following a moving
                # controller while it does so.
                await _hold_tick()
                return
            t0 = time.perf_counter()
            _maybe_log_rate(t0)
            _check_tracking_quality()
            # Keep a recording's trace open after the headset drops tracking:
            # terminate/SAVING may arrive before the outer loop consumes it.
            robot.set_control_trace_active(
                recording or teleop.is_tracking or teleop.is_resetting
            )

            joint_obs = (
                robot.get_gripper_observation()
                if mantis_mode
                else robot.get_joint_observation()
            )
            t_obs = time.perf_counter()
            teleop.send_feedback(joint_obs)
            act = teleop.get_action()
            t_act = time.perf_counter()
            act_processed = teleop_action_proc((act, joint_obs))
            robot_act = robot_action_proc((act_processed, joint_obs))
            dataset_act = (
                robot.gripper_action_to_dataset(act_processed)
                if mantis_mode
                else robot.action_to_dataset(act_processed)
            )
            t_proc = time.perf_counter()
            _sync_spring_caps()
            t_issue = time.perf_counter()
            await robot.send_action_async(robot_act)
            t_send = time.perf_counter()
            sect["obs"] += t_obs - t0
            sect["act"] += t_act - t_obs
            sect["proc"] += t_proc - t_act
            sect["send"] += t_send - t_proc

            # Record the action in the configured action space: identity for
            # joint datasets, FK-to-Cartesian when observe_cartesian is set. The
            # arm is still commanded with the teleop joint targets above, so its
            # motion is unchanged — only the stored representation differs.
            #
            # Row timestamp: on the robot the loop tick is correct (state and
            # image both describe the physical robot at t0). On the Mantis the
            # pose stream *is* the plant's ground truth, so the row is stamped
            # with the pose's capture time — the moment the hand was actually
            # there — keeping it on the same capture timeline as the camera
            # exposure timestamps.
            row_ts = t0
            pose_ts: float | None = None
            if mantis_mode:
                # Pose and host capture time are one immutable sample. Reading
                # them through separate accessors could straddle an IK publish
                # and stamp pose N+1 with pose N's timestamp. While engaged on
                # a managed tracker this is the calibrated tracker pose at its
                # own capture time, not the IK path's older processed pose.
                tcp_snapshot = teleop.recording_pose_snapshot()
                if _newer_pose(tcp_snapshot, last_tcp):
                    last_tcp = tcp_snapshot
                pose_ts = last_tcp.pose_host_ts if last_tcp is not None else None
                if pose_ts is not None:
                    row_ts = pose_ts
                    lag = t0 - pose_ts
                    if lag > _QA_STALE_POSE_S and not quality_monitor.required:
                        # Standard policy, as before strict Lighthouse
                        # checks: while no fresh sample arrives (tracking
                        # lost, disengaged), keep rows on the control clock
                        # so camera exposures stay paired, and let the QA
                        # gate judge the stale/untracked ticks. Strict never
                        # restamps a held pose; its retake latch decides.
                        row_ts = t0
                    if lag > max_pose_lag["v"]:
                        max_pose_lag["v"] = lag
                    if recording and lag > stats.max_pose_lag_s:
                        stats.max_pose_lag_s = lag
                # Overwrite the EE dims of both the state and the action with
                # the tracked ground-truth TCP pose: on the rig the tracker
                # (not IK-solved virtual joints roundtripped through FK) is
                # where the gripper physically is, and training must not
                # inherit filter/solver artifacts. Grippers stay as-is —
                # measured feedback in the state, commanded in the action.
                # Measured values (the grippers) as of the pose capture, not
                # the later control tick.
                joint_obs = _row_observation(robot, joint_obs, pose_ts)
                if last_tcp is not None:
                    joint_obs = dict(joint_obs)
                    dataset_act = dict(dataset_act)
                    for keys, pose in (
                        (_LEFT_EE_KEYS, last_tcp.left),
                        (_RIGHT_EE_KEYS, last_tcp.right),
                    ):
                        pose6 = [
                            *pose[:3],
                            *quat_xyzw_to_rotvec(np.asarray(pose[3:7])),
                        ]
                        joint_obs.update(zip(keys, pose6))
                        dataset_act.update(zip(keys, pose6))

            last_robot_act = robot_act
            last_dataset_act = dataset_act
            last_command = act_processed
            if not mantis_mode:
                _publish_row(joint_obs, dataset_act, act_processed, row_ts, t_issue)
            elif (
                last_tcp is not None
                and pose_ts is not None
                and (last_row_ts is None or row_ts >= last_row_ts)
            ):
                # A fresh capture after a restamped hold is older than the
                # hold's last row; skip it until capture time passes it.
                recorder.publish(joint_obs, dataset_act, row_ts)
                last_row_ts = row_ts

            # Per-episode QA counters (Mantis only — encoder-FK poses can't go
            # stale). Held TCPs retain their last capture timestamp; a
            # re-engage re-fits the world→base transform and shifts the frame
            # of every later row.
            if mantis_mode and recording and capture_ready:
                stats.total_frames += 1
                engaged = teleop.is_engaged()
                if not engaged:
                    stats.disengaged_frames += 1
                elif not was_engaged:
                    stats.reengaged_while_recording = True
                was_engaged = engaged
                if not all(teleop.tracking_sides().values()):
                    stats.untracked_frames += 1
                if not all(teleop.trigger_sides().values()):
                    stats.trigger_loss_frames += 1
                if pose_ts is None or t0 - pose_ts > _QA_STALE_POSE_S:
                    stats.stale_frames += 1
                if last_tcp is not None and last_tcp.out_of_reach:
                    if stats.out_of_reach_frames == 0:
                        _logger.warning(
                            "Mantis: %s hand is beyond Axol's reach (> %.2f m "
                            "from the shoulder) — the robot cannot follow this "
                            "part of the episode on replay.",
                            "/".join(last_tcp.out_of_reach),
                            _reach_soft_start_m(cfg),
                        )
                    stats.out_of_reach_frames += 1

            # start_episode resets the subprocess's dedicated error pipe on a
            # worker thread. Do not inspect that pipe from this event-loop
            # heartbeat until the start transaction has completed.
            lost = _tracking_lost(teleop)
            if lost is not None:
                note_faulted = getattr(control, "note_faulted", None)
                if note_faulted is not None:
                    note_faulted(
                        _TRACKING_LOST_PANEL.get(lost, _TRACKING_LOST_PANEL["ik"])
                    )
            if recording and capture_ready:
                capture_error = recorder.poll_capture_error()
                if capture_error is not None:
                    capture_failure = str(capture_error)
                    return
                if lost is not None:
                    # The arms can't follow the operator any more: the rest
                    # of this take would record still (or limp) arms.
                    capture_failure = _TRACKING_LOST_REASONS.get(
                        lost, "tracking stopped"
                    )
                    return

            if watchdog is not None:
                tripped = watchdog.update(robot.torque_residuals())
                if tripped is not None:
                    joint, residual = tripped
                    _logger.warning(
                        "teleop contact: %s torque residual %.1f exceeds %.1f — going limp",
                        joint,
                        residual,
                        vrt_cfg.teleop_torque_threshold,
                    )
                    raise _TrackingContact

        async def _hold_tick() -> None:
            """Refresh the last command while recorder/gate shutdown blocks."""
            if last_robot_act is None or last_dataset_act is None:
                return
            t0 = time.perf_counter()
            _maybe_log_rate(t0)
            robot.set_control_trace_active(True)
            joint_obs = (
                robot.get_gripper_observation()
                if mantis_mode
                else robot.get_joint_observation()
            )
            teleop.send_feedback(joint_obs)
            _sync_spring_caps()
            t_issue = time.perf_counter()
            await robot.send_action_async(last_robot_act)
            # Capture is already being stopped on the worker thread. Publishing
            # keeps the nearest-state history fresh for any final in-flight AU.
            if mantis_mode:
                _publish_mantis_boundary(joint_obs)
            else:
                _publish_row(joint_obs, last_dataset_act, last_command, t0, t_issue)

        def _publish_row(
            joint_obs: dict[str, Any],
            dataset_act: dict[str, Any],
            command: dict[str, Any] | None,
            ts: float,
            issued: float,
        ) -> None:
            # LeRobot gets the dataset row; MCAP gets the tick ring's columns
            # (commanded joints and when they were sent, headset input, Jelly),
            # see recording.mcap.
            if mcap_mode:
                mcap_commands_sent[0] += 1
                axol = getattr(robot, "axol", None)
                limp = getattr(axol, "limp", None)
                recorder.publish(
                    pack_tick(
                        command,
                        teleop.latest_vr_frame(),
                        teleop.jelly,
                        perf_minus_monotonic=perf_minus_monotonic,
                        command_id=mcap_commands_sent[0],
                        issue_t=issued,
                        arm_mode="gravity_compensation" if limp else "impedance",
                        # The core reports when it applies these (see rt.link).
                        target_seqs=getattr(axol, "last_target_seqs", None),
                        head=teleop.head,
                    ),
                    {},
                    ts,
                )
            else:
                recorder.publish(_with_extras(joint_obs), dataset_act, ts)

        def _with_extras(observation: dict[str, Any]) -> dict[str, Any]:
            # Jelly's and the head's readings ride along with the arm state
            # into their own observation.* columns.
            for reader in (jelly_state, head_state):
                if reader is not None:
                    observation = {**observation, **reader.read()}
            return observation

        def _publish_mantis_boundary(gripper_obs: dict[str, Any]) -> None:
            # Closing capture may still consume final camera exposures. Their
            # pose must stay on its real timeline; an idle/held tick must not
            # invent fresh TCP data or silently switch back to virtual FK.
            nonlocal last_row_ts
            if last_tcp is None or last_tcp.pose_host_ts is None:
                return
            row_ts = last_tcp.pose_host_ts
            now = time.perf_counter()
            if now - row_ts > _QA_STALE_POSE_S and not quality_monitor.required:
                # Standard policy: same control-clock hold as the take.
                row_ts = now
            if last_row_ts is not None and row_ts < last_row_ts:
                return
            last_row_ts = row_ts
            observation = dict(gripper_obs)
            for keys, pose in (
                (_LEFT_EE_KEYS, last_tcp.left),
                (_RIGHT_EE_KEYS, last_tcp.right),
            ):
                pose6 = [*pose[:3], *quat_xyzw_to_rotvec(np.asarray(pose[3:7]))]
                observation.update(zip(keys, pose6))
            recorder.publish(observation, last_dataset_act, row_ts)

        async def _idle_tick() -> None:
            """Mantis boundary tick: publish state, command nothing.

            The handheld grippers are torquing off in parallel with the
            recorder close, so re-sending the last gripper target here would
            fight that. Publishing keeps the nearest-state history fresh for
            any final in-flight AU.
            """
            if last_dataset_act is None:
                return
            t0 = time.perf_counter()
            _maybe_log_rate(t0)
            joint_obs = robot.get_gripper_observation()
            teleop.send_feedback(joint_obs)
            _publish_mantis_boundary(joint_obs)

        def _start_capture() -> None:
            recorder.start_episode(task)
            if relay is not None:
                relay.set_raw_enabled(True)

        def _finish_capture() -> tuple[int, str | None]:
            try:
                try:
                    # Freeze the buffer; when the take ended on the trigger
                    # x3 gesture, also drop the rows captured after its first
                    # click began so the clicks stay out of the dataset.
                    return recorder.finish_episode(trim_after=stats.end_t_host), None
                except RecorderCaptureError as exc:
                    return 0, str(exc)
            finally:
                # A relay-close failure is a camera lifecycle failure, not an
                # episode rejection. Let it override the recoverable capture
                # result so the session cannot continue with an open branch.
                if relay is not None:
                    relay.set_raw_enabled(False)

        async def _start_recording() -> bool:
            """Enable Mantis grippers, then start capture for this take.

            Raises ``_TrackingContact`` when the contact watchdog trips during
            the recorder start transaction (the caller ends the take).
            """
            nonlocal recording, capture_ready, stats, recording_started_at
            nonlocal capture_checked, was_engaged
            lost = _tracking_lost(teleop)
            if lost is not None:
                # The headset shows the alert. Say it on the panel too: a
                # take now would record arms that can't follow the operator.
                reason = _TRACKING_LOST_REASONS.get(lost, "tracking stopped")
                _reject_take(
                    f"Cannot start recording: {reason}. Stop the session and "
                    "start it again."
                )
                teleop.send_feedback_state(VRState.DATA_COLLECTION)
                return False
            if quality_monitor.required and not quality_ready(live_quality()):
                quality = quality_monitor.update(live_quality(), recording=False)
                control.note_tracking_quality(quality)
                _logger.warning(
                    "Cannot start: restore live Lighthouse tracking checks."
                )
                return False
            if mantis_mode:
                tracking = teleop.tracking_sides()
                if not all(tracking.values()):
                    missing = ", ".join(
                        side for side, live in tracking.items() if not live
                    )
                    _logger.info(
                        "Cannot start recording: live tracking is missing for "
                        f"{missing}. Restore visibility/SLAM tracking and try again."
                    )
                    return False
                triggers = teleop.trigger_sides()
                if not all(triggers.values()):
                    missing = ", ".join(
                        side for side, live in triggers.items() if not live
                    )
                    _logger.info(
                        "Cannot start recording: the Mantis trigger heartbeat is "
                        f"missing for {missing}. Restore the CAN connection, "
                        "release both triggers, re-align, and try again."
                    )
                    return False
                if not teleop.is_engaged():
                    # Reachable from the control panel's Start button: the
                    # trigger start gesture engages before it opens the take.
                    _logger.info(
                        "Cannot start recording: Mantis is not engaged. Squeeze "
                        "both triggers together, then release both, to engage "
                        "and start recording."
                    )
                    return False
                _logger.info("Preparing Mantis grippers.")
                enable_task = asyncio.create_task(robot.enable_grippers_async())
                while not enable_task.done() and not _stopped():
                    await asyncio.sleep(0.05)
                if _stopped():
                    # Calibration is the only autonomous Mantis gripper move.
                    # Stop must interrupt its sweep instead of waiting for all
                    # hard-stop steps and CAN retries to finish.
                    enable_task.cancel()
                    try:
                        await enable_task
                    except asyncio.CancelledError:
                        pass
                    finally:
                        await robot.disable_grippers_async()
                    return False
                await enable_task
                # The hard-stop calibration above can take seconds. Inputs
                # that were valid before it began may have dropped and forced
                # a disengage meanwhile; never open the recorder on that stale
                # preflight result.
                tracking = teleop.tracking_sides()
                triggers = teleop.trigger_sides()
                engaged = teleop.is_engaged()
                if (
                    not all(tracking.values())
                    or not all(triggers.values())
                    or not engaged
                ):
                    failures: list[str] = []
                    if not all(tracking.values()):
                        failures.append("tracker visibility/SLAM tracking changed")
                    if not all(triggers.values()):
                        failures.append("a trigger CAN heartbeat dropped")
                    if not engaged:
                        failures.append("Mantis disengaged")
                    await robot.disable_grippers_async()
                    _note_ready(episode_idx + 1)
                    _logger.info(
                        "Cannot start recording: "
                        + "; ".join(failures)
                        + " while the grippers were preparing. Restore both "
                        "inputs, then squeeze both triggers together and "
                        "release to try again."
                    )
                    return False
            if _stopped():
                if mantis_mode:
                    await robot.disable_grippers_async()
                return False
            if head_state is not None and head_state.fault is not None:
                # A stopped head has no fresh angles to record.
                _logger.error(
                    "Cannot start recording: the head stopped (%s). Stop, fix the "
                    "head and start again, or turn off Record head.",
                    head_state.fault,
                )
                return False
            if quality_monitor.required:
                # Recheck after gripper preparation, then include the whole
                # recorder-start transaction in the fault latch.
                current_quality = live_quality()
                if not quality_ready(current_quality):
                    await robot.disable_grippers_async()
                    control.note_tracking_quality(
                        quality_monitor.update(current_quality, recording=False)
                    )
                    return False
                quality_monitor.begin(current_quality)
            recording = True
            take_active.set()
            # From here until the take is over every tick must publish
            # state on time: hold cyclic GC (the previous take's garbage
            # was swept between episodes, so no up-front sweep) and arm the
            # tick watchdog so a stall is attributed, not just detected.
            take_gc.begin(collect=False)
            tick_watchdog.resume()
            if jelly_state is not None:
                # Record Jelly: restart the wheel angles near zero for this
                # episode. Zero before capture opens, so no recorded row can
                # pair with a reading from before the reset; the recorder then
                # shifts the saved rows so the first one is exactly zero.
                jelly_state.zero_wheels()
            # Arm recorder cutoffs before opening the shared-timestamp
            # dataset valves. Both calls can wait for transport boundaries,
            # so run them off-loop while normal teleop ticks continue
            # feeding the Rust target watchdog. ``recording`` is already True:
            # a contact trip in here ends the take through the normal finish
            # path (which also closes the relay branch and torques the Mantis
            # grippers off), and any other failure unwinds the session, whose
            # teardown covers the same.
            await run_blocking_with_control_ticks(
                _start_capture,
                _tracking_tick,
                teleop_interval,
                drain_tick=_idle_tick if mantis_mode else _guard_gravity_step,
            )
            capture_ready = True
            stats = EpisodeQAStats()
            stats.tracking_quality_faults = list(quality_monitor.faults)
            recording_started_at = time.perf_counter()
            capture_checked = False
            was_engaged = teleop.is_engaged()
            control.note_recording()
            _logger.info("Recording started.")
            # Reflect the recording state on the headset HUD (no-op for the
            # VR-initiated start, where the headset already switched itself).
            teleop.send_feedback_state(VRState.RECORDING)
            return True

        # Absolute-deadline pacing (mirrors `axol teleop`): late wakeups are
        # corrected on the next cycle instead of stretching the command interval.
        # Regular command timing matters because motion_control derives its
        # velocity feedforward by differentiating commanded positions, so a
        # jittery interval shows up as jerk.
        deadline = time.perf_counter()
        while not _stopped():
            # A reset playing outside a recording — the startup move at
            # session start, or a reset press during the pre-record phase —
            # runs through the same guarded engine as the post-episode
            # return, so *every* rest move yields on contact. (During a
            # recording the trajectory streams through the normal path: the
            # discard flow consumes its reset press, and a headset-exit
            # reset mid-take is deliberately left as-is.)
            if not recording and teleop.is_resetting:
                robot.set_control_trace_active(True)
                try:
                    await _guarded_return()
                finally:
                    robot.set_control_trace_active(False)
                # A contact hold during that move left the panel on the
                # "contact" phase, and nothing else re-announces this phase
                # until the next episode — the outer loop only runs
                # note_ready before the episode starts.
                _note_ready(episode_idx + 1)
                deadline = time.perf_counter()
                prev_t0["v"] = 0.0
                continue
            deadline += teleop_interval
            try:
                await _tracking_tick()
            except _TrackingContact:
                contact = True
                break
            if capture_failure is not None:
                # The capture thread has already stopped. End the take now
                # instead of letting the operator finish an episode that is
                # guaranteed to be discarded.
                teleop.send_feedback_state(VRState.SAVING)
                break

            # Capture-health ack: recorder.start_episode has no feedback, so
            # ~2 s in, check that rows are actually landing (one cheap
            # round-trip; a dead capture thread otherwise stays silent until
            # save).
            if (
                recording
                and not capture_checked
                and recording_started_at is not None
                and time.perf_counter() - recording_started_at >= 2.0
            ):
                capture_checked = True
                try:
                    rows = recorder.frame_count()
                except Exception as exc:  # noqa: BLE001 - check is advisory
                    _logger.warning("capture health check failed: %s", exc)
                    rows = -1
                if rows == 0:
                    _logger.info(
                        "WARNING: recording for 2 seconds but the recorder "
                        "has captured zero rows — check the cameras and the "
                        "recorder log."
                    )

            # Merge the two episode-control sources: VR headset state
            # transitions and (when serving) web-panel queue commands.
            events = teleop.get_teleop_events()
            panel_cmd = control.poll_command()

            # Panel-driven start (headset off): a Start click opens a short
            # countdown — mirroring the in-headset one, so the operator can
            # pick the controllers back up — and a second click cancels it.
            # The VR record button stays immediate (the headset app already
            # ran its own countdown before flipping to RECORDING).
            if not recording and panel_cmd == "start":
                if pending_start is None:
                    pending_start = time.perf_counter() + _PANEL_START_COUNTDOWN_S
                    control.note_countdown(pending_start)
                    _logger.info(
                        f"Recording starts in {_PANEL_START_COUNTDOWN_S:.0f} seconds."
                    )
                else:
                    pending_start = None
                    _note_ready(episode_idx + 1)
                    _logger.info("Recording start cancelled.")
            start_requested = events.get("start_recording") or (
                pending_start is not None and time.perf_counter() >= pending_start
            )

            if start_requested and not recording:
                pending_start = None
                try:
                    started = await _start_recording()
                except _TrackingContact:
                    contact = True
                    break
                if not started:
                    return recording, rerecord, False, 0, None, stats
                # Gripper prep / recorder start can take a while. Re-anchor
                # absolute pacing so the hot loop does not try to "catch up"
                # that gap with a burst of CAN commands and recorder publications.
                deadline = time.perf_counter()
                prev_t0["v"] = 0.0
                continue

            # The episode outcome comes from the VR record button (terminate →
            # save, reset+record → discard) or the panel's Save / Discard
            # buttons — whichever arrives first. A panel press has to move the
            # headset itself, since its own state machine never saw the press:
            # SAVING blocks its controls until the write completes, while a
            # discard writes nothing and goes straight back to DATA_COLLECTION
            # — the states the equivalent A→A / X→X presses leave it in.
            if recording and panel_cmd in ("s", "r"):
                rerecord = panel_cmd == "r"
                # A discard that may be kept as a failure episode blocks the
                # headset like a save; the main loop sends it back to ready if
                # there turns out to be nothing to keep.
                teleop.send_feedback_state(
                    VRState.DATA_COLLECTION
                    if rerecord and not keep_discards
                    else VRState.SAVING
                )
                break
            if events[TeleopEvents.TERMINATE_EPISODE]:
                if events.get(TeleopEvents.FAILURE):
                    _logger.info("Episode ended as failure.")
                    stats.outcome = "failure"
                else:
                    _logger.info("Episode ended successfully.")
                    # A trigger-gesture end names when the first click began;
                    # the recorder cuts the take there (see stop_capture).
                    stats.end_t_host = events.get("episode_end_t_host")
                teleop.send_feedback_state(VRState.SAVING)
                break
            if events[TeleopEvents.RERECORD_EPISODE]:
                rerecord = True
                if keep_discards:
                    # The headset went back to ready on its own; block it
                    # until the take is saved, as for the panel's Discard.
                    teleop.send_feedback_state(VRState.SAVING)
                break

            await asyncio.sleep(max(0.0, deadline - time.perf_counter()))
            slip = time.perf_counter() - deadline
            if slip > max_slip["v"]:
                max_slip["v"] = slip

        # A fault may arrive while the last send_action or recorder-start
        # await yields, immediately before Save/Stop ends the loop. Account
        # for it before freezing the last command and beginning shutdown.
        # Boundary ticks only publish that frozen command; subsequent tracker
        # loss while the operator sets the rigs down is outside the take.
        _check_tracking_quality()
        # A capture fault ended the take under the operator: go limp now, as
        # for contact, rather than hold the last tracked target while the
        # capture closes (see _take_ended_on_fault).
        # Not when tracking is lost for good: a limp core is limp whatever is
        # sent, and with the IK worker gone the arms keep holding, since
        # nothing could re-sync the stale target to hand-guided arms.
        go_limp = contact or (
            _take_ended_on_fault(
                recording=recording,
                capture_failure=capture_failure,
                mantis_mode=mantis_mode,
            )
            and _tracking_lost(teleop) is None
        )
        if go_limp:
            # The limp hold that follows ticks through the gravity step, which
            # carries no heartbeat: stop judging the tick now.
            tick_watchdog.suspend()
        # The episode is over the moment the loop breaks. On the Mantis start
        # torque-off immediately, in parallel with freezing the recorder: a
        # wedged camera read must never keep the grippers powered while the
        # capture close waits. Nothing commands the grippers meanwhile (the
        # boundary tick below only publishes state).
        disable_task = (
            asyncio.create_task(robot.disable_grippers_async()) if mantis_mode else None
        )
        try:
            if recording:
                # A contact or fault abort must never resume the last tracked
                # target while the bounded capture close drains. Keep the arm
                # limp instead; normal episode ends refresh the frozen command
                # pose.
                if mantis_mode:
                    boundary_tick = _idle_tick
                    drain_tick = _idle_tick
                else:
                    boundary_tick = _guard_gravity_step if go_limp else _hold_tick
                    drain_tick = _guard_gravity_step
                (
                    captured_rows,
                    finish_capture_failure,
                ) = await run_blocking_with_control_ticks(
                    _finish_capture,
                    boundary_tick,
                    teleop_interval,
                    drain_tick=drain_tick,
                )
                if finish_capture_failure is not None:
                    capture_failure = capture_failure or finish_capture_failure
        finally:
            if disable_task is not None:
                await disable_task
        tick_watchdog.suspend()
        if recording and quality_monitor.required:
            # Finish can wait for camera/encoder shutdown. Preserve the fault
            # history of the captured interval; recovery cannot clear it.
            stats.tracking_quality_faults = list(quality_monitor.faults)
            stats.tracking_quality_report = quality_monitor.report()
        return recording, rerecord, contact, captured_rows, capture_failure, stats

    # Guarded return-to-rest: the sequencing (torque watchdog, gravity-comp
    # fallback, reset-press retry) lives in the shared engine
    # (VRTeleopCore.guarded_return — the same one native `axol teleop` runs),
    # bound here to this flow's robot, processors, and headset states.
    vrt_cfg = cfg.teleop_config.vr_teleop_config

    async def _guard_send_step() -> None:
        joint_obs = robot.get_joint_observation()
        act = teleop.get_action()
        _sync_spring_caps()  # lifts the squeeze cap: the core caps nothing mid-reset
        await robot.send_action_async(robot_action_proc((act, joint_obs)))

    async def _guard_gravity_step() -> None:
        await robot.gravity_compensate_async(kd=vrt_cfg.reset_gravity_comp_kd)

    def _guard_on_contact() -> None:
        # The headset may still be in SAVING (which blocks the reset button)
        # when contact trips, so unblock it. The panel needs telling too: it
        # would otherwise keep showing the phase the move started from
        # ("Saving…", which has no buttons) for as long as the hold lasts.
        teleop.send_feedback_state(VRState.DATA_COLLECTION)
        control.note_contact()

    def _guard_hold_tick() -> None:
        # Recording can't start while the arms are limp: answer a start press
        # (VR record button or the panel's Start) by snapping the headset back
        # to DATA_COLLECTION. Draining the panel queue here also keeps a click
        # from leaking into the next episode's countdown.
        events = teleop.get_teleop_events()
        panel_cmd = control.poll_command()
        if panel_cmd == "continue":
            # The hold only ends on a latched reset, so a headset-off session
            # (or one whose operator has the headset off their face) would
            # otherwise have no way out of it but Stop.
            teleop.request_reset()
        elif events.get("start_recording") or panel_cmd == "start":
            teleop.send_feedback_state(VRState.DATA_COLLECTION)
            _logger.info("Press reset to return to rest before recording.")
        if teleop.reset_pending:
            # Latched, from either input — the hold exits on the next cycle
            # and replans, so stop offering the panel a button for it.
            control.note_returning()

    async def _guarded_return() -> None:
        """Play the pending reset guarded; await on the robot's event loop."""
        await teleop.guarded_return(
            send_step=_guard_send_step,
            gravity_step=_guard_gravity_step,
            torque_residuals=robot.torque_residuals,
            reset_command_state=robot.reset_command_state,
            get_positions=lambda: robot.positions,
            stopped=_stopped,
            announce=_logger.info,
            on_contact=_guard_on_contact,
            hold_tick=_guard_hold_tick,
        )

    async def _return_home_loop() -> None:
        """Post-episode return: request the reset, then play it guarded."""
        _logger.info("Returning to rest pose.")
        robot.set_control_trace_active(True)
        try:
            teleop.request_reset()
            await _guarded_return()
        finally:
            robot.set_control_trace_active(False)

    async def _park_before_disconnect(abort: threading.Event) -> str:
        """Teardown park: rest, then zero, bounded and unattended.

        The session has already stopped by the time this runs, so each leg
        is bounded and none of the operator hooks are offered: there is
        nobody left at the headset or the panel to answer a contact hold, so
        a contact trip ends the park at once instead of holding limp until
        the deadline, with the arms holding where they stopped. The
        sequencing is the orchestrator shared with native ``axol teleop``
        (:mod:`almond_axol.teleop.shutdown`).
        """
        return await teleop.park_arms(
            park_to_zero=bool(vrt_cfg.park_to_zero),
            send_step=_guard_send_step,
            gravity_step=_guard_gravity_step,
            torque_residuals=robot.torque_residuals,
            reset_command_state=robot.reset_command_state,
            get_positions=lambda: robot.positions,
            announce=_logger.info,
            abort=abort.is_set,
        )

    def _fault_on_hold() -> None:
        # As _guard_on_contact, for a take a capture fault ended: unblock the
        # headset's reset button and put the panel on the limp phase.
        teleop.send_feedback_state(VRState.DATA_COLLECTION)
        control.note_fault_hold()

    async def _contact_hold_loop(reason: str = "contact") -> None:
        """Hold limp until reset, then return to rest guarded.

        ``reason`` is ``"contact"`` (the tracking contact watchdog tripped) or
        ``"fault"`` (a capture fault ended the take, see
        :func:`_take_ended_on_fault`); it picks the prompts. The hold leaves
        the operator's reset press latched, so the guarded return that
        follows plans from wherever the arms were hand-guided; on a stopped
        hold nothing is latched and the return is skipped.
        """
        robot.set_control_trace_active(True)
        try:
            await teleop.contact_hold(
                gravity_step=_guard_gravity_step,
                reset_command_state=robot.reset_command_state,
                get_positions=lambda: robot.positions,
                stopped=_stopped,
                announce=_logger.info,
                on_contact=_fault_on_hold if reason == "fault" else _guard_on_contact,
                hold_tick=_guard_hold_tick,
                reason=reason,
            )
            if teleop.is_resetting:
                await _guarded_return()
        finally:
            robot.set_control_trace_active(False)

    def _drain_robot_future(fut: Any) -> None:
        """Wait through repeated Ctrl+C until an on-robot coroutine is done.

        Recorder boundary helpers deliberately keep their heartbeat alive until
        their bounded worker finishes. Cancelling after an arbitrary timeout
        would let that heartbeat race robot.disconnect() during teardown.
        """
        while True:
            try:
                fut.result()
                return
            except KeyboardInterrupt:
                # A second Ctrl+C still must not make concurrent motor commands
                # and teardown possible. The hardware e-stop remains immediate.
                continue
            except BaseException:
                # The coroutine is done and its caller's original exception
                # remains primary; only command quiescence matters here.
                return

    def _run_on_robot_loop(coro: Any) -> Any:
        """Run ``coro`` on the robot's event loop and block until it returns.

        On Ctrl+C, signal the coroutine to unwind and wait for it to finish so
        it stops commanding the robot before teardown, then re-raise.
        """
        fut = asyncio.run_coroutine_threadsafe(coro, robot.event_loop)
        try:
            return fut.result()
        except KeyboardInterrupt as interrupted:
            loop_stop.set()
            _drain_robot_future(fut)
            raise interrupted

    def _disable_mantis_grippers() -> None:
        """Leave the handheld grippers torque-off between collection takes."""
        if mantis_mode:
            _run_on_robot_loop(robot.disable_grippers_async())

    def _discard_episode() -> None:
        """Drop the buffered take; a failed discard is logged, not fatal.

        The recorder's discard also cancels the streaming encoder, which can
        refuse when a camera writer will not stop. The recorder stays usable
        (it retries that cleanup on the next start), so one stubborn discard
        must not unwind the whole session.
        """
        try:
            recorder.cancel_episode()
        except RuntimeError as exc:
            _logger.error("episode discard failed; continuing: %s", exc)

    def _reject_take(reason: str) -> None:
        """Log a discarded or refused take and keep it on the panel.

        The headset and the panel otherwise return to their ready state, so
        without this a rejected take looked exactly like a saved one.
        """
        _logger.warning(reason)
        control.note_rejected(reason)

    def _save_take(*, failure: bool = False) -> bool:
        """Write the just-ended take as an episode; False if it was refused.

        ``failure`` marks an operator discard kept as an ``outcome: failure``
        episode (MCAP only): the operator's episode notes stay in the panel
        for the retake, as they do for a deleted discard.
        """
        nonlocal episodes_recorded
        # The panel's per-episode metadata (MCAP episodes only).
        give = getattr(recorder, "set_episode_metadata", None)
        take = getattr(control, "episode_metadata", None)
        if give is not None and take is not None:
            give(take())
        try:
            recorder.save_episode()
        except RecorderDatasetSaveError:
            # The commit phase began and the writer state is uncertain:
            # nothing per-episode can recover this, unwind the session.
            raise
        except RuntimeError as exc:
            # A per-episode refusal (capture fault, encoder frame drops,
            # a video segment that would not mux): the recorder has
            # discarded the take and is still usable, so keep the session
            # up like collect-dagger does instead of tearing everything
            # down over one lost episode. Durability failures are a
            # different type (EpisodeDurabilityError) and still unwind.
            _reject_take(f"Episode {episode_idx + 1} was NOT saved: {exc}")
            return False
        # The serve unit records as root into the operator's home; hand the
        # tree back after every save so a crash never leaves a root-owned
        # dataset behind (no-op off the root service).
        restore_dataset_ownership(dataset_root)
        episodes_recorded += 1
        if failure:
            # getattr: a downstream package may hand in its own control.
            (getattr(control, "note_saved_failure", None) or control.note_saved)()
        else:
            control.note_saved()
        return True

    def _wrap_up_episode(
        recording: bool,
        rerecord: bool,
        captured_rows: int,
        capture_failure: str | None,
        tracking_reason: str | None = None,
        *,
        save_as_failure: bool = False,
    ) -> None:
        """Save or discard the just-ended episode and announce the result.

        ``save_as_failure``: the operator discarded this take and it is kept
        as an ``outcome: failure`` episode instead (see
        ``CollectDataConfig.save_discards_as_failure``). The caller decides
        it, since the panel's saving state depends on it too.
        """
        if capture_failure is not None and tracking_reason is not None:
            _reject_take(
                f"Episode {episode_idx + 1} was not saved: {tracking_reason}; "
                "the camera frames after it had no tracked pose to pair with. "
                "Record it again."
            )
            _discard_episode()
        elif capture_failure is not None:
            _reject_take(
                f"Episode {episode_idx + 1} was not saved: camera capture "
                f"failed ({capture_failure})."
            )
            # finish_episode already joined capture and cleared the rejected
            # buffer. cancel_episode is an idempotent lifecycle reset and also
            # covers a future recorder implementation that reports the live
            # poll before its finish reply carries the same rejection.
            _discard_episode()
        elif rerecord and save_as_failure:
            # Reached only with a clean capture (the branches above) and
            # recorded rows (the caller's condition).
            _logger.info("Saving the discarded episode as a failure…")
            recorder.set_outcome("failure")
            if _save_take(failure=True):
                _logger.info(
                    f"Saved discarded episode {recorder.episode_count()} as a "
                    f"failure ({episodes_recorded} this session)."
                )
        elif rerecord:
            _logger.info("Re-recording episode.")
            if recording:
                _discard_episode()
        elif recording and captured_rows == 0:
            # An operator can end the take before the encoded readers have
            # produced row zero.  That is a valid empty take, not a session
            # failure; LeRobot's save_episode intentionally rejects it.
            _logger.info("No frames were captured this episode; discarding.")
            _reject_take("No frames were captured in this take.")
            _discard_episode()
        elif recording:
            _logger.info("Saving episode…")
            if _save_take():
                _logger.info(
                    f"Saved episode {recorder.episode_count()} "
                    f"({episodes_recorded} this session)."
                )
        else:
            _logger.info("Episode ended before recording started, skipping.")

    session_error: BaseException | None = None
    try:
        # Keep the relay's dataset branch closed until an episode records. This
        # lives inside the cleanup scope because an acknowledged camera-gate
        # failure is surfaced synchronously.
        if relay is not None:
            relay.set_raw_enabled(False)

        if not mantis_mode:
            # Lets the control panel ask what to do with the arms at Stop
            # (park, hold, or gravity comp) while they are away from rest.
            register_arms_probe(lambda: bool(teleop.is_resetting or not teleop.at_rest))

        while not _stopped():
            # The previous take is wrapped up and its arms are back at rest:
            # an error from here on parks them as usual.
            take_active.clear()
            # Arms at rest, nothing recording: sweep the garbage the previous
            # take deferred (a no-op before the first take). This is the one
            # place a multi-hundred-ms stop-the-world pass costs nothing.
            take_gc.end()
            episode_idx = recorder.episode_count()
            # Surface the (1-based) episode number in the headset HUD so the
            # operator can see which episode they're about to record. The panel
            # gets the same readout (plus the Start button) through the
            # control's snapshot.
            teleop.send_feedback_episode(episode_idx + 1)
            _logger.info(_note_ready(episode_idx + 1))
            progress.ready()

            try:
                (
                    recording,
                    rerecord,
                    contact,
                    captured_rows,
                    capture_failure,
                    qa,
                ) = _run_on_robot_loop(_episode_loop())
                if mcap_mode and recording:
                    recorder.set_outcome(qa.outcome)
            except BaseException as exc:
                _preserve_interrupted_tracking_attempt(
                    tracking_attempt,
                    dataset_root,
                    episode_index=episode_idx,
                    reason=f"Collection failed: {type(exc).__name__}: {exc}",
                    termination="error",
                    setup_validation=getattr(
                        cfg, "_lighthouse_validation_report", None
                    ),
                )
                # A failure after a recording start must not leave the handheld
                # grippers powered while the rest of collection unwinds.
                try:
                    _disable_mantis_grippers()
                except Exception:
                    _logger.exception(
                        "failed to disable Mantis grippers after episode error"
                    )
                raise

            if _stopped():
                if recording:
                    _preserve_interrupted_tracking_attempt(
                        tracking_attempt,
                        dataset_root,
                        episode_index=episode_idx,
                        reason="Collection stopped before the take was saved.",
                        termination="stopped",
                        setup_validation=getattr(
                            cfg, "_lighthouse_validation_report", None
                        ),
                        captured_rows=captured_rows,
                    )
                    _discard_episode()
                break

            if contact:
                # The tracking contact watchdog tripped: an in-flight episode
                # is unusable (the arms went limp mid-take), so discard it,
                # then run the limp hold + guarded return on the robot loop.
                if recording:
                    _discard_episode()
                    _logger.info("Episode discarded (contact).")
                    _reject_take("Contact interrupted the take and disengaged control.")
                _run_on_robot_loop(_contact_hold_loop())
                # Drain VR events fired during the hold/return, then unblock
                # the headset for the next take.
                teleop.get_teleop_events()
                teleop.send_feedback_state(VRState.DATA_COLLECTION)
                continue

            if _take_ended_on_fault(
                recording=recording,
                capture_failure=capture_failure,
                mantis_mode=mantis_mode,
            ):
                # A capture fault (camera lost, control loop stalled, capture
                # close failed) ended the take. The episode loop already let
                # the arms go limp; never send them home on their own. Discard
                # the take with its reason, then hold limp until the operator
                # presses reset, and return to rest from there.
                _wrap_up_episode(recording, rerecord, captured_rows, capture_failure)
                if _tracking_lost(teleop) is None:
                    _run_on_robot_loop(_contact_hold_loop("fault"))
                # else: tracking is gone for good (limp core, dead IK). No
                # hold or return can move the arms; the headset and the
                # panel say so, and no new take starts.
                teleop.get_teleop_events()
                teleop.send_feedback_state(VRState.DATA_COLLECTION)
                continue

            # Only the operator's own discard sets rerecord in the episode
            # loop (Stop and contact are handled above). The checks below
            # also set it for automatic rejections (empty take, quality
            # gate), which are never kept, so record the discard first.
            operator_discard = recording and rerecord

            # LeRobot refuses ``save_episode`` when the capture thread did not
            # manage to append even one row. This can happen when an episode is
            # ended immediately after it starts (before the first camera tick)
            # or when capture fails at startup. Treat it as a recoverable bad
            # take: clear the empty buffer and leave the session ready to try
            # the same episode again instead of tearing down robot control.
            if recording and not rerecord and capture_failure is None:
                if captured_rows == 0 and qa.end_t_host is not None:
                    _reject_take(
                        f"Episode {episode_idx + 1} was not saved: it has no "
                        "dataset rows before the end gesture began (it was "
                        "ended as soon as it started). Record it again."
                    )
                    rerecord = True
                elif captured_rows == 0:
                    _reject_take(
                        f"Episode {episode_idx + 1} was not saved: it captured "
                        "no dataset rows (it ended before the first camera "
                        "frame arrived). Record it again."
                    )
                    rerecord = True

            # Episode QA (Mantis counters; a robot session's counters stay at
            # zero and always pass): always log the one-line verdict; a bad
            # episode is refused at save and downgraded to discard + re-record
            # unless the gate is disabled (cfg.qa_gate — escape hatch).
            if recording and mantis_mode:
                qa_ok, qa_reasons = evaluate_episode_qa(qa)
                if qa.tracking_quality_report is not None:
                    from ..utils.state_files import secure_atomic_write_json

                    report = dict(qa.tracking_quality_report)
                    report.update(
                        episodeIndex=episode_idx,
                        capturedRows=captured_rows,
                        saveRequested=not rerecord,
                        episodeQAPassed=qa_ok,
                        episodeQAReasons=qa_reasons,
                        setupValidation=getattr(
                            cfg, "_lighthouse_validation_report", None
                        ),
                    )
                    # One file per attempt: failed retakes share an episode
                    # index and must never overwrite each other's evidence.
                    secure_atomic_write_json(
                        dataset_root
                        / "meta"
                        / "tracking_quality"
                        / f"{uuid.uuid4().hex}.json",
                        report,
                    )
                _logger.info(
                    "episode QA: control_frames=%d captured_rows=%d stale=%d "
                    "(%.1f%%) disengaged=%d (%.1f%%) untracked=%d (%.1f%%) "
                    "trigger_loss=%d reengaged=%s out_of_reach=%d (%.1f%%) "
                    "max_pose_lag=%.0fms capture_error=%s -> %s",
                    qa.total_frames,
                    captured_rows,
                    qa.stale_frames,
                    100 * qa.stale_fraction,
                    qa.disengaged_frames,
                    100 * qa.disengaged_fraction,
                    qa.untracked_frames,
                    100 * qa.untracked_fraction,
                    qa.trigger_loss_frames,
                    qa.reengaged_while_recording,
                    qa.out_of_reach_frames,
                    100 * qa.out_of_reach_fraction,
                    1e3 * qa.max_pose_lag_s,
                    capture_failure or "none",
                    (
                        "OK"
                        if qa_ok and captured_rows > 0 and capture_failure is None
                        else "BAD"
                    ),
                )
                if qa.out_of_reach_frames:
                    _logger.warning(
                        "episode has %d frames (%.1f%%) with a hand beyond "
                        "Axol's reach; the robot will not reproduce those "
                        "poses on replay. Keep the grippers within ~%.2f m of "
                        "the shoulders.",
                        qa.out_of_reach_frames,
                        100 * qa.out_of_reach_fraction,
                        _reach_soft_start_m(cfg),
                    )
                if not qa_ok and not rerecord and capture_failure is None:
                    if cfg.qa_gate or qa.tracking_quality_faults:
                        _reject_take(
                            f"Episode {episode_idx + 1} was REJECTED by the "
                            "quality gate and discarded: "
                            + "; ".join(qa_reasons)
                            + ". Record it again."
                        )
                        rerecord = True
                    else:
                        _logger.warning(
                            "qa_gate is off — saving a bad episode anyway: %s",
                            "; ".join(qa_reasons),
                        )

            # An operator discard is kept as an ``outcome: failure`` episode
            # when there is something to keep (MCAP only: LeRobot datasets
            # have no outcome field).
            save_as_failure = (
                operator_discard
                and keep_discards
                and captured_rows > 0
                and capture_failure is None
            )
            if operator_discard and keep_discards and not save_as_failure:
                # The discard put the headset in SAVING, but there is nothing
                # to keep: let it go back to ready, as a deleted discard does.
                teleop.send_feedback_state(VRState.DATA_COLLECTION)
            if (
                recording and not rerecord and capture_failure is None
            ) or save_as_failure:
                # Mirror the headset's SAVING state in the panel for the whole
                # rest-pose + save stretch (recording controls are blocked).
                control.note_saving()
            else:
                # Nothing to write, so the return to rest is all that's left.
                control.note_returning()

            # Return home right away, but *guarded*: the move bails into a
            # limp gravity-comp hold on contact (see _return_home_loop), so
            # a gripper still hooked on the scene means a brief tug — not a
            # sustained yank. The episode is saved/discarded on this thread
            # in parallel; on a save the headset stays in SAVING (controls
            # blocked) until the write completes.
            #
            # The grips are blocked for the whole stretch: once the arms are
            # home nothing streams the tracking target until the next episode
            # loop, so a squeeze mid-save would engage invisibly and the arms
            # would then jump to the controller the moment the save finished.
            teleop.block_engage()
            home_future = asyncio.run_coroutine_threadsafe(
                _return_home_loop(), robot.event_loop
            )
            try:
                _wrap_up_episode(
                    recording,
                    rerecord,
                    captured_rows,
                    capture_failure,
                    _tracking_capture_reason(qa, capture_failure)
                    if recording and mantis_mode
                    else None,
                    save_as_failure=save_as_failure,
                )
                home_future.result()
            except BaseException:
                # Ctrl+C or a failed save: unwind the guarded return so it
                # stops commanding the robot before teardown.
                loop_stop.set()
                _drain_robot_future(home_future)
                raise
            finally:
                teleop.unblock_engage()
            # Drain VR events fired during the return, then unblock the
            # headset for the next take.
            teleop.get_teleop_events()
            teleop.send_feedback_state(VRState.DATA_COLLECTION)

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        session_error = exc
        try:
            teleop.send_feedback_error()
        except BaseException as feedback_error:
            # The session/control failure is the actionable primary error.
            # Headset feedback is independent and must not replace it while
            # the full teardown below is still pending.
            exc.add_note(
                "additional headset error-feedback failure: "
                f"{type(feedback_error).__name__}: {feedback_error}"
            )
        raise
    finally:
        # Ignore SIGINT during cleanup so a second Ctrl+C can't abandon the
        # arms partway through the return-to-rest below, or abort the
        # disconnect/teardown that follows it. (Under ``axol serve`` this
        # runs off the main thread, where handlers can't change — and where
        # there is no Ctrl+C to guard against.)
        previous_sigint: Any = None
        try:
            previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except (ValueError, OSError):
            pass

        _logger.info("Stopping.")
        register_arms_probe(None)
        # What the operator chose for the arms at Stop: the control panel asks
        # when they are away from rest. "hold" leaves every motor holding its
        # last command (the panel's Gravity comp choice starts gravity comp
        # once this run exits). Ctrl+C and the CLI always park. A run that
        # ends on an error parks too, unless the error landed during a take:
        # then the arms hold instead (see _hold_after_session_error).
        hold_on_stop = not mantis_mode and take_stop_choice() == "hold"
        hold_after_error = not hold_on_stop and _hold_after_session_error(
            session_error=session_error,
            take_active=take_active.is_set(),
            mantis_mode=mantis_mode,
        )
        if hold_after_error:
            hold_on_stop = True
        if session_error is not None:
            # Tell the headset what the arms are doing before the park (or
            # the hold) and the disconnect: tracking is over for good.
            title, detail = _session_error_alert(
                hold=hold_on_stop, mantis_mode=mantis_mode
            )
            raise_alert = getattr(teleop, "raise_alert", None)
            if raise_alert is not None:
                try:
                    raise_alert("session", title, detail, timeout=2.0)
                except Exception:  # noqa: BLE001 - never mask the session error
                    _logger.exception("headset alert failed")

        cleanup_failures: list[tuple[str, BaseException]] = []

        def _cleanup(label: str, cleanup: Any) -> None:
            try:
                cleanup()
            except BaseException as exc:  # finish every teardown step first
                _logger.exception("%s cleanup failed", label)
                cleanup_failures.append((label, exc))

        _cleanup("system diagnostics", diag.stop)
        _cleanup("Tegra diagnostics", tegra.stop)
        _cleanup("tick watchdog", tick_watchdog.stop)
        # Under `axol serve` this process outlives the operation: give its
        # collector back the frozen heap and a working automatic collection.
        _cleanup("gc hold", take_gc.end)
        _cleanup("gc heap", unfreeze_heap)
        _cleanup("gc pause logger", uninstall_gc_log)

        if imu_src is not None:
            _cleanup("board gyro", imu_src.close)
        _cleanup("teleop activity marker", activity.stop)
        _cleanup("control trace", lambda: robot.set_control_trace_active(False))
        # Park before the torque comes off: ``disconnect()`` disables the
        # motors, and arms left raised drop under gravity. The park is the
        # guarded return to rest and then, with ``park_to_zero``, the move
        # on to all-zero joints with the grasp held (see
        # almond_axol.teleop.shutdown).
        #
        # Skipped on Mantis (handheld grippers, no arms to park), when the
        # arms are already at rest and the zero leg is off, when a limp
        # contact hold left them in the operator's hands, when the IK worker
        # that plans the moves is gone, or when the bus no longer reports a
        # pose to plan from. A stop that lands mid-reset finishes that move.
        # The rest states come off the teleop core here, rather than off an
        # ``IKResetController`` as in run-policy and collect-dagger, because
        # this flow's rest moves are planned by the teleop IK worker.
        #
        # Bounded twice: by the per-leg deadlines the orchestrator installs,
        # and by the hard wait below. A second Ctrl+C aborts the park (the
        # handler is main-thread only; under ``axol serve`` the panel has no
        # Ctrl+C). Every failure is swallowed, so the disconnect that follows
        # happens either way. A park that started but did not finish leaves
        # the arms holding where they stopped, and the disconnect then keeps
        # the motors on: turning them off would drop raised arms.
        park_started = False
        park_left_held = hold_on_stop
        if hold_after_error:
            _logger.warning(
                "Collection stopped on an error during a take. The arms are "
                "holding where they are, with the motors on. %s",
                HELD_HINT,
            )
        elif hold_on_stop:
            _logger.info("Leaving the arms holding where they are; the motors stay on.")
        try:
            if (
                not hold_on_stop
                and not mantis_mode
                and (
                    bool(vrt_cfg.park_to_zero)
                    or not teleop.at_rest
                    or teleop.is_resetting
                )
                and not teleop.ik_paused
                and teleop.ik_worker_alive
                and arms_reporting(robot)
            ):
                _logger.info("Parking the arms before disabling them.")
                control.note_parking()
                park_abort = threading.Event()
                park_started = True
                park = asyncio.run_coroutine_threadsafe(
                    _park_before_disconnect(park_abort), robot.event_loop
                )
                try:
                    with abort_on_sigint(park_abort):
                        outcome = park.result(
                            timeout=PARK_TIMEOUT_S + PARK_ZERO_TIMEOUT_S + 1.0
                        )
                    if park_held(outcome):
                        park_left_held = True
                        _logger.warning(
                            "%s %s", OUTCOME_MESSAGES.get(outcome, outcome), HELD_HINT
                        )
                finally:
                    # A park that overran its own deadlines must stop
                    # commanding before the disconnect below releases the
                    # robot underneath it. A no-op once it has finished.
                    park.cancel()
        except BaseException:
            if park_started:
                park_left_held = True
                _logger.exception(
                    "The park did not finish. The arms are holding where they "
                    "stopped, with the motors on. %s",
                    HELD_HINT,
                )
            else:
                _logger.exception("the park before disconnect failed")
        _cleanup("spring caps", _clear_spring_caps)
        _cleanup(
            "robot disconnect",
            robot.disconnect_preserving_position
            if park_left_held
            else robot.disconnect,
        )
        _cleanup("teleop disconnect", teleop.disconnect)
        # Close the relay's dataset branch BEFORE the recorder detaches its
        # readers: a session error mid-episode leaves the valve open, and the
        # blocking dataset shmsink with no reader would pin the camera's
        # capture buffers (the relay also self-closes on reader loss, but
        # ordering it here keeps the headset feed from even a transient stall).
        if relay is not None:
            _cleanup("video relay dataset branch", lambda: relay.set_raw_enabled(False))
        # Recorder owns the dataset: finalize, optional push, and empty-dataset
        # cleanup all happen in recorder.close().
        _cleanup("recorder", recorder.close)
        # Finalize wrote the last meta/stats files as root; adopt them too.
        _cleanup(
            "dataset ownership restore",
            lambda: restore_dataset_ownership(dataset_root),
        )
        if relay is not None:
            _cleanup("video relay", relay.shutdown)

        if previous_sigint is not None:
            try:
                signal.signal(signal.SIGINT, previous_sigint)
            except (ValueError, OSError):
                pass

        robot_failure = next(
            (
                failure
                for label, failure in cleanup_failures
                if label == "robot disconnect"
            ),
            None,
        )
        if session_error is not None:
            for label, failure in cleanup_failures:
                session_error.add_note(
                    f"additional {label} cleanup failure: "
                    f"{type(failure).__name__}: {failure}"
                )
                if label == "robot disconnect" or isinstance(
                    failure, HardwareCleanupError
                ):
                    mark_hardware_cleanup_uncertain(session_error, failure)
        elif robot_failure is not None:
            raise HardwareCleanupError(
                "robot disconnect failed; hardware ownership is uncertain"
            ) from robot_failure
        elif cleanup_failures:
            raise cleanup_failures[0][1]
