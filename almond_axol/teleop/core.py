"""Shared VR-teleoperation state machine (engage + smoothing + reset).

:class:`VRTeleopCore` is the single source of truth for the per-step control
logic that *both* teleop flows drive:

  - native :class:`almond_axol.teleop.teleop.VRTeleop` (``axol teleop``), and
  - the LeRobot adapter
    :class:`almond_axol.lerobot.teleop.teleop_vr.AxolVRTeleop` (``axol
    collect-data`` / ``run-policy``).

The two classes differ only in *transport* — native returns ``(left, right)``
joint tuples, the LeRobot adapter returns a ``RobotAction`` dict — and in how
they own the VR server, robot link, and IK subprocess. The engage toggle, the
EMA + trapezoidal smoothing (with gripper bypass), the post-engage velocity
restore, and the reset / startup-trajectory handling all live here so the two
flows cannot drift apart.

Threading contract (identical for both adapters):
  - The IK-dispatch thread calls :meth:`run_ik_loop`, which advances the engage
    state, dispatches resets, and publishes raw IK targets (:meth:`set_target`).
  - The control-loop thread calls :meth:`compute_output` once per step — the
    *only* place the smoothing filters are advanced, so it must run at the
    steady control rate, not the slower/jittery IK rate.
  - Mantis Cartesian collection also maps incoming raw TCP samples on the VR
    receive thread. Its immutable engage calibration and capture snapshot are
    fenced against late worker replies with a lock and an epoch.
The few cross-thread float writes (``max_vel`` / ``engage_time`` set on the IK
thread and read on the control loop; ``reset_interp`` touched by both; the
pose heartbeat ``_last_frame_time`` set on the VR thread and read on the IK
thread) are single-word and benign — this matches the original design of both
adapters.
"""

from __future__ import annotations

import asyncio
import logging
import math
import multiprocessing.connection
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..constants import ARM_JOINTS, AxolModel, Joint, is_parcel_gripper, urdf_path
from ..kinematics.gripper_joints import GripperJoints, gripper_joints
from ..robot.control import ContactWatchdog
from ..robot.gravity import GravityCompensator
from ..settings import (
    resolve_gripper,
    resolve_jelly_design,
    resolve_robot_model,
    resolve_wrist_camera,
)
from .absolute_pose import AbsoluteCalibration
from .box import right_stick_axis
from .config import VRTeleopConfig
from .filter import (
    AlphaSmoothFilter,
    NotchFilter,
    ResetInterpolator,
    TrapezoidalFilter,
)
from .held_load import HeldLoad, load_regressor
from .recorder import make as _recorder_make
from .tcp import AbsoluteTCPMapping

_IK_RECV_TIMEOUT = 5.0  # seconds; avoid blocking forever if IK process hangs
# How long a sync_to_measured waits for the worker's ("synced", q) reply.
_SYNC_RECV_TIMEOUT = 5.0
# How long one loop pass waits for a reply the worker still owes (see
# VRTeleopCore._settle_ik_replies), and how often that wait is reported.
_IK_SETTLE_POLL = 0.25
_IK_SETTLE_WARN_S = 30.0
_RAW_TCP_MAX_AGE_S = 0.15  # same capture-age contract as managed tracker input
# Gripper opening step (fraction of travel) worth telling the IK worker:
# 1% is 0.6 mm of finger travel.
_GRIP_SEND_STEP = 0.01

# The arm joints box mode's squeeze cap (``VRTeleopConfig.box_squeeze_torque``)
# applies to. In the side-clamp poses — arms hanging or reaching forward,
# grippers parallel — a lateral force at the gripper is carried almost
# entirely by shoulder_2 (the abduction axis: ~0.45-0.68 Nm per N over the
# working range) with shoulder_3 (upper-arm twist) next (~0.1-0.3 Nm/N),
# while a held box's weight goes to shoulder_1 and the elbow (shoulder_2 sees
# ≤ 0.12 Nm/N of it). Capping these two bounds the squeeze without starving
# the joints that lift the box; the elbow, which shares both loads, is left
# uncapped.
BOX_SQUEEZE_JOINTS: tuple[Joint, ...] = (Joint.SHOULDER_2, Joint.SHOULDER_3)
# Box mode's wrist cap (``VRTeleopConfig.box_wrist_torque``): the small wrist
# motors carry the clamp's moment at the tool and would otherwise press with
# kp times however far the width is jogged past the box.
BOX_WRIST_JOINTS: tuple[Joint, ...] = (Joint.WRIST_2, Joint.WRIST_3)

# ``(left positions, right positions, left kp, right kp)``: each arm's
# measured joint positions (rad, ``(8,)``, ARM_JOINTS order + gripper) and
# impedance stiffness per arm joint (Nm/rad, ``(7,)``). See measured_arms.
MeasuredArms = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class ArmHandover(Protocol):
    """Another command source sharing the arms with a :class:`VRTeleopCore`.

    The Teleop page (:class:`~almond_axol.teleop.page.TeleopArbiter`) moves
    the arms without this core. Before the headset engages or a reset plans,
    the core's IK thread asks for the pose the other source is commanding
    (:meth:`handover_pose`) and seats itself there (see
    :meth:`VRTeleopCore.sync_to_measured`), so the headset takes over from
    where the arms are instead of jumping back to its own stale target.
    """

    def handover_pose(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The ``(8,)`` pose per arm to take over from, or None for none.

        Called on the IK thread. Returning a pose freezes the other source
        there until :meth:`handover_synced` or :meth:`handover_failed`.
        """
        ...

    def handover_synced(self, seq: int) -> None:
        """The core is seated at the pose; outputs from ``seeded_seq >= seq`` on."""
        ...

    def handover_failed(self) -> None:
        """The core could not seat itself; the other source keeps the arms."""
        ...


def _load_gripper_joints(
    path: Path, logger: logging.Logger | None
) -> GripperJoints | None:
    """The URDF's gripper joints, or None when they can't be read (the
    joints push then carries none and the viewers keep the fingers still)."""
    try:
        return gripper_joints(path)
    except Exception:  # noqa: BLE001 - a missing pose must not stop teleop
        (logger or logging.getLogger(__name__)).exception(
            "teleop: couldn't read the gripper joints of %s", path.name
        )
        return None


def measured_arms(robot: object) -> MeasuredArms | None:
    """The arms' measured joint positions and stiffness, for the squeeze lean.

    Reads ``robot.left`` / ``robot.right`` (``AxolArm``: cached feedback
    ``positions`` — no bus traffic — and ``kp``). ``None`` when the robot
    has no such arms (the sim), either is absent (a bench arm), or a
    reading isn't available yet; the worker then adds no lean. Pass as
    ``get_measured`` to :meth:`VRTeleopCore.run_ik_loop`.
    """
    out: list[np.ndarray] = []
    kps: list[np.ndarray] = []
    for side in ("left", "right"):
        arm = getattr(robot, side, None)
        kp = getattr(arm, "kp", None)
        if arm is None or kp is None:
            return None
        try:
            pos = np.asarray(arm.positions, dtype=np.float32)
        except Exception:  # noqa: BLE001 - MotorError etc: no reading yet
            return None
        if pos.shape[0] < len(ARM_JOINTS) or not np.all(np.isfinite(pos)):
            return None
        out.append(pos)
        kps.append(np.asarray(kp, dtype=np.float64))
    return out[0], out[1], kps[0], kps[1]


# Rate of the joint-state push (``{"type": "joints"}``) that drives the
# headset's live robot model and the HUD's box-mode readout (pair status). A
# ~400 B JSON message; negligible next to the pose stream.
JOINT_BROADCAST_HZ = 20.0

# Haptics push (``{"type": "haptics"}``, see VRTeleopCore.maybe_broadcast_haptics):
# its rate, the time constant (s) of the low-pass on the torque residuals
# (a hard stop or a quick swing spikes them for a few ms; contact lasts), the
# residual (as a multiple of ``config.haptic_torque``) at which the force cue
# reaches full strength, and the collision-proximity level below which an
# arm reads as clear (so drifting a few mm closer than rest stays quiet).
HAPTICS_BROADCAST_HZ = 30.0
_HAPTIC_TORQUE_TAU_S = 0.08
_HAPTIC_TORQUE_FULL = 2.5
_HAPTIC_NEAR_DEADBAND = 0.2
# A joint under a spring-torque cap (box mode's wrists, see spring_caps) can
# never push past the cap, so its cue starts at this fraction of the cap
# (when that is below ``config.haptic_torque``) and is full at the cap: a
# joint held at its cap, the one that heats up, rumbles at full strength.
_HAPTIC_CAP_START = 0.8
# Grip catch (see VRTeleopCore._follow_trigger): when an arm engages with its
# trigger more open than its gripper's grasp by more than this (opening,
# 0 closed to 1 open), the gripper keeps its grasp until the trigger is
# squeezed back to within this of it.
_GRIP_CATCH_TOL = 0.03
# Held-load estimate (see HeldLoad): the commanded gripper opening (0 closed,
# 1 open) below which a gripper counts as holding, the fraction of
# ``config.haptic_torque`` a held-load fit may leave unexplained on a joint,
# the time constant (s) of its slow estimate, and the joint speed (rad/s)
# above which the arm's dynamics would bias that estimate.
_HELD_GRIP_CLOSED = 0.5
_HELD_FIT_TOL = 0.5
_HELD_LEARN_TAU_S = 0.3
_HELD_SLOW_RAD_S = 1.0


# Grace after ``box_align_duration`` for a deferred box-mode exit: the
# worker's re-blend to the straight grasp starts a frame after the request.
_BOX_EXIT_MARGIN_S = 0.25

# In-headset alert (title, detail) for each reason the arms went into the
# limp hold (see VRTeleopCore._contact_hold_until_reset). Shown until the
# operator presses reset or re-engages.
_HOLD_ALERTS = {
    "contact": (
        "Arms limp: contact stop",
        "An arm pushed against something. Move the arms clear by hand, "
        "then press X to return to rest.",
    ),
    "blocked": (
        "Arms limp: no path to rest",
        "Axol can't plan a safe path home from here. Move the arms clear "
        "by hand, then press X to try again.",
    ),
    "fault": (
        "Arms limp: recording stopped",
        "A camera or the recorder failed and the take was discarded. Move "
        "the arms clear by hand, then press X to return to rest.",
    ),
}

# Operator log line for each reason the arms went into the limp hold (see
# VRTeleopCore._contact_hold_until_reset).
_HOLD_PROMPTS = {
    "contact": "The arms hit something and are now limp. Press reset to continue.",
    "blocked": (
        "Return path rejected. The arms are limp. Move them clear by hand, "
        "then press reset to try again."
    ),
    "fault": (
        "Recording stopped on a fault and the arms are limp. Move them clear "
        "by hand, then press reset to return to rest."
    ),
}

# How far (rad, any joint) a published target may sit from the pose the last
# return to rest ended at and still count as at rest (see set_target).
_AT_REST_TOL_RAD = 0.02
# Box mode's stick clicks (see VRTeleopCore.box_stick_frame): a click
# released sooner than this is a grasp tap; one held longer runs the lift.
_BOX_TAP_S = 0.3
# How long after a box-mode switch the next VR frame may arrive and still
# engage the arms at once (see VRTeleopCore._maybe_auto_engage). Longer than
# a frame gap under load; far shorter than the walk from the panel to the
# headset.
_AUTO_ENGAGE_WINDOW_S = 1.0
# Largest gap (rad, any arm joint) a shutdown park accepts between the planned
# zero-leg trajectory's ends and the pose it was planned from / its goal. A
# plan outside it is refused rather than played (``_check_park_plan``).
_PARK_PLAN_TOLERANCE_RAD = 0.05


@dataclass(frozen=True)
class TCPPoseSnapshot:
    """One immutable, atomically published absolute-mode pose sample."""

    pose_host_ts: float | None
    left: tuple[float, ...]
    right: tuple[float, ...]
    # Sides whose absolute target lay beyond the arm's reach soft-clamp when
    # this pose was solved (Mantis QA; empty on the robot).
    out_of_reach: tuple[str, ...] = ()

    @classmethod
    def from_message(
        cls, tcp: dict[str, Any], pose_host_ts: float | None
    ) -> TCPPoseSnapshot:
        return cls(
            pose_host_ts=pose_host_ts,
            left=tuple(tcp["left"]),
            right=tuple(tcp["right"]),
            out_of_reach=tuple(tcp.get("out_of_reach") or ()),
        )


def _split_calibration(
    base_msg: object,
) -> tuple[object, AbsoluteCalibration | None]:
    """Separate the worker's engage calibration from an absolute base message.

    The rest of the base message is broadcast to the headset's URDF overlay
    as is, so the calibration (see ``IKWorker.absolute_reply_base_msg``) is
    removed from a copy rather than passed along.
    """
    if not isinstance(base_msg, dict) or "calibration" not in base_msg:
        return base_msg, None
    rest = dict(base_msg)
    return rest, AbsoluteCalibration.from_message(rest.pop("calibration"))


def _is_absolute_reply(result: object) -> bool:
    """Whether an IK-worker reply is the absolute (Mantis) mode tuple.

    Absolute mode answers ``("q", q, base_msg, tcp_msg)`` with an optional
    fifth raw-mapping item; relative mode answers ``(q, status)`` (see
    :meth:`VRTeleopCore._unpack_solution`), whose
    first element is an array — so the tag must be type-checked before it is
    compared, or numpy would turn the comparison into an elementwise one.
    """
    return (
        isinstance(result, tuple)
        and len(result) in (4, 5)
        and isinstance(result[0], str)
        and result[0] == "q"
    )


def _reply_tag(result: object) -> str | None:
    """The string tag an IK-worker reply leads with, or ``None`` if untagged.

    Tagged replies are tuples such as ``("reset_traj", ...)``; a frame
    solution leads with an array. The tag is type-checked before any
    comparison, since comparing an array to a string is elementwise in numpy.
    """
    if isinstance(result, tuple) and result and isinstance(result[0], str):
        return result[0]
    return None


def recv_with_timeout(
    conn: multiprocessing.connection.Connection,
    timeout: float,
    stop_event: threading.Event | None = None,
) -> object | None:
    """Return ``conn.recv()`` if data arrives within ``timeout``, else ``None``.

    Polls in short intervals so ``stop_event`` can interrupt a long wait.
    """
    poll_interval = 0.05
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        if stop_event is not None and stop_event.is_set():
            return None
        if conn.poll(min(poll_interval, remaining)):
            return conn.recv()


# Ceiling on the IK worker's startup (solver build, rest-pose settle, first
# trajectory compile): well past an Orin NX's ~minute, short of forever for a
# worker that hung. A worker that dies is caught within one poll instead.
IK_READY_TIMEOUT_S = 300.0
_IK_READY_POLL_S = 0.5


def wait_for_ik_ready(
    conn: multiprocessing.connection.Connection,
    process: Any,
    *,
    timeout: float = IK_READY_TIMEOUT_S,
    stopped: Callable[[], bool] | None = None,
) -> tuple | None:
    """Wait for the IK worker's ``("ready", ...)`` handshake; the one shared wait.

    Every flow that starts :func:`~.worker.run_ik_worker` (teleop,
    collect-data, the rollout reset controller) waits here, so they agree:
    a slow-but-healthy startup always completes, a worker process that dies
    fails at once with its exit code, a hung one times out after ``timeout``,
    and ``stopped`` aborts the wait (returns ``None``).
    """
    deadline = time.monotonic() + timeout
    while not conn.poll(_IK_READY_POLL_S):
        if stopped is not None and stopped():
            return None
        if process is not None and not process.is_alive():
            raise RuntimeError(
                f"IK worker exited during startup (exit code {process.exitcode}); "
                "see its log above."
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"IK worker did not become ready within {timeout:.0f}s "
                "(solver build, rest-pose settle, and startup trajectory)."
            )
    msg = conn.recv()
    if isinstance(msg, tuple) and msg and msg[0] == "startup_error":
        raise RuntimeError(
            f"IK worker could not plan the startup move: {msg[1]}. Nothing "
            "moved; guide the arms toward zero (or rest) and start again."
        )
    if not (isinstance(msg, tuple) and msg and msg[0] == "ready"):
        raise RuntimeError(f"Unexpected IK worker handshake: {msg!r}")
    return msg


class VRTeleopCore:
    """Engage + smoothing + reset state machine shared by both teleop flows.

    Args:
        config: Teleop loop parameters (frequency, velocity limits, EMA alpha).
        logger: Logger for engage/reset messages, so they appear under the
            owning adapter's module name (parity with the pre-split logs).
        broadcast_tracking: Callback ``(enabled: bool) -> None`` that pushes the
            engage state to the headset. Safe to call before the VR server
            exists (the adapter's implementation guards that).
        robot_model: Axol version the IK solver runs (``KinematicsConfig.
            robot_model``); names the URDF the headset overlay loads. ``None``
            infers it from whether Jelly is enabled.
        jelly_design: The Jelly design the IK solver runs
            (``KinematicsConfig.jelly_design``), which picks the mobile
            Axol's URDF too. ``None`` reads it from the shared settings.
        wrist_camera: The wrist camera the IK solver runs
            (``KinematicsConfig.wrist_camera``), which picks the URDF too.
            ``None`` reads it from the shared settings.
        broadcast_mode: Optional callback ``(key: str, value) -> None`` fired
            on the IK thread whenever a live setting changes (see
            :meth:`set_live`), so the adapter can push the new state to the
            headset / control panel (:class:`~almond_axol.teleop.live.LiveSettings`).
        broadcast_json: Optional callback ``(payload: dict) -> None`` for a
            generic fire-and-forget server→headset JSON push; absolute
            (Mantis) mode streams the calibrated base + joint solution for
            the headset's URDF overlay through it.
        broadcast_alert: Optional callback ``(alert: dict | None) -> None``
            that pushes the current headset alert (see :meth:`raise_alert`),
            or ``None`` to clear it. Safe to call from any thread.
    """

    def __init__(
        self,
        config: VRTeleopConfig,
        logger: logging.Logger,
        broadcast_tracking: Callable[[bool], None],
        broadcast_mode: Callable[[str, object], None] | None = None,
        broadcast_json: Callable[[dict], None] | None = None,
        robot_model: str | None = None,
        *,
        jelly_design: str | None = None,
        wrist_camera: str | None = None,
        record_raw_tcp: bool = False,
        broadcast_alert: Callable[[dict[str, str] | None], None] | None = None,
    ) -> None:
        self.config = config
        # Resolved here, not per broadcast: it may read the settings file.
        model = resolve_robot_model(robot_model)
        mobile = model is AxolModel.MOBILE
        urdf = urdf_path(
            model,
            gripper=resolve_gripper(config.gripper) if mobile else "parallel",
            jelly=resolve_jelly_design(jelly_design) if mobile else "v1",
            wrist_camera=resolve_wrist_camera(wrist_camera)
            if model is not AxolModel.CLASSIC
            else "zed_x_one_s",
        )
        self._urdf_file = urdf.name
        # The URDF's gripper joints, posed from each opening in the joints
        # push (fingers or the parcel gripper's plate).
        self._gripper_joints = _load_gripper_joints(urdf, logger)
        self._logger = logger
        self._broadcast_tracking = broadcast_tracking
        self._broadcast_mode = broadcast_mode
        # The in-headset alert (see raise_alert): set whenever a fault stops
        # the arms following the operator, cleared on the next engage or when
        # the operator sends the arms home. Raised from the IK thread, the
        # robot loop and the flow's main thread, hence the lock.
        self._broadcast_alert = broadcast_alert
        self._alert_lock = threading.Lock()
        self._alert: dict[str, str] | None = None
        # Set (to the alert kind) once a fault ended tracking for the rest of
        # the session (see stop_tracking_for_good); never cleared.
        self._tracking_lost: str | None = None
        # Optional generic server→headset JSON push (fire-and-forget), used in
        # absolute (Mantis) mode to stream the calibrated base + joint solution
        # for the headset's URDF overlay.
        self._broadcast_json = broadcast_json
        if record_raw_tcp and not config.absolute_mode:
            raise ValueError("Raw TCP recording requires absolute Mantis mapping")
        self._record_raw_tcp = record_raw_tcp
        # Only Mantis Cartesian collection uses the receive-thread mapping.
        # Epoch + lock fence late IK replies against reset, faults and a new
        # engage; the normal robot control/solver path remains unchanged.
        self._raw_tcp_lock = threading.Lock()
        self._raw_tcp_epoch = 0
        self._raw_tcp_mapping: AbsoluteTCPMapping | None = None
        self._raw_tcp_tracking_lost = False

        dt = 1.0 / config.frequency
        # ik_alpha is specified as a per-tick blend at the historical 120 Hz
        # control rate; convert it to this rate's per-tick alpha so the EMA's
        # *time constant* — the thing that was tuned — is rate-invariant.
        alpha = 1.0 - (1.0 - config.ik_alpha) ** (120.0 * dt)
        self.ema_left = AlphaSmoothFilter(alpha)
        self.ema_right = AlphaSmoothFilter(alpha)
        self.smooth_left = TrapezoidalFilter(
            config.teleop_max_vel, config.teleop_max_accel, dt
        )
        self.smooth_right = TrapezoidalFilter(
            config.teleop_max_vel, config.teleop_max_accel, dt
        )
        # Structural-mode notches on the arm command (off unless configured).
        self.notch_left = NotchFilter(
            config.command_notch_hz, config.command_notch_q, config.frequency
        )
        self.notch_right = NotchFilter(
            config.command_notch_hz, config.command_notch_q, config.frequency
        )
        self.reset_interp = ResetInterpolator()

        # Raw IK solution (full URDF vector) + per-arm joint indices into it.
        self.q: np.ndarray | None = None
        # Host-clock capture time (VRFrame.t_host), paired with raw TCP in
        # Mantis collection or the latest IK target in normal teleoperation.
        # Recording preserves when the hand was actually at the pose instead
        # of stamping the control-loop tick that consumed it.
        self.last_pose_host_ts: float | None = None
        # Per-side validity carried by WebXR/managed tracker frames. Dataset
        # collection uses it to refuse a take when one hand is being held from
        # stale tracking while the other still moves.
        self.last_tracking: dict[str, bool] = {"left": False, "right": False}
        self._tracking_quality_sample: tuple[dict[str, Any], float] | None = None
        # Per-side Mantis trigger-node liveness. Quest/legacy VRFrame senders
        # inherit True defaults; a managed tracker bridge explicitly marks a
        # side False once its 100 Hz CAN heartbeat becomes stale.
        self.last_trigger_live: dict[str, bool] = {"left": False, "right": False}
        # Rate-limit a calibrated Quest datum mismatch while still surfacing
        # exactly what the headset reported. The actual safety action is to
        # turn that side's tracked flag false before the absolute-mode gate.
        self._quest_datum_warning: tuple[object, ...] | None = None
        # Absolute (Mantis) mode: the engage-calibrated base transform in VR world
        # coords ({"pos": [x,y,z], "quat": [x,y,z,w]}), as reported by the IK
        # worker. ``None`` before the first engage / outside absolute mode.
        self.abs_base: dict | None = None
        # Absolute (Mantis) mode: the calibration behind the active engage fit,
        # as the IK worker applies it. Present only while the worker reports an
        # active fit; Mantis recording maps raw tracker poses through it (see
        # calibrated_pose_snapshot).
        self.abs_calibration: AbsoluteCalibration | None = None
        # Last engage rejection reason the IK worker reported (logged once per
        # distinct reason; see _handle_engage_rejection).
        self._last_engage_rejection: str | None = None
        # Absolute (Mantis) mode: latest base-frame TCP target per side and its
        # host capture timestamp, published with one reference assignment.
        # Keeping the lists received over IPC out of shared state also prevents
        # either thread from mutating a sample another thread is consuming.
        self.last_tcp_snapshot: TCPPoseSnapshot | None = None
        # Monotonic (``time.perf_counter``) time of the last published sample whose
        # ``tcp_msg`` *differed* from the previous one — i.e. when the
        # published TCP last took a new value. A frozen tracker / stalled IK
        # keeps replying with an identical TCP, so consumers (Mantis data
        # collection) compare this against "now" to detect stale poses being
        # recorded under fresh row timestamps. ``None`` until the first
        # absolute-mode solve.
        self.last_tcp_change_ts: float | None = None
        self._last_urdf_broadcast = 0.0
        self._last_joint_broadcast = 0.0
        # Haptics (see maybe_broadcast_haptics): the worker's latest
        # per-arm collision proximity, the low-passed torque residuals and
        # their last sample time, the part of them left once what each
        # gripper holds is explained away (the push cue), the held-load
        # estimates with the kinematics they need and each arm's last
        # measured joint positions, and whether the last push was non-zero.
        self.collision_near: dict[str, float] | None = None
        self._torque_lp: dict[str, np.ndarray] = {}
        self._torque_lp_t: float | None = None
        self._push: dict[str, np.ndarray] = {}
        self.held_loads: dict[str, HeldLoad] = {}
        self._held_kinematics: GravityCompensator | None = None
        self._held_q: dict[str, np.ndarray] = {}
        self._last_haptics_broadcast = 0.0
        self._haptics_playing = False
        self._urdf_joint_names: list[str] | None = None
        self.left_indices: list[int] = []
        self.right_indices: list[int] = []
        self.l_grip: float = 0.0
        self.r_grip: float = 0.0
        # Per gripper: waiting for its trigger to catch the grasp it held
        # while its arm was frozen (see _follow_trigger).
        self._grip_catch: dict[str, bool] = {"left": False, "right": False}
        # Per gripper: whether its trigger has set its grasp yet this session
        # (before that the grasp is only a seed, nothing to keep).
        self._grip_driven: dict[str, bool] = {"left": False, "right": False}

        # Target playback segment: IK solutions arrive at the (irregular)
        # solve cadence, and tracking the newest one latest-wins makes the
        # control loop chase a staircase — each new solution lands as a step
        # of hand-speed x solve-interval, which the EMA/trapezoid bound but
        # don't hide (acceleration can flip in one tick). Instead, each new
        # solution starts a short linear segment from the currently *rendered*
        # target to the new solution, played over roughly one solve interval,
        # so the control loop tracks a continuous, C0 target. Costs about one
        # solve interval (~10 ms) of extra latency. The tuple is replaced
        # atomically (single reference write) for the control thread.
        self._segment: tuple[np.ndarray, np.ndarray, float, float] | None = None
        self._seg_last_arrival: float | None = None

        # Output guard: the hard contract that no two consecutive arm
        # commands differ by more than teleop_max_vel / frequency per joint
        # (~52 mrad at defaults — double any human-driven joint speed, so a
        # larger step is by definition an upstream bug or bypass). The
        # trapezoid already enforces this on the tracking path; the guard
        # extends it to *every* path (reset/startup playback included),
        # spreading an oversized step across ticks and warning when it had to
        # — violations become impossible and visible. Cleared at the points
        # where the command is legitimately re-adopted to match the measured
        # arm (connect seeding, resync after hand-guiding).
        self._last_cmd: np.ndarray | None = None
        self._guard_warn_time: float = 0.0

        # Engage state (mutated on the IK thread). Per-arm: a disengaged arm
        # freezes where it is (pose + gripper) while the other keeps
        # tracking. From rest both arms always engage together (both grips);
        # once engaged, grips act per-arm — as rising-edge toggles by
        # default, or as dead-man holds with ``config.hold_to_engage``.
        self.left_enabled: bool = False
        self.right_enabled: bool = False
        self._prev_both: bool = False
        self._prev_l_lock: bool = False
        self._prev_r_lock: bool = False
        # Box-mode stow (A while a grip leads, see _update_stow): the A held
        # last frame, whether a stow is running (the worker moves the pair;
        # it is frozen once the worker reports it done) and the one-frame
        # request still to be sent to the worker.
        self._prev_stow: bool = False
        self._stowing: bool = False
        # Plain teleop's stow (A outside box mode with the parcel gripper,
        # see _update_arm_stow): asked of the worker on every frame while
        # it runs (``arm_stow``). ``_stowing`` and ``_stow_pulse`` track it
        # as they do the box-mode stow.
        self._arm_stowing: bool = False
        self._stow_pulse: bool = False
        self._stow_leader: str | None = None
        self._last_box_leader: str | None = None
        # Both-grips gate for the next engage. Set at startup, at rest, and by
        # every forced disengage (reset, stale stream, contact) so resuming is
        # always deliberate; cleared once engaged, so an operator who froze
        # both arms mid-task can resume either with a single click.
        self._require_both_engage: bool = True
        # Dead-man scheme (``config.hold_to_engage``): a grip that was held
        # when a forced disengage landed (reset, stale stream, contact) must
        # be released once before it can engage its arm again, so an arm
        # never resumes on its own the moment the disengage lifts.
        self._l_inhibit: bool = False
        self._r_inhibit: bool = False
        # Absolute tracker poses can snap when optical tracking returns. A
        # lost side therefore freezes both arms and blocks re-engagement until
        # the core itself has consumed a fully released frame followed by a
        # fresh two-grip squeeze. Keeping this gate in the core also protects
        # Quest/WebXR senders, not just the managed Lighthouse bridge.
        self._tracking_reengage_blocked: bool = False
        self._tracking_release_seen: bool = False
        self._at_rest: bool = True
        # The pose the last return to rest ended at. A target that leaves it
        # (the arms stepping out of the way of Jelly's deck, say) clears
        # ``_at_rest`` — see set_target.
        self._rest_target: np.ndarray | None = None
        self._engage_time: float | None = None

        # Box mode (bimanual carry, see :mod:`.box`): one controller leads
        # both arms. ``box_mode`` is the live mode (seeded from the config,
        # switched by :meth:`set_box_mode`); ``_box_leader`` is the leading
        # side while engaged in that mode. Mutated on the IK thread like the
        # engage state. Only the parcel gripper has box mode
        # (:attr:`box_available`).
        if config.box_mode and not self.box_available:
            logger.warning(
                "Box mode needs the parcel gripper (gripper=%r); starting with it off",
                config.gripper,
            )
        self.box_mode: bool = bool(config.box_mode) and self.box_available
        self._box_leader: str | None = None
        # Box mode's stick-click split (VR thread, see box_stick_frame): when
        # each stick went down (None while up), whether that press can still
        # be a grasp tap, and the last frame in with the one handed on.
        self._click_down: dict[str, float | None] = {"l": None, "r": None}
        self._click_tap: dict[str, bool] = {"l": False, "r": False}
        self._sticks_in: object | None = None
        self._sticks_out: object | None = None

        # Re-engage behaviour ("clutch": the controller matches the arm,
        # "ramp": the arm ramps out to the controller — see
        # ``VRTeleopConfig.reengage``). The effective value is forwarded to
        # the IK worker on every frame, which is where it takes effect.
        self.reengage: str = str(config.reengage)

        # Live-setting requests (:meth:`set_box_mode`, :meth:`set_reengage`,
        # :meth:`set_live`), queued from any thread and applied on the IK
        # thread at the next frame (see :meth:`_apply_live_requests`) so the
        # engage state and the worker's config never change mid-step. Worker
        # fields are forwarded as ``("set", key, value)`` before the frame.
        self._live_requests: dict[str, object] = {}
        self._live_lock = threading.Lock()
        self._worker_updates: list[tuple[str, object]] = []

        # Latest gripper-pair geometry from the worker (see
        # ``IKWorker.pair_status``): ``{"aligned": bool, "width": m,
        # "grasp": str, "elbow": deg, "squeeze": N}``, or None before the
        # first report.
        # Read by the adapter for the headset; ``grasp`` and ``elbow`` are
        # mirrored into the config (see ``_mirror_worker_field``).
        self.pair_status: dict | None = None
        # Config fields the worker reports back while a pair is live (the
        # grasp, the elbows-out angle): a change sent *to* the worker is
        # pending until it reports the value back, see _mirror_worker_field.
        self._worker_pending: dict[str, object] = {}
        # A box-mode-off request taken while the led pair held the angled
        # grasp: the grasp is switched back to straight first and the exit
        # waits (until this deadline, or the grip lets go) for the pair to
        # blend the yaw back out, see ``_begin_box_exit``.
        self._box_exit_deadline: float | None = None
        # A mode switch engages at once (into box mode led by
        # ``config.box_lead_hand``, out of it with both arms): the deadline
        # by which the next frame must arrive for that to happen, else the
        # switch was made with nobody in the headset and the usual grip
        # engage applies. See ``_maybe_auto_engage``.
        self._auto_engage_until: float | None = None

        # Reset latch (set from the VR frame callback / programmatically).
        self._prev_reset: bool = False
        self._reset_latched: bool = False
        # True from reset dispatch (latch consumed) until the planned
        # trajectory is adopted, so ``is_resetting`` has no false window
        # while the IK worker plans (planning can take seconds).
        self._reset_dispatching: bool = False
        # Why the IK worker refused the last reset plan (Mink validates the
        # whole path and rejects it rather than playing it); cleared when the
        # next reset is dispatched. guarded_return reads it to tell a refused
        # plan from a finished move.
        self._reset_error: str | None = None
        # Set by cancel_reset() while a dispatch is in flight: the planning
        # round trip can't be interrupted, so the dispatch drops its result
        # instead of adopting a trajectory the caller no longer wants.
        self._reset_cancel: bool = False
        # Shutdown park (see :meth:`begin_park`). While set, the owner's park
        # owns the arms: headset reset presses and grips are ignored, every
        # reset leg plays with the grippers held at the grasp that was
        # commanded when the park began (``_park_grippers``), and
        # ``_reset_goal`` selects whether the next latched reset plans to the
        # rest pose or to all-zero joints (:meth:`request_zero`).
        self._parking: bool = False
        self._park_grippers: tuple[float, float] | None = None
        self._reset_goal: str = "rest"
        # Why the last reset dispatch failed to adopt a plan (``None`` while
        # none has): a park reads it after each leg, since the guarded
        # return cannot tell a refused plan from a finished move.
        self.reset_error: str | None = None

        # IK pipeline pause (set while the arms are moved out-of-band, e.g.
        # hand-guided under gravity compensation). While paused the IK loop
        # idles: no frames are dispatched, grips can't engage tracking, and a
        # latched reset is *held* — the owner re-syncs ``q`` to the measured
        # positions (see :meth:`resync_to_positions`) before resuming, so the
        # reset trajectory plans from where the arms actually are.
        self._ik_paused: bool = False
        # Set to end a limp contact hold without a return to rest.
        self._hold_release: bool = False
        # Replies the IK worker still owes for requests whose wait timed out,
        # and when the oldest was sent (see _settle_ik_replies).
        self._ik_owed: int = 0
        self._ik_owed_since: float = 0.0
        self._ik_owed_warned: float = 0.0

        # Engage block (set while the owner can't act on tracking, e.g.
        # collect-data saving an episode after the arms are home). Grips are
        # ignored while blocked, and ``_engage_release_required`` then holds
        # the gate until a fully released frame, so a squeeze held through
        # the block can't engage the instant it lifts.
        self._engage_blocked: bool = False
        self._engage_release_required: bool = False
        # A managed tracker bridge holds its lock request high until the core
        # acknowledges engagement. If that request arrives during a blocked
        # return, tell the bridge to withdraw it; otherwise the core waits for
        # a low frame while the bridge waits forever for tracking=True.
        self._last_engage_rejection_t: float | None = None

        # Arrival time of the most recent raw VR frame (written on the VR
        # server thread in note_frame_reset, read on the IK thread). Drives
        # the stale-stream auto-disengage: identity-stable render frames make
        # "no new frame from get_frame()" indistinguishable from an operator
        # holding perfectly still, so staleness must be measured at ingest.
        self._last_frame_time: float | None = None

        # Teleop flight recorder (--teleop.record, see .recorder):
        # taps the smoothing stages this class owns per control tick — the
        # segment-rendered raw target, the EMA output, and the final guarded
        # command (7 left + 7 right arm joints each).
        self._rec = _recorder_make(
            self.config.record, "cmd", {"tgt": 14, "ema": 14, "out": 14}
        )

        # Another command source sharing the arms (the Teleop page, see
        # :class:`~almond_axol.teleop.page.TeleopArbiter`). While it holds
        # the arms this core's target is stale, so before the headset
        # engages or a reset plans, run_ik_loop asks it for the pose it is
        # commanding and seats the worker and the filters there (see
        # _handover_sync). None when nothing else drives the arms.
        self.handover: ArmHandover | None = None
        # The worker pipe run_ik_loop is serving (for sync_to_measured).
        self._ik_conn: multiprocessing.connection.Connection | None = None
        # A deferred filter seed from sync_to_measured, applied by the next
        # compute_output on the control thread: ``(left, right, seq)``.
        self._pending_seed: tuple[np.ndarray, np.ndarray, int] | None = None
        self._sync_seq = 0
        # The last sync whose seed compute_output has applied: an output
        # computed after this is at the synced pose.
        self.seeded_seq = 0

    # ------------------------------------------------------------------
    # Seeding (called once at connect, before the IK loop starts)
    # ------------------------------------------------------------------

    def set_initial_grips(self, l_grip: float | None, r_grip: float | None) -> None:
        """Seed gripper targets from the robot's current positions."""
        if l_grip is not None:
            self.l_grip = float(l_grip)
        if r_grip is not None:
            self.r_grip = float(r_grip)

    def set_solution(
        self, q_init: np.ndarray, left_indices: list[int], right_indices: list[int]
    ) -> None:
        """Adopt the IK worker's initial solution + per-arm joint index maps."""
        if self._parking:
            # A fresh worker handshake (a disconnected session enabled again)
            # is the only exit from shutdown-park mode.
            self._parking = False
            self._park_grippers = None
            self._reset_goal = "rest"
            self.reset_error = None
        self._hold_target(np.asarray(q_init, dtype=np.float32))
        self.left_indices = left_indices
        self.right_indices = right_indices

    def seed_filters(
        self, cur_left: np.ndarray | None, cur_right: np.ndarray | None
    ) -> None:
        """Reset the EMA + trapezoidal filters to the current arm positions.

        ``cur_left`` / ``cur_right`` are ``(>=8,)`` position vectors (7 arm
        joints + gripper); ``None`` skips that arm. Seeding here means the first
        step produces no transient.
        """
        if cur_left is not None:
            seed_l = np.append(cur_left[:7], self.l_grip)
            self.ema_left.reset(seed=seed_l)
            self.notch_left.reset(seed_l[:7])
            self.smooth_left.reset(seed=seed_l[:7])
        if cur_right is not None:
            seed_r = np.append(cur_right[:7], self.r_grip)
            self.ema_right.reset(seed=seed_r)
            self.notch_right.reset(seed_r[:7])
            self.smooth_right.reset(seed=seed_r[:7])
        # The command is being re-adopted to the measured arm: the output
        # guard must not rate-limit across the adoption (the arm is already
        # there; clamping would command it back toward the stale position).
        self._last_cmd = None

    def set_startup_trajectory(self, trajectory: object) -> None:
        """Queue the IK worker's startup trajectory for playback in compute_output."""
        if trajectory:
            self.reset_interp.set_trajectory(trajectory, self.l_grip, self.r_grip)

    def resync_to_positions(
        self, cur_left: np.ndarray | None, cur_right: np.ndarray | None
    ) -> None:
        """Re-adopt the measured arm positions after an out-of-band move.

        Call while the IK loop is paused (:meth:`pause_ik`), after the arms
        were moved outside teleop (e.g. hand-guided under gravity comp):
        writes the measured joints into the raw IK solution ``q`` — so the
        next reset plans from where the arms actually are — and re-seeds the
        grips and smoothing filters so the first command back out produces no
        transient. ``cur_left`` / ``cur_right`` are ``(>=8,)`` position
        vectors (7 arm joints + gripper, gripper normalized [0, 1]); ``None``
        skips that arm.
        """
        if self.q is not None:
            q = self.q.copy()
            if cur_left is not None and self.left_indices:
                q[self.left_indices] = np.asarray(cur_left[:7], dtype=np.float32)
            if cur_right is not None and self.right_indices:
                q[self.right_indices] = np.asarray(cur_right[:7], dtype=np.float32)
            self._hold_target(q)
        self.set_initial_grips(
            float(cur_left[7]) if cur_left is not None and len(cur_left) > 7 else None,
            float(cur_right[7])
            if cur_right is not None and len(cur_right) > 7
            else None,
        )
        self.seed_filters(cur_left, cur_right)

    def hold_measured_pose(
        self, cur_left: np.ndarray | None, cur_right: np.ndarray | None
    ) -> None:
        """Make the next commands hold the measured pose (a park that stopped early).

        A shutdown park that ends on contact, its cap, an abort or a refused
        plan leaves the arms wherever they stopped, and the owner then
        releases the robot with the motors still holding instead of torquing
        them off (raised arms would fall). This re-targets the command stream
        to where the arms *are*, so the held command does not keep pressing
        toward the abandoned path (into whatever the arms hit): IK paused,
        any reset dropped, target and filters re-seeded at the measured
        joints. In shutdown-park mode the grippers keep the grasp snapshotted
        when the park began, so a held object is not let go. Arguments as in
        :meth:`resync_to_positions`. Safe from any thread.
        """
        self.pause_ik()
        self.cancel_reset()
        grips = self._park_grippers if self._parking else None
        self.resync_to_positions(cur_left, cur_right)
        if grips is not None:
            self.set_initial_grips(*grips)
            self.seed_filters(cur_left, cur_right)

    # ------------------------------------------------------------------
    # Taking the arms over from another command source
    # ------------------------------------------------------------------

    def sync_to_measured(
        self,
        left: np.ndarray,
        right: np.ndarray,
        *,
        conn: multiprocessing.connection.Connection | None = None,
        defer_seed: bool = False,
    ) -> int:
        """Seat the worker's joints and this core's state at the arms' pose.

        For a takeover after something else moved the arms (a policy, the
        Teleop page): the worker's own last solution is stale, and engaging
        or resetting from it would drag the arms back toward it. ``left`` /
        ``right`` are ``(8,)`` poses (7 arm joints, then the gripper).

        Sends the worker ``("sync", left, right)`` and adopts its reply as a
        stationary target, then seeds the grips and the smoothing filters at
        the pose. Call on the IK thread, between frame dispatches (``conn``
        defaults to the pipe :meth:`run_ik_loop` serves). With
        ``defer_seed`` the filters are seeded by the next
        :meth:`compute_output` on the control thread instead, so a control
        tick never sees a half-seeded filter; :attr:`seeded_seq` then reaches
        the returned sequence number. Raises when the worker does not answer.
        """
        conn = conn if conn is not None else self._ik_conn
        if conn is None:
            raise RuntimeError("no IK worker pipe to sync through")
        left = np.asarray(left, dtype=np.float32)
        right = np.asarray(right, dtype=np.float32)
        conn.send(("sync", left[:7].copy(), right[:7].copy()))
        result = recv_with_timeout(conn, _SYNC_RECV_TIMEOUT)
        if result is None:
            # The worker still answers later; the IK loop discards that reply.
            self._note_ik_timeout(_SYNC_RECV_TIMEOUT)
        if not (isinstance(result, tuple) and result[0] == "synced"):
            raise RuntimeError(f"unexpected sync reply from IK worker: {result!r}")
        # _hold_target, not a bare ``self.q =``: run_ik_loop's set_target()
        # keeps starting playback segments toward the worker's echoed q even
        # while disengaged, and compute_output prefers the segment over
        # ``q`` — a leftover segment still points at the worker's pre-sync
        # (stale) solution. Adopting via _hold_target clears it.
        self._hold_target(np.asarray(result[1], dtype=np.float32))
        self._sync_seq += 1
        seq = self._sync_seq
        if defer_seed:
            self._pending_seed = (left.copy(), right.copy(), seq)
        else:
            self.l_grip = float(left[7])
            self.r_grip = float(right[7])
            self.seed_filters(left, right)
            self.seeded_seq = seq
        return seq

    def note_arms_moved(self) -> None:
        """Something else moved the arms off the rest pose: a stop must park."""
        self._at_rest = False

    @property
    def rest_target(self) -> np.ndarray | None:
        """Where the last return to rest ended (the rest pose, moved clear
        of Jelly's deck at the lift height then), as ``(14,)`` radians: the
        left arm's joints, then the right's. None before the first. An arm
        still there is at rest."""
        target = self._rest_target
        if target is None or not self.left_indices or not self.right_indices:
            return None
        return np.concatenate(
            [target[self.left_indices], target[self.right_indices]]
        ).astype(np.float32)

    def _apply_pending_seed(self) -> None:
        """Seed the filters at a deferred sync's pose (control thread)."""
        pending = self._pending_seed
        if pending is None:
            return
        self._pending_seed = None
        left, right, seq = pending
        self.l_grip = float(left[7])
        self.r_grip = float(right[7])
        self.seed_filters(left, right)
        self.seeded_seq = seq

    def _handover_sync(self, conn: multiprocessing.connection.Connection) -> bool:
        """Take the arms from :attr:`handover`'s source if it holds them (IK thread).

        Returns False when the source holds them and the sync failed: the
        caller must not engage or plan from the stale target.
        """
        hook = self.handover
        if hook is None:
            return True
        pose = hook.handover_pose()
        if pose is None:
            return True
        try:
            seq = self.sync_to_measured(pose[0], pose[1], conn=conn, defer_seed=True)
        except Exception:  # noqa: BLE001 - the other source keeps the arms
            self._logger.exception("Could not take the arms over from the page")
            hook.handover_failed()
            return False
        hook.handover_synced(seq)
        return True

    # ------------------------------------------------------------------
    # Reset control
    # ------------------------------------------------------------------

    def note_frame_reset(self, reset: bool) -> None:
        """Latch a reset on the rising edge of the VR reset button.

        Called from the VR frame callback for every frame so a short press
        can't be missed while the IK loop blocks on ``conn.recv``. Doubles as
        the pose-stream heartbeat for the stale-stream auto-disengage (see
        :meth:`_maybe_disengage_stale`).
        """
        self._last_frame_time = time.perf_counter()
        if reset and not self._prev_reset and not self._parking:
            self._reset_latched = True
            # The operator answered a lost-link alert by sending the arms home.
            self.clear_alert("link")
        self._prev_reset = reset

    def request_reset(self) -> None:
        """Programmatically trigger a return-to-rest move. Safe from any thread."""
        self._reset_goal = "rest"
        self._reset_latched = True
        self.clear_alert("link")
        self._invalidate_raw_tcp()

    def release_hold(self) -> None:
        """End a limp contact hold with the arms held where they are, with
        no return to rest: the caller moves them on (the Teleop page's Go to
        rest, which plans around the 3D scene). Safe from any thread."""
        self._hold_release = True

    def note_tracking_quality(self, frame: object) -> None:
        """Retain raw-frame diagnostics even while the IK worker is busy."""
        quality = getattr(frame, "tracking_quality", None)
        if isinstance(quality, dict):
            self._tracking_quality_sample = (dict(quality), time.perf_counter())

    def _invalidate_raw_tcp(self, *, tracking_lost: bool = False) -> None:
        if not self._record_raw_tcp:
            return
        with self._raw_tcp_lock:
            # Latch a loss only when there is an engagement to end. Invalid
            # frames keep arriving while rigs are set down or tracking is
            # still being checked; re-latching then would disengage (and
            # broadcast tracking=false) on every IK iteration.
            engaged = self._raw_tcp_mapping is not None or (
                self.left_enabled or self.right_enabled
            )
            self._raw_tcp_epoch += 1
            self._raw_tcp_mapping = None
            self.last_tcp_snapshot = None
            self.last_pose_host_ts = None
            self._raw_tcp_tracking_lost |= tracking_lost and engaged

    def note_raw_tcp_frame(self, frame: object) -> None:
        """Publish a calibrated raw Mantis sample without waiting for IK.

        Called on receipt, after host-clock conversion. Missing/late captures
        are never restamped, and any invalid tracking frame invalidates the
        engage anchor even if it recovers while the solver is busy.
        """
        if not self._record_raw_tcp:
            return
        flags = self._validated_tracking_flags(frame)
        quality = getattr(frame, "tracking_quality", None)
        quality_failed = isinstance(quality, dict) and quality.get("status") == "error"
        if not all(flags.values()) or quality_failed:
            self._invalidate_raw_tcp(tracking_lost=True)
            return
        if getattr(frame, "reset", False):
            self._invalidate_raw_tcp()
            return
        try:
            with self._raw_tcp_lock:
                self._publish_raw_tcp_locked(frame)
        except ValueError as exc:
            self._invalidate_raw_tcp(tracking_lost=True)
            self._logger.warning("Raw tracker TCP rejected: %s", exc)

    def _publish_raw_tcp_locked(self, frame: object) -> None:
        mapping = self._raw_tcp_mapping
        if (
            mapping is None
            or not (self.left_enabled and self.right_enabled)
            or self._engage_blocked
            or self.is_resetting
            or self._ik_paused
        ):
            return
        stamp = getattr(frame, "t_host", None)
        now = time.perf_counter()
        if stamp is None or not 0.0 <= now - stamp <= _RAW_TCP_MAX_AGE_S:
            return
        previous = self.last_tcp_snapshot
        if (
            previous is not None
            and previous.pose_host_ts is not None
            and stamp <= previous.pose_host_ts
        ):
            return
        self._publish_tcp_pose(mapping.map_frame(frame), stamp)
        self.last_pose_host_ts = stamp

    def _adopt_raw_tcp_mapping(
        self, message: dict[str, Any] | None, epoch: int, frame: object
    ) -> None:
        if not self._record_raw_tcp or message is None:
            return
        with self._raw_tcp_lock:
            if epoch != self._raw_tcp_epoch or self._raw_tcp_tracking_lost:
                return
            if (
                not (self.left_enabled and self.right_enabled)
                or self._engage_blocked
                or self.is_resetting
                or self._ik_paused
            ):
                return
            if self._raw_tcp_mapping is None:
                self._raw_tcp_mapping = AbsoluteTCPMapping.from_message(message)
                # The engage reply is normally immediate (no solve). Use its
                # actual sample only if still fresh; the next incoming sample
                # will take over without waiting for any subsequent reply.
                self._publish_raw_tcp_locked(frame)

    def tracking_quality(self) -> dict[str, Any] | None:
        sample = self._tracking_quality_sample
        if sample is None:
            return None
        quality, received_at = sample
        result = dict(quality)
        if time.perf_counter() - received_at > 0.5:
            result["status"] = "error"
            result["reasons"] = [
                "Tracking diagnostics stopped arriving. Restore the tracker connection."
            ]
        return result

    def begin_park(self) -> None:
        """Enter shutdown-park mode (the owner, before its teardown park).

        From here until a fresh worker handshake (:meth:`set_solution`) the
        park owns the arms: tracking is disengaged, the grips and the
        headset's reset button are ignored, and every reset leg the owner
        latches (:meth:`request_reset`, then :meth:`request_zero`) plays
        with the grippers held at their last *commanded* value instead of
        ramping open — a parked arm may still be holding something, and the
        grasp force lives in the commanded-vs-measured gap, so the snapshot
        is taken once, here, from the command stream. A reset already playing
        (an X press, the startup move) has its gripper ramp frozen at the
        same snapshot, so it can't keep opening the grippers only for the
        zero leg to close them again. Safe from any thread.
        """
        last = self._last_cmd
        if last is not None:
            self._park_grippers = (float(last[7]), float(last[15]))
        else:
            self._park_grippers = (float(self.l_grip), float(self.r_grip))
        # Flag first, then freeze: the IK thread re-checks the flag after it
        # adopts a plan, so whichever side runs second freezes the ramp.
        self._parking = True
        self.reset_interp.freeze_grippers(*self._park_grippers)

    def request_zero(self) -> None:
        """Latch a collision-aware move of both arms to all-zero joints.

        The second leg of the shutdown park, once :meth:`request_reset` has
        brought the arms home. Only valid in shutdown-park mode: zero is a
        torque-off pose, not a teleop one. Safe from any thread.
        """
        if not self._parking:
            raise RuntimeError("request_zero() needs begin_park() first")
        self._reset_goal = "zero"
        self._reset_latched = True

    @property
    def is_parking(self) -> bool:
        """True from :meth:`begin_park` until a fresh worker handshake."""
        return self._parking

    @property
    def box_available(self) -> bool:
        """Whether this session has box mode: only with a parcel gripper
        (``VRTeleopConfig.gripper``)."""
        return is_parcel_gripper(self.config.gripper)

    def set_box_mode(self, enabled: bool) -> None:
        """Switch box mode on/off (headset HUD / control panel / SDK). Safe
        from any thread.

        Takes effect on the IK thread at the next frame: switching while
        engaged disengages first, so the new mode's engage rule applies from
        a deliberate engage. Switching off while a led pair holds the angled
        grasp levels it first (``_begin_box_exit``); a return-to-rest
        (:meth:`request_reset`, the headset's X) switches box mode off itself.

        Raises:
            ValueError: Switching it on without the parcel gripper
                (:attr:`box_available`).
        """
        self.set_live("box_mode", bool(enabled))

    def set_reengage(self, mode: str) -> None:
        """Select the re-engage behaviour, ``"clutch"`` or ``"ramp"`` (see
        ``VRTeleopConfig.reengage``). Safe from any thread; applies to the
        next grip edge.
        """
        if mode not in ("clutch", "ramp"):
            raise ValueError(f"reengage mode must be 'clutch' or 'ramp', not {mode!r}")
        self.set_live("reengage", mode)

    # Config fields that may change while a session runs. ``core`` fields are
    # read live by this class; ``worker`` fields are also forwarded to the IK
    # subprocess (whose config is a pickled copy) as ``("set", key, value)``.
    _LIVE_CORE_FIELDS = frozenset(
        {
            "hold_to_engage",
            "teleop_max_vel",
            "box_squeeze_torque",
            "box_lead_hand",
            "haptics",
            "haptic_near",
            "haptic_torque",
        }
    )
    _LIVE_WORKER_FIELDS = frozenset(
        {
            "position_multiplier",
            "rotation_multiplier",
            "reengage_ramp_speed",
            "reengage_ramp_min_s",
            "box_width_speed",
            "box_align_duration",
            "box_flush_deg",
            "box_grasp",
            "box_face_left",
            "box_face_right",
            "box_grip_tilt",
            "box_elbow_out",
            "box_elbow_weight",
            "box_squeeze_lean",
            "box_squeeze_trim",
            "box_squeeze_force",
        }
    )

    def set_live(self, key: str, value: object) -> None:
        """Queue a live change to a session mode or config field.

        ``key`` is ``"box_mode"``, ``"reengage"``, or one of the
        :class:`VRTeleopConfig` fields in ``_LIVE_CORE_FIELDS`` /
        ``_LIVE_WORKER_FIELDS``. Safe from any thread; applied on the IK
        thread before the next frame (see :meth:`_apply_live_requests`).
        Unknown keys raise ``KeyError`` so callers can't silently misspell a
        field; switching box mode on without the parcel gripper raises
        ``ValueError``.
        """
        if key not in ("box_mode", "reengage") and not (
            key in self._LIVE_CORE_FIELDS or key in self._LIVE_WORKER_FIELDS
        ):
            raise KeyError(f"{key!r} is not a live-adjustable teleop setting")
        if key == "box_mode" and value and not self.box_available:
            raise ValueError(
                f"box mode needs the parcel gripper (gripper={self.config.gripper!r})"
            )
        with self._live_lock:
            self._live_requests[key] = value

    def live_value(self, key: str) -> object:
        """Current value of a live setting (see :meth:`set_live`)."""
        if key == "box_mode":
            return self.box_mode
        if key == "reengage":
            return self.reengage
        return getattr(self.config, key)

    def clear_reset_request(self) -> None:
        """Consume a pending reset latch without acting on it.

        Used when a discard/rerecord already returns to rest, so the latched
        reset press shouldn't also trigger a rest-pose move.
        """
        self._reset_latched = False

    def cancel_reset(self) -> None:
        """Abandon a pending, planning, or playing reset move.

        Clears the latch, cancels any trajectory playback, and marks an
        in-flight planning dispatch so its result is dropped when it returns
        (the blocking round trip itself can't be interrupted). Used by
        guarded moves that bail out on contact: call :meth:`pause_ik` first
        so no new dispatch can start, then this. Safe from any thread.
        """
        self._reset_latched = False
        self._reset_goal = "rest"
        self._reset_cancel = True
        self.reset_interp.clear()

    @property
    def reset_pending(self) -> bool:
        """True while a reset press is latched but not yet dispatched.

        Distinct from :attr:`is_resetting`, which also covers planning and
        playback: a paused IK loop holds the latch (see :meth:`pause_ik`),
        so this is the "operator asked to go home" signal a hold loop waits
        on.
        """
        return self._reset_latched

    @property
    def is_resetting(self) -> bool:
        """True while a reset is pending, being planned, or playing back."""
        return (
            self._reset_latched
            or self._reset_dispatching
            or self.reset_interp.is_active()
        )

    @property
    def at_rest(self) -> bool:
        """True while the last completed move left the arms in the rest pose.

        Cleared the moment tracking engages and set again when a reset
        trajectory is adopted or played out, so it answers "would a
        return-to-rest move the arms at all?" — the question a teardown park
        asks before commanding anything.
        """
        return self._at_rest

    # ------------------------------------------------------------------
    # IK pipeline pause (out-of-band moves)
    # ------------------------------------------------------------------

    def pause_ik(self) -> None:
        """Idle the IK loop while the arms are moved out-of-band.

        While paused, VR frames are not dispatched (grips can't engage
        tracking) and a latched reset press is held instead of dispatched, so
        it can't plan from a solution that no longer matches the hand-guided
        arms. Re-sync with :meth:`resync_to_positions`, then
        :meth:`resume_ik`. Safe to call from any thread.
        """
        self._ik_paused = True
        self._invalidate_raw_tcp()

    def resume_ik(self) -> None:
        """Resume the IK loop after :meth:`pause_ik`.

        A reset latched during the pause dispatches on the next IK loop
        iteration, planning from the (re-synced) current ``q``.
        """
        if self._tracking_lost is not None:
            # A fault ended tracking for good: a hold that ends on reset must
            # not let the grips engage again.
            return
        self._ik_paused = False

    @property
    def ik_paused(self) -> bool:
        """True while the IK pipeline is frozen for an out-of-band move.

        The pause brackets every limp gravity-comp hold, so this doubles as
        "the arms are hand-guidable rather than position-controlled" — a
        teardown park must not pull limp arms anywhere.
        """
        return self._ik_paused

    def push_torques(self) -> dict[str, np.ndarray]:
        """Each arm's push now: its low-passed torque residual (measured
        minus model gravity, Nm) less the weight its gripper holds, per arm
        joint. What the haptics play; empty without torque feedback (sim).

        The control loop refreshes it (:meth:`maybe_broadcast_haptics`);
        reading it costs that loop nothing. Safe from any thread.
        """
        return {side: np.array(push) for side, push in self._push.items()}

    # ------------------------------------------------------------------
    # Engage block (owner can't follow tracking right now)
    # ------------------------------------------------------------------

    def block_engage(self) -> None:
        """Ignore the grips until :meth:`unblock_engage`.

        For windows where nothing is streaming the tracking target to the
        arms — e.g. collect-data saving an episode after the return to rest.
        An engage there would still move the IK target, so the arms would
        jump to the controller once commanding resumes. An arm that is
        engaged when the block lands is disengaged on the next frame.
        Safe to call from any thread.
        """
        self._engage_release_required = True
        self._engage_blocked = True
        self._invalidate_raw_tcp()

    def unblock_engage(self) -> None:
        """Lift :meth:`block_engage`.

        Engaging still needs both grips released first, then a fresh
        both-grips squeeze. Safe to call from any thread.
        """
        self._engage_blocked = False

    def _reject_engage_request(self, frame: object) -> None:
        """Tell a managed bridge to lower a lock request refused by a gate."""
        if not (bool(frame.l_lock) and bool(frame.r_lock)):
            self._last_engage_rejection_t = None
            return
        if self._broadcast_json is None:
            return
        now = time.perf_counter()
        # Retry on a persistent high request in case the bridge was
        # reconnecting when the first rejection was broadcast.
        if (
            self._last_engage_rejection_t is None
            or now - self._last_engage_rejection_t >= 1.0
        ):
            self._broadcast_json({"type": "engage_rejected", "reason": "blocked"})
            self._last_engage_rejection_t = now

    # ------------------------------------------------------------------
    # Engage toggle + IK target (IK thread)
    # ------------------------------------------------------------------

    @property
    def teleop_enabled(self) -> bool:
        """True while at least one arm is engaged (tracking)."""
        return self.left_enabled or self.right_enabled

    def box_stick_frame(self, frame: Any, now: float | None = None) -> Any:
        """The frame to hand Jelly, box mode's stick clicks split into tap and hold.

        Outside box mode the frame comes back as is. In box mode a stick
        click does one of two things, told apart by how long it is held:
        a **tap** — one stick pressed and released within ``_BOX_TAP_S``,
        the other stick up throughout — switches the grasp
        (``box_grasp``: straight / flush) while a grip leads the pair, and
        never reaches the lift; a **hold** past ``_BOX_TAP_S`` runs Jelly's
        lift (right raises, left lowers), from then until the release. Box
        mode's lift is on the clicks because the right stick's forward/back,
        the lift outside box mode, is the grip width here. Until a press
        has lasted that long its click is cleared from the frame Jelly gets
        (a copy). The right stick is also locked to the axis pushed
        further (:func:`~almond_axol.teleop.box.right_stick_axis`), so
        squeezing doesn't turn the base. Both sticks pressed
        together — the box-mode toggle gesture — are never a tap.

        Call once per received frame (VR thread), before Jelly; the same
        frame object handed over again returns the same result, so Jelly's
        stale-frame check still holds. The grasp switch is queued
        (:meth:`set_live`) and flipped against the session's value on the
        IK thread.
        """
        if frame is self._sticks_in:
            return self._sticks_out
        now = time.perf_counter() if now is None else now
        held: dict[str, bool] = {}
        for side, other in (("l", "r"), ("r", "l")):
            pressed = bool(getattr(frame, f"{side}_stick_click", False))
            other_pressed = bool(getattr(frame, f"{other}_stick_click", False))
            down = self._click_down[side]
            if pressed:
                if down is None:
                    self._click_down[side] = down = now
                    self._click_tap[side] = not other_pressed
                elif other_pressed:
                    self._click_tap[side] = False
                held[side] = now - down >= _BOX_TAP_S
                continue
            if (
                down is not None
                and self._click_tap[side]
                and now - down < _BOX_TAP_S
                and self.box_mode
                and self._box_leader is not None
            ):
                self._logger.info("Box grasp: switching (stick tap)")
                self.set_live("box_grasp", "toggle")
            self._click_down[side] = None
            self._click_tap[side] = False
            held[side] = False
        out = frame
        if self.box_mode:
            masked = {
                f"{side}_stick_click": False
                for side in ("l", "r")
                if getattr(frame, f"{side}_stick_click", False) and not held[side]
            }
            # The right stick is locked to its dominant axis: while
            # forward/back (the grip width) outweighs left/right, Jelly
            # doesn't turn (right_stick_axis).
            stick_x, _ = right_stick_axis(frame.r_stick_x, frame.r_stick_y)
            if stick_x != frame.r_stick_x:
                masked["r_stick_x"] = stick_x
            if masked:
                out = frame.model_copy(update=masked)
        self._sticks_in, self._sticks_out = frame, out
        return out

    def spring_caps(self) -> dict[Joint, float] | None:
        """Per-joint spring-torque caps the arms should run under right now.

        Box mode's caps: ``config.box_wrist_torque`` (Nm) on each of
        :data:`BOX_WRIST_JOINTS` and ``config.box_squeeze_torque`` on each of
        :data:`BOX_SQUEEZE_JOINTS` (either ``0`` = off), in force the whole
        time box mode is on — leading, frozen holding a box, or between
        engages — except during a return-to-rest (:attr:`is_resetting`),
        whose joint-space move wants the joints' full authority. ``None``
        means no caps (plain teleop, box mode with both caps 0, a reset). The
        adapter applies the result to the robot before each control tick
        (``set_spring_caps``); the caps ride the next command to the
        realtime core. Cheap and pure — safe to call every cycle.
        """
        if not self.box_mode or self.is_resetting:
            return None
        caps: dict[Joint, float] = {}
        wrist = float(self.config.box_wrist_torque)
        if wrist > 0.0:
            caps.update({joint: wrist for joint in BOX_WRIST_JOINTS})
        squeeze = float(self.config.box_squeeze_torque)
        if squeeze > 0.0:
            caps.update({joint: squeeze for joint in BOX_SQUEEZE_JOINTS})
        return caps or None

    # Headset alert (title, detail) when the pose stream stops while engaged
    # (see _maybe_disengage_stale). A flow where something else takes over
    # the arms on a lost link overrides it.
    _LINK_ALERT = (
        "Tracking stopped",
        "The headset stopped sending poses, so the arms are holding where "
        "they are. Squeeze both grips to re-engage, or press X to return to "
        "rest.",
    )

    def _broadcast(self, enabled: bool) -> None:
        """Push the engage state to the headset; an engage clears any alert.

        Every engage edge in the core goes through here, so a deliberate
        re-engage after a fault always takes the fault's alert down.
        """
        if enabled:
            self.clear_alert()
        self._broadcast_tracking(enabled)

    @property
    def alert(self) -> dict[str, str] | None:
        """The current headset alert (``kind``, ``title``, ``detail``) or ``None``."""
        with self._alert_lock:
            return None if self._alert is None else dict(self._alert)

    def raise_alert(self, kind: str, title: str, detail: str) -> None:
        """Show an alert in the headset until it is cleared.

        Raise one whenever a fault, not the operator, stops the arms
        following the controllers, so the operator never mistakes still or
        limp arms for tracked ones. ``title`` says what happened and
        ``detail`` what to do next. ``kind`` names the cause (``contact``,
        ``blocked``, ``fault``, ``link``, ``session``, ...) so a recovery can
        clear its own alert without taking down a newer one. Safe from any
        thread.
        """
        alert = {"kind": kind, "title": title, "detail": detail}
        with self._alert_lock:
            if alert == self._alert:
                return
            lost = self._tracking_lost
            if lost is not None and kind not in (lost, "session"):
                # Tracking is gone for good: keep saying why. Only the
                # session's own teardown message may replace it.
                return
            self._alert = alert
            push = self._broadcast_alert
            if push is not None:
                push(dict(alert))

    @property
    def tracking_lost(self) -> str | None:
        """Why tracking ended for good (an alert kind), or ``None``."""
        return self._tracking_lost

    def stop_tracking_for_good(self, kind: str, title: str, detail: str) -> None:
        """Latch a fault that ends tracking for the rest of the session.

        Freezes the IK pipeline (the grips can't engage again), disengages
        both arms and raises the alert, once. For faults nothing in the
        session can recover from: the IK worker died, or the realtime core
        went limp. Safe from any thread.
        """
        with self._alert_lock:
            if self._tracking_lost is not None:
                return
            self._tracking_lost = kind
        self.pause_ik()
        self._disengage_all(f"Teleop disabled ({kind})")
        self.raise_alert(kind, title, detail)

    def check_robot_limp(self, robot: object) -> None:
        """Stop tracking for good once the realtime core has gone limp.

        A limp core (a motor went silent, or a runaway on the firmware
        position loop) leaves every arm joint at zero stiffness for the rest
        of the session and streams gravity comp instead of following the
        controllers. Call every control tick with the hardware robot; a
        robot without ``limp`` (the sim) never trips it.
        """
        if self._tracking_lost is not None or robot is None:
            return
        limp = getattr(robot, "limp", None)
        if not isinstance(limp, str):
            return
        self._logger.warning("Tracking stopped: the motors went limp (%s)", limp)
        self.stop_tracking_for_good(
            "limp",
            "Arms limp: motor fault",
            "The arms stopped following the controllers and are weightless "
            "for the rest of the session. Guide them down by hand, then stop "
            "the session from the control panel.",
        )

    def clear_alert(self, *kinds: str) -> None:
        """Take the headset alert down (only if its kind is in ``kinds``, if given)."""
        with self._alert_lock:
            if self._alert is None:
                return
            if kinds and self._alert["kind"] not in kinds:
                return
            self._alert = None
            push = self._broadcast_alert
            if push is not None:
                push(None)

    def _disengage_all(self, log_message: str | None = None) -> None:
        """Disengage both arms and clear the edge/ramp state (IK thread).

        Used by every non-toggle disengage path — reset adoption, the
        stale-stream watchdog, a tracking contact trip — so re-engaging
        afterwards always requires a deliberate both-grips engage.
        """
        was_enabled = self.teleop_enabled
        self._invalidate_raw_tcp()
        self.left_enabled = False
        self.right_enabled = False
        self._prev_both = False
        self._prev_l_lock = False
        self._prev_r_lock = False
        self._require_both_engage = True
        self._l_inhibit = True
        self._r_inhibit = True
        self._engage_time = None
        self._box_leader = None
        if self._arm_stowing:
            self._logger.info("Arm stow: cancelled")
            self._arm_stowing = False
            self._stowing = False
            self._stow_pulse = False
        if self.config.absolute_mode:
            # A forced stop invalidates the absolute world→base anchor. This
            # covers explicit bad-tracking frames as well as a total WebXR
            # stream gap (where no frame exists to carry l/r_tracked=False),
            # resets, and contact stops.
            self._tracking_reengage_blocked = True
            self._tracking_release_seen = False
        if log_message is not None and was_enabled:
            self._logger.info(log_message)
        self._broadcast(False)

    def _apply_live_requests(self) -> None:
        """Apply queued :meth:`set_live` requests (IK thread, before a frame).

        Mode switches log and notify ``broadcast_mode``; config fields are
        written to :attr:`config` (and queued for the worker when it owns a
        copy — flushed by ``run_ik_loop`` right before the next dispatch).
        """
        with self._live_lock:
            requests = self._live_requests
            self._live_requests = {}
        if self._box_exit_deadline is not None and "box_mode" not in requests:
            self._finish_box_exit()
        # A no-op request (value already current) still notifies, so every
        # ``set`` a client sends is answered with the server's state.
        for key, value in requests.items():
            if key == "box_mode":
                want = bool(value)
                if want:
                    # Switching (back) on cancels a deferred exit.
                    self._box_exit_deadline = None
                if want != self.box_mode:
                    if not want and self._begin_box_exit():
                        # Answered (with the mode actually applied) once
                        # the pair has left the angled grasp.
                        continue
                    self._set_box_mode(want)
                self._notify_mode("box_mode", want)
            elif key == "reengage":
                mode = str(value)
                if mode != self.reengage:
                    self.reengage = mode
                    self._logger.info(
                        "Re-engage: %s",
                        "ramp (the arm comes to the controller)"
                        if mode == "ramp"
                        else "clutch (the controller matches the arm)",
                    )
                self._notify_mode("reengage", mode)
            else:
                if key == "box_grasp" and value == "toggle":
                    if self._box_exit_deadline is not None:
                        continue  # leaving box mode: the exit owns the grasp
                    value = "straight" if self.config.box_grasp == "flush" else "flush"
                field_type = type(getattr(self.config, key))
                coerced = (
                    field_type(value) if field_type in (bool, int, float) else value
                )
                if coerced != getattr(self.config, key):
                    setattr(self.config, key, coerced)
                    if key == "teleop_max_vel" and self._engage_time is None:
                        # Not inside the post-engage ramp (which writes the
                        # cap itself every tick from the config): apply now.
                        self.smooth_left.max_vel = float(coerced)
                        self.smooth_right.max_vel = float(coerced)
                    if key in self._LIVE_WORKER_FIELDS:
                        self._worker_updates.append((key, coerced))
                        if key in self._WORKER_OWNED:
                            self._worker_pending[key] = coerced
                    self._logger.info("Live setting %s = %s", key, coerced)
                self._notify_mode(key, coerced)

    def _set_box_mode(self, want: bool, engage: bool = True) -> None:
        """Apply a box-mode switch now (IK thread): disengage, flip, log.

        With ``engage`` (the default for an operator's switch; a
        return-to-rest passes ``False``) the next frame engages the new
        mode's arms at once, see :meth:`_maybe_auto_engage`.
        """
        self._box_exit_deadline = None
        self._auto_engage_until = None
        if want == self.box_mode:
            return
        if self.teleop_enabled:
            self._disengage_all("Teleop disabled (mode switch)")
        self.box_mode = want
        self._logger.info(
            "Box mode %s", "on: one grip engages both arms" if want else "off"
        )
        if engage:
            self._auto_engage_until = time.perf_counter() + _AUTO_ENGAGE_WINDOW_S

    def _lead_hand(self) -> str:
        """``config.box_lead_hand`` normalised to ``"left"`` / ``"right"``."""
        hand = str(getattr(self.config, "box_lead_hand", "right")).strip().lower()
        return "left" if hand == "left" else "right"

    def _maybe_auto_engage(self, frame: object) -> None:
        """Engage the arms on the first frame after a mode switch (IK thread).

        Into box mode the pair engages led by ``config.box_lead_hand`` —
        the grippers blend into the pair from where they are first, as on
        any box engage — and out of it both arms engage together, so with
        ``"ramp"`` re-engage they blend back out to where the controllers
        are. No grip needed either way. Skipped if the frame comes later
        than :data:`_AUTO_ENGAGE_WINDOW_S` after the switch (nobody in the
        headset: the usual grip engage applies), while a return-to-rest is
        under way, in dead-man (``hold_to_engage``) sessions, or if the
        arms are somehow engaged already.
        """
        until = self._auto_engage_until
        if until is None:
            return
        self._auto_engage_until = None
        if (
            time.perf_counter() > until
            or self.teleop_enabled
            or self.is_resetting
            or self.config.hold_to_engage
        ):
            return
        l_lock = bool(frame.l_lock)
        r_lock = bool(frame.r_lock)
        if self.box_mode:
            leader = self._lead_hand()
            self._box_leader = leader
            self._logger.info(
                "Teleop enabled (box mode, %s hand leads — switched on)", leader
            )
        else:
            self._logger.info("Teleop enabled (both arms — box mode switched off)")
        self.left_enabled = True
        self.right_enabled = True
        self._require_both_engage = False
        self._broadcast(True)
        self._start_engage_ramp()
        # A grip already held at the switch is not an edge on this frame.
        self._prev_both = l_lock and r_lock
        self._prev_l_lock = l_lock
        self._prev_r_lock = r_lock

    def _start_engage_ramp(self) -> None:
        """Begin the out-of-rest velocity ramp (``engage_max_vel`` →
        ``teleop_max_vel`` over ``engage_duration``) if the arms were at rest."""
        if self._at_rest:
            self.smooth_left.max_vel = self.config.engage_max_vel
            self.smooth_right.max_vel = self.config.engage_max_vel
            self._engage_time = time.perf_counter()
            self._at_rest = False

    def _begin_box_exit(self) -> bool:
        """Start leaving box mode from the angled grasp; ``True`` if deferred.

        Leaving box mode while the led pair holds the angled (``"flush"``)
        grasp would hand plain teleop two wrists yawed into the box, and the
        re-engage ramp then blends each arm out from there. So the grasp is
        switched back to ``"straight"`` first — the worker re-blends the pair
        level over ``box_align_duration`` while the grip keeps leading — and
        the mode switch itself waits for that (:meth:`_finish_box_exit`).
        Nothing to undo (straight grasp, or no grip leading so the pair
        can't move anyway): returns ``False`` and the caller exits at once.
        """
        if self._box_exit_deadline is not None:
            # Asked again while waiting: exit now.
            return False
        cfg = self.config
        grasp = str(getattr(cfg, "box_grasp", "straight")).strip().lower()
        if grasp != "flush" or not self.teleop_enabled:
            return False
        self._box_exit_deadline = (
            time.perf_counter()
            + float(getattr(cfg, "box_align_duration", 0.0))
            + _BOX_EXIT_MARGIN_S
        )
        self._set_worker_field("box_grasp", "straight")
        self._logger.info("Box mode off: leaving the angled grasp first")
        return True

    def _finish_box_exit(self) -> None:
        """Complete a deferred box-mode exit once the pair is level (or let go)."""
        deadline = self._box_exit_deadline
        if deadline is None:
            return
        if time.perf_counter() < deadline and self.teleop_enabled:
            return
        self._set_box_mode(False)
        self._notify_mode("box_mode", False)

    def _set_worker_field(self, key: str, value: object) -> None:
        """Change a worker-mirrored config field from the core (IK thread)."""
        if value == getattr(self.config, key):
            return
        setattr(self.config, key, value)
        if key in self._LIVE_WORKER_FIELDS:
            self._worker_updates.append((key, value))
            if key in self._WORKER_OWNED:
                self._worker_pending[key] = value
        self._notify_mode(key, value)

    def _notify_mode(self, key: str, value: object) -> None:
        if self._broadcast_mode is not None:
            self._broadcast_mode(key, value)

    def update_engage(self, frame: object) -> None:
        """Advance the per-arm engage state and grip tracking for one VR frame.

        Toggle scheme (default): from rest — and after any forced disengage
        (reset, stale stream, contact) — both grips together are required to
        engage, and both arms start tracking. Once engaged, a rising edge on
        a grip toggles *that* arm between tracking and frozen. A frozen arm
        holds its pose and gripper while the other keeps tracking; a click
        re-engages it.

        Dead-man scheme (``config.hold_to_engage``): the grips are
        independent per arm, including from rest. Each arm tracks exactly
        while its own grip is held — either grip alone engages its arm —
        and releasing a grip freezes that arm (pose and gripper) where it
        is. A grip still held when a forced disengage lands is inhibited
        until it is released once, so an arm never resumes on its own the
        moment the disengage lifts.

        In **box mode** (:attr:`box_mode`) the arms only ever move as a pair
        and a single grip drives them — see :meth:`_update_engage_box`.

        On the first engage out of rest, the velocity cap starts at
        ``engage_max_vel`` and smoothsteps up to ``teleop_max_vel`` across
        ``engage_duration`` (advanced in :meth:`compute_output`).

        While :meth:`block_engage` is in effect the grips are ignored (and a
        still-engaged session is disengaged); afterwards a fully released
        frame must arrive before the both-grips engage is accepted again.
        """
        if self._parking:
            # The shutdown park owns the arms: no live changes, no engage.
            if self.teleop_enabled:
                self._disengage_all("Teleop disabled (parking)")
            return
        self._apply_live_requests()
        l_lock = bool(frame.l_lock)
        r_lock = bool(frame.r_lock)
        both = l_lock and r_lock
        if self._engage_blocked or self._engage_release_required:
            if self.teleop_enabled:
                self._disengage_all("Teleop disabled (engage blocked)")
            # No mode-switch engage either; a deferred box exit completes
            # now that the pair is let go.
            self._auto_engage_until = None
            self._finish_box_exit()
            self._auto_engage_until = None
            self._reject_engage_request(frame)
            if not self._engage_blocked and not l_lock and not r_lock:
                self._engage_release_required = False
            # Track the raw edges so the toggle scheme sees no rising edge
            # from a grip that was already held when the block lifted.
            self._prev_both = both
            self._prev_l_lock = l_lock
            self._prev_r_lock = r_lock
            self._ack_lock_release(frame, l_lock, r_lock)
            return
        self._last_engage_rejection_t = None

        self._maybe_auto_engage(frame)
        if self.box_mode:
            if self._arm_stowing:
                self._cancel_arm_stow("Arm stow: cancelled (box mode on)")
            self._update_engage_box(frame)
            self._update_stow(frame)
            # A grip that just froze the pair ends a deferred exit now.
            self._finish_box_exit()
            return
        if self._update_arm_stow(frame):
            return

        was_left = self.left_enabled
        was_right = self.right_enabled
        was_enabled = was_left or was_right

        if self.config.hold_to_engage:
            # Dead-man, per arm: each arm tracks exactly while its own grip
            # is held, and either grip alone engages its arm (from rest
            # too). A grip held through a forced disengage stays inhibited
            # until it is released once (see _disengage_all).
            if not l_lock:
                self._l_inhibit = False
            if not r_lock:
                self._r_inhibit = False
            self.left_enabled = l_lock and not self._l_inhibit
            self.right_enabled = r_lock and not self._r_inhibit
            if self.left_enabled or self.right_enabled:
                self._require_both_engage = False
        elif not was_enabled and self._require_both_engage:
            # Engage gate (toggle scheme): both grips together, rising-edge
            # so a held-over press can't re-engage.
            if both and not self._prev_both:
                self.left_enabled = True
                self.right_enabled = True
                self._require_both_engage = False
        else:
            # Toggle: a rising edge on a grip flips that arm. Also reached
            # fully-disengaged when the operator froze both arms themselves
            # (no forced disengage in between): a single click resumes.
            if l_lock and not self._prev_l_lock:
                self.left_enabled = not self.left_enabled
            if r_lock and not self._prev_r_lock:
                self.right_enabled = not self.right_enabled

        now_enabled = self.left_enabled or self.right_enabled
        if (was_left and was_right) and not (self.left_enabled and self.right_enabled):
            self._invalidate_raw_tcp()
        if now_enabled and not was_enabled:
            self._logger.info("Teleop enabled")
            self._broadcast(True)
            self._start_engage_ramp()
        elif was_enabled and not now_enabled:
            self._logger.info("Teleop disabled")
            self._broadcast(False)
        elif was_enabled:
            if self.left_enabled != was_left:
                self._logger.info(
                    "Left arm %s", "engaged" if self.left_enabled else "frozen"
                )
            if self.right_enabled != was_right:
                self._logger.info(
                    "Right arm %s", "engaged" if self.right_enabled else "frozen"
                )

        self._prev_both = both
        self._prev_l_lock = l_lock
        self._prev_r_lock = r_lock
        self._ack_lock_release(frame, l_lock, r_lock)

        # Only track a gripper while its arm is engaged, so a frozen arm's
        # grasp (and a disengaged session) can't be actuated by the trigger.
        self._follow_trigger("left", self.left_enabled, was_left, frame.l_grip)
        self._follow_trigger("right", self.right_enabled, was_right, frame.r_grip)

    def _follow_trigger(
        self, side: str, engaged: bool, was_engaged: bool, value: float
    ) -> None:
        """Set ``side``'s gripper from its trigger while its arm is engaged.

        An arm engaging with its trigger more open than its gripper's grasp
        (the grip button clicked to re-engage a frozen arm holding something,
        the trigger let go) would open the gripper at once and drop what it
        holds. Instead the gripper keeps its grasp until the trigger is
        squeezed back to it (within ``_GRIP_CATCH_TOL``) and follows it from
        there: letting the trigger out then opens it. A trigger already at
        or past the grasp takes over at once, as does the first engage of
        the session (the grasp is only a seed until a trigger has set it).
        """
        value = float(value)
        held = self.l_grip if side == "left" else self.r_grip
        if engaged and not was_engaged:
            self._grip_catch[side] = (
                self._grip_driven[side] and value > held + _GRIP_CATCH_TOL
            )
        if not engaged:
            return
        if self._grip_catch[side]:
            if value > held + _GRIP_CATCH_TOL:
                return
            self._grip_catch[side] = False
        self._grip_driven[side] = True
        if side == "left":
            self.l_grip = value
        else:
            self.r_grip = value

    def _ack_lock_release(self, frame: object, l_lock: bool, r_lock: bool) -> None:
        """Acknowledge a managed tracker bridge's lock-release request.

        Managed tracker bridges hold both lock bits low until this explicit
        acknowledgement comes back. Unlike a fixed-duration release pulse,
        the handshake cannot be missed while this IK thread is blocked for
        several seconds waiting on a solve.
        """
        lock_release_id = getattr(frame, "lock_release_id", None)
        if (
            lock_release_id is not None
            and not l_lock
            and not r_lock
            and self._broadcast_json is not None
        ):
            self._broadcast_json(
                {"type": "lock_release", "value": int(lock_release_id)}
            )

    def _update_engage_box(self, frame: object) -> None:
        """Box-mode engage: one grip drives both arms as a level pair.

        Toggle scheme (default): a rising edge on *either* grip engages both
        arms with that hand as the leader; while engaged, a rising edge on
        the leader's grip disengages, and one on the other grip hands the
        lead over to that hand (the pair stays where it is). Dead-man scheme
        (``config.hold_to_engage``): the pair tracks while any grip is held,
        led by the held hand (a hand-over happens when the leader lets go
        while the other still holds). Each gripper follows its own
        controller's trigger while the pair is engaged, whichever hand leads.

        The right thumbstick's forward/back sets the grip width while
        someone leads; the rest of the sticks drive Jelly's wheels and lift
        throughout, led or not, with the ordinary mapping.
        """
        l_lock = bool(frame.l_lock)
        r_lock = bool(frame.r_lock)
        was_enabled = self.teleop_enabled
        leader = self._box_leader

        if self.config.hold_to_engage:
            if l_lock or r_lock:
                if leader == "left" and not l_lock:
                    leader = "right"
                elif leader == "right" and not r_lock:
                    leader = "left"
                elif leader is None:
                    leader = "right" if r_lock else "left"
            elif not self._stowing:
                leader = None
        else:
            l_edge = l_lock and not self._prev_l_lock
            r_edge = r_lock and not self._prev_r_lock
            if leader is None:
                if r_edge:
                    leader = "right"
                elif l_edge:
                    leader = "left"
            elif leader == "left":
                if l_edge:
                    leader = None
                elif r_edge:
                    leader = "right"
            else:
                if r_edge:
                    leader = None
                elif l_edge:
                    leader = "left"

        if leader != self._box_leader and leader is not None and self._box_leader:
            self._logger.info("Box lead handed to the %s hand", leader)
        self._box_leader = leader
        enabled = leader is not None
        self.left_enabled = enabled
        self.right_enabled = enabled
        self._require_both_engage = False

        if enabled and not was_enabled:
            self._logger.info("Teleop enabled (box mode, %s hand leads)", leader)
            self._broadcast(True)
            self._start_engage_ramp()
        elif was_enabled and not enabled:
            self._logger.info("Teleop disabled (box pair frozen)")
            self._broadcast(False)

        self._prev_both = l_lock and r_lock
        self._prev_l_lock = l_lock
        self._prev_r_lock = r_lock

        if not self._stowing:
            # (A stow holds the grasp it started with.) Engaging the pair
            # keeps each grasp until its trigger catches it.
            self._follow_trigger("left", enabled, was_enabled, frame.l_grip)
            self._follow_trigger("right", enabled, was_enabled, frame.r_grip)

    def _update_stow(self, frame: object) -> None:
        """Start the box-mode stow on an **A** press, led or frozen.

        The stow (``IKWorker._start_stow``) brings the box in to the chest,
        symmetric and level, ignoring the hands; once the worker reports it
        done (:meth:`_finish_stow`) the pair freezes, as a click of the
        leading grip would, so the grippers stay closed while Jelly drives.
        Pressed with the pair frozen, it leads the pair again (with the hand
        that led last) for the stow. The grippers hold the grasp they had at
        the press throughout, whatever the triggers do. A grip press during
        the stow (a freeze or a handover) cancels it.
        """
        pressed = bool(getattr(frame, "stow", False))
        edge = pressed and not self._prev_stow
        self._prev_stow = pressed
        if self._box_leader is not None:
            self._last_box_leader = self._box_leader
        if edge and not self._stowing and self.box_mode:
            if not self.teleop_enabled:
                leader = self._last_box_leader or self.config.box_lead_hand
                self._box_leader = leader
                self.left_enabled = True
                self.right_enabled = True
                self._require_both_engage = False
                self._logger.info("Teleop enabled (box stow, %s hand leads)", leader)
                self._broadcast(True)
            self._logger.info("Box stow: bringing the box in to the chest")
            self._stowing = True
            self._stow_pulse = True
            self._stow_leader = self._box_leader
            return
        if not self._stowing:
            return
        if not (self.teleop_enabled and self._box_leader == self._stow_leader):
            # A grip froze the pair or handed the lead over: the stow is off.
            self._logger.info("Box stow: cancelled")
            self._stowing = False
            self._stow_pulse = False

    def _update_arm_stow(self, frame: object) -> bool:
        """Plain teleop's stow: **A** with the parcel gripper, outside box mode.

        A press tucks both arms in as a pair, whatever each was doing
        (tracking, frozen, at rest): the worker carries the two grippers in
        together, each keeping its pose relative to the other, so a box
        squeezed between them stays squeezed with the same force
        (``IKWorker._step_arm_stow``). Both grippers keep their opening and
        the hands are ignored until the worker reports it done
        (:meth:`_finish_stow`), when both arms freeze. A grip press during it
        cancels it, and both arms hold where they are. Returns whether the
        stow took this frame (the caller then skips the per-arm engage
        update).
        """
        pressed = bool(getattr(frame, "stow", False))
        edge = pressed and not self._prev_stow
        self._prev_stow = pressed
        l_lock = bool(frame.l_lock)
        r_lock = bool(frame.r_lock)
        if self._arm_stowing:
            if self.config.hold_to_engage:
                grip = l_lock or r_lock
            else:
                grip = (l_lock and not self._prev_l_lock) or (
                    r_lock and not self._prev_r_lock
                )
            self._prev_both = l_lock and r_lock
            self._prev_l_lock = l_lock
            self._prev_r_lock = r_lock
            if grip:
                self._cancel_arm_stow("Arm stow: cancelled; both arms frozen")
                if self.config.hold_to_engage:
                    # The grip that cancelled must be let go before it
                    # engages its arm.
                    self._l_inhibit = l_lock
                    self._r_inhibit = r_lock
            return True
        if not (
            edge
            and is_parcel_gripper(getattr(self.config, "gripper", None))
            and self.q is not None
        ):
            return False
        self._logger.info("Arm stow: tucking both arms in")
        self._arm_stowing = True
        self._stowing = True
        self._stow_pulse = True
        self._prev_both = l_lock and r_lock
        self._prev_l_lock = l_lock
        self._prev_r_lock = r_lock
        return True

    def _cancel_arm_stow(self, message: str) -> None:
        """Stop plain teleop's stow; both arms freeze where they are."""
        self._logger.info(message)
        self._arm_stowing = False
        self._stowing = False
        self._stow_pulse = False
        self._freeze_both_arms()

    def _freeze_both_arms(self) -> None:
        """Freeze both arms (a single grip click resumes that arm)."""
        was_enabled = self.teleop_enabled
        self.left_enabled = False
        self.right_enabled = False
        self._require_both_engage = False
        if was_enabled:
            self._broadcast(False)

    def _finish_stow(self, status: dict) -> None:
        """Track the worker's stow: stop requesting it, freeze when done."""
        if not self._stowing:
            return
        phase = status.get("stow")
        if phase is not None:
            # The worker has it (the request repeats until it does: a frame
            # that re-snaps the pair can't start one).
            self._stow_pulse = False
        if phase == "done" and self._arm_stowing:
            self._arm_stowing = False
            self._stowing = False
            self._freeze_both_arms()
            self._logger.info(
                "Arm stow: done, both arms frozen. Press a grip to move that arm."
            )
        elif phase == "done":
            self._stowing = False
            self._box_leader = None
            self.left_enabled = False
            self.right_enabled = False
            self._require_both_engage = False
            self._logger.info("Box stowed: pair frozen. Press a grip to lead again.")
            self._broadcast(False)
        elif phase is None and not self._stow_pulse:
            self._logger.warning(
                "%s stow: the IK worker dropped the stow",
                "Arm" if self._arm_stowing else "Box",
            )
            self._stowing = False
            if self._arm_stowing:
                self._arm_stowing = False
                self._freeze_both_arms()

    def _unpack_solution(self, result: object) -> object:
        """Split a worker frame response into the joint vector and side data.

        The worker answers a frame with ``(q, status, near)`` where
        ``status`` is ``None`` or a small dict it refreshes a few times a
        second (see :meth:`IKWorker.pair_status`) and ``near`` the per-arm
        collision proximity, published on :attr:`collision_near` for the
        haptics (see :meth:`IKWorker.collision_proximity`); a bare array or
        a ``(q, status)`` pair is accepted too. The
        status is published on :attr:`pair_status` for the adapter's
        headset feedback (the "arms aligned" cue). The ``grasp`` and
        ``elbow`` it reports (the box-mode grasp and elbows-out angle in
        force) are mirrored into :attr:`config` (and announced as live
        setting changes) when they differ, so the settings panel shows
        what the arms are doing.
        """
        if isinstance(result, tuple):
            q, status = result[:2]
            near = result[2] if len(result) > 2 else None
            if near is not None:
                self.collision_near = near
            if status is not None:
                self.pair_status = status
                if isinstance(status, dict):
                    grasp = status.get("grasp")
                    if isinstance(grasp, str):
                        self._mirror_worker_field("box_grasp", grasp)
                    elbow = status.get("elbow")
                    if isinstance(elbow, (int, float)):
                        self._mirror_worker_field("box_elbow_out", float(elbow))
                    self._finish_stow(status)
            return q
        return result

    # Config fields the worker reports back through pair_status (see
    # _unpack_solution); a request sent to it is held until it lands.
    _WORKER_OWNED = frozenset({"box_grasp", "box_elbow_out"})

    def _mirror_worker_field(self, key: str, value: object) -> None:
        # A change sent *to* the worker is in flight until the worker
        # reports it back; statuses from before it landed still carry the old
        # value and must not undo the request.
        pending = self._worker_pending.get(key)
        if pending is not None:
            if value != pending:
                return
            del self._worker_pending[key]
        if value != getattr(self.config, key):
            setattr(self.config, key, value)
            if key == "box_grasp":
                self._logger.info("Box grasp: %s", value)
            self._notify_mode(key, value)

    def _accept_tracking_frame(self, frame: object) -> bool:
        """Gate absolute-mode frames across an optical tracking dropout.

        Returning ``False`` holds the last target and deliberately skips the
        engage update. Once both tracked flags recover, both lock inputs must
        be observed low before a later two-lock press can re-anchor absolute
        IK. The low frame is accepted so the managed bridge's lock-release
        acknowledgement still completes.
        """
        if not self.config.absolute_mode:
            return True

        tracking_ok = bool(frame.l_tracked) and bool(frame.r_tracked)
        if not tracking_ok:
            if not self._tracking_reengage_blocked:
                self._disengage_all("Teleop disabled (tracker visibility lost)")
            self._tracking_release_seen = False
            self._reject_engage_request(frame)
            return False

        if not self._tracking_reengage_blocked:
            return True

        l_lock = bool(frame.l_lock)
        r_lock = bool(frame.r_lock)
        if not self._tracking_release_seen:
            if l_lock or r_lock:
                self._reject_engage_request(frame)
                return False
            self._tracking_release_seen = True
            return True

        if l_lock and r_lock:
            self._tracking_reengage_blocked = False
            self._tracking_release_seen = False
        return True

    def _validated_tracking_flags(self, frame: object) -> dict[str, bool]:
        """Combine optical tracking with calibrated Quest datum identity.

        WebXR ``gripSpace`` and ``targetRaySpace`` have different origins, and
        Touch controller profiles can change the device-local grip frame. A
        transform calibrated for one pair must never be applied to another.
        Uncalibrated bring-up has no expected profile and retains the normal
        optical flags.
        """
        flags = {
            "left": bool(frame.l_tracked),
            "right": bool(frame.r_tracked),
        }
        expected_profile = self.config.quest_controller_profile
        if not self.config.absolute_mode or expected_profile is None:
            self._quest_datum_warning = None
            return flags

        expected_space = self.config.quest_pose_space or "grip"
        observed: list[object] = []
        for side in ("left", "right"):
            prefix = side[0]
            profile = getattr(frame, f"{prefix}_pose_profile", None)
            pose_space = getattr(frame, f"{prefix}_pose_space", None)
            observed.extend((side, profile, pose_space))
            if profile != expected_profile or pose_space != expected_space:
                flags[side] = False

        warning = (expected_profile, expected_space, *observed)
        if not all(flags.values()) and warning != self._quest_datum_warning:
            self._logger.error(
                "Quest controller datum mismatch: calibrated for profile %r "
                "using %s space, received left=(%r, %r), right=(%r, %r). "
                "Mantis tracking is held; use gripSpace controllers matching "
                "the saved calibration.",
                expected_profile,
                expected_space,
                getattr(frame, "l_pose_profile", None),
                getattr(frame, "l_pose_space", None),
                getattr(frame, "r_pose_profile", None),
                getattr(frame, "r_pose_space", None),
            )
        elif all(flags.values()) and self._quest_datum_warning is not None:
            self._logger.info("Quest controllers now match the calibrated datum")
        self._quest_datum_warning = None if all(flags.values()) else warning
        return flags

    def set_target(self, q_raw: object) -> None:
        """Publish a fresh raw IK solution (consumed by compute_output).

        Starts a playback segment from the currently rendered target to the
        new solution (see ``_segment`` in ``__init__``) so the control loop
        never sees a step. Late solutions (a dispatch stall) play back over a
        capped window instead of landing at once.
        """
        now = time.perf_counter()
        q_new = np.asarray(q_raw, dtype=np.float32)
        start = self._eval_target(now)
        if start is None:
            start = q_new
        gap = (
            now - self._seg_last_arrival
            if self._seg_last_arrival is not None
            else 1.0 / self.config.frequency
        )
        self._seg_last_arrival = now
        # Play over the observed solve gap (floor: a couple control ticks) so
        # normal cadence adds ~one solve interval of lag; cap the window so a
        # stalled solve's accumulated motion is spread, not slow-motion.
        dur = min(max(gap, 2.0 / self.config.frequency), 0.04)
        self.q = q_new
        self._segment = (start, q_new, now, dur)
        if (
            self._at_rest
            and self._rest_target is not None
            and q_new.shape == self._rest_target.shape
            and float(np.max(np.abs(q_new - self._rest_target))) > _AT_REST_TOL_RAD
        ):
            # Moved off the rest pose without engaging (Jelly's deck clearance
            # does this as the lift lowers): a stop must park again.
            self._at_rest = False

    def _eval_target(self, now: float) -> np.ndarray | None:
        """Render the interpolated raw target at time ``now`` (any thread)."""
        seg = self._segment
        if seg is None:
            return None
        start, end, t0, dur = seg
        u = (now - t0) / dur
        if u >= 1.0:
            return end
        if u <= 0.0:
            return start.copy()
        return (start + u * (end - start)).astype(np.float32)

    def _check_park_plan(
        self,
        q_plan: np.ndarray,
        q_goal: np.ndarray,
        q_default: object,
        trajectory: object,
    ) -> list[np.ndarray]:
        """Validate a zero-leg plan before it is played (IK thread).

        The zero pose is a torque-off pose, so a plan that does not honour
        it, or that does not start where the arms are and end at the goal,
        is refused (``ValueError``) rather than played — the owner's park
        then stops at rest and reports :attr:`reset_error`.
        """
        idx = list(self.left_indices) + list(self.right_indices)
        goal = np.asarray(q_default, dtype=np.float32)
        if goal.shape != q_goal.shape or not np.allclose(goal, q_goal, atol=1e-6):
            raise ValueError("park planner did not honour the zero goal")
        waypoints = [np.asarray(q, dtype=np.float32) for q in trajectory] or [goal]
        if any(q.shape != q_plan.shape or not np.isfinite(q).all() for q in waypoints):
            raise ValueError("park planner returned an invalid trajectory")
        start_gap = float(np.max(np.abs(waypoints[0][idx] - q_plan[idx])))
        end_gap = float(np.max(np.abs(waypoints[-1][idx] - goal[idx])))
        if max(start_gap, end_gap) > _PARK_PLAN_TOLERANCE_RAD:
            raise ValueError(
                "park plan is incomplete "
                f"(start gap {start_gap:.3f} rad, end gap {end_gap:.3f} rad)"
            )
        return waypoints

    def _hold_target(self, q: np.ndarray) -> None:
        """Adopt ``q`` as a stationary target (reset/startup adoption paths)."""
        self.q = np.asarray(q, dtype=np.float32)
        self._segment = None
        self._seg_last_arrival = None

    # ------------------------------------------------------------------
    # Smoothing (control-loop thread)
    # ------------------------------------------------------------------

    def compute_output(self) -> np.ndarray | None:
        """Return the smoothed 16-DOF command, or ``None`` if no target yet.

        Layout: ``[0:7]`` left arm, ``[7]`` left grip, ``[8:15]`` right arm,
        ``[15]`` right grip. Advances the EMA + trapezoidal filters (and any
        active reset/startup trajectory) by one step, so it must be called once
        per control step at the steady control rate — applied at the slower IK
        rate the setpoint stair-cases and the velocity feedforward turns each
        jump into a torque spike (jerk).
        """
        # Flight recorder covers engaged segments only: gate before any early
        # return so the disengage edge writes the _cmd file even while no
        # target exists yet or a reset trajectory is playing.
        if self._rec is not None:
            self._rec.set_engaged(self.teleop_enabled)

        # A takeover from another source (sync_to_measured) seeds the filters
        # here, on the thread that advances them.
        self._apply_pending_seed()

        # Post-engage velocity ramp: smoothstep the cap from engage_max_vel to
        # teleop_max_vel across engage_duration. The old behaviour held the
        # low cap for the whole window and then stepped to full speed — error
        # accumulated during the slow phase was released all at once, so
        # moving immediately after engage felt dead and then lurched.
        if self._engage_time is not None:
            u = (time.perf_counter() - self._engage_time) / max(
                self.config.engage_duration, 1e-6
            )
            if u >= 1.0:
                v = self.config.teleop_max_vel
                self._engage_time = None
            else:
                s = u * u * (3.0 - 2.0 * u)
                v = self.config.engage_max_vel + s * (
                    self.config.teleop_max_vel - self.config.engage_max_vel
                )
            self.smooth_left.max_vel = v
            self.smooth_right.max_vel = v

        # Track the interpolated target segment (see set_target), not the
        # latest-wins staircase; fall back to the raw solution before the
        # first segment exists.
        q = self._eval_target(time.perf_counter())
        if q is None:
            q = self.q
        if q is None:
            return None

        if self.reset_interp.is_active():
            new_q, l_grip, r_grip, done = self.reset_interp.step()
            if new_q is None:
                return None
            q = np.asarray(new_q, dtype=np.float32)
            if done:
                self._hold_target(q.copy())
                self.l_grip = l_grip
                self.r_grip = r_grip
                self._at_rest = True
                self._rest_target = q.copy()
                seed_l = np.append(q[self.left_indices], l_grip)
                seed_r = np.append(q[self.right_indices], r_grip)
                self.ema_left.reset(seed=seed_l)
                self.ema_right.reset(seed=seed_r)
                self.smooth_left.reset(seed=q[self.left_indices])
                self.smooth_right.reset(seed=q[self.right_indices])
                self.notch_left.reset(q[self.left_indices])
                self.notch_right.reset(q[self.right_indices])
            out = np.empty(16, dtype=np.float32)
            out[:7] = q[self.left_indices]
            out[7] = l_grip
            out[8:15] = q[self.right_indices]
            out[15] = r_grip
            return self._guard_output(out)

        l_grip = self.l_grip
        r_grip = self.r_grip
        ema_l = self.ema_left.update(np.append(q[self.left_indices], l_grip))
        ema_r = self.ema_right.update(np.append(q[self.right_indices], r_grip))

        # Arm joints go through the trapezoidal filter; the gripper bypasses it
        # so it responds immediately (limited only by the EMA) rather than being
        # throttled by the rad/s velocity limit designed for arm joints.
        smoothed_l_arm = self.smooth_left.update(self.notch_left.update(ema_l[:7]))
        smoothed_r_arm = self.smooth_right.update(self.notch_right.update(ema_r[:7]))

        out = np.empty(16, dtype=np.float32)
        out[:7] = smoothed_l_arm
        out[7] = ema_l[7]
        out[8:15] = smoothed_r_arm
        out[15] = ema_r[7]
        out = self._guard_output(out)
        if self._rec is not None:
            self._rec.record(
                tgt=np.concatenate([q[self.left_indices], q[self.right_indices]]),
                ema=np.concatenate([ema_l[:7], ema_r[:7]]),
                out=np.concatenate([out[:7], out[8:15]]),
            )
        return out

    def _guard_output(self, out: np.ndarray) -> np.ndarray:
        """Enforce the per-tick command-step contract on the arm joints.

        Clamps each arm's step from the previous command to
        ``teleop_max_vel / frequency`` per joint (whole-vector scaling, so a
        clamped step keeps its direction and is simply spread over the next
        ticks). Grippers (normalized units, EMA-bounded) pass through. Warns
        (rate-limited) whenever it engages: the guard exists to make an
        upstream discontinuity harmless *and* loud, not to silently absorb it.
        """
        last = self._last_cmd
        if last is None:
            self._last_cmd = out
            return out
        bound = self.config.teleop_max_vel / self.config.frequency
        worst = 0.0
        for sl in (slice(0, 7), slice(8, 15)):
            delta = out[sl] - last[sl]
            m = float(np.max(np.abs(delta)))
            if m > bound:
                out[sl] = last[sl] + delta * (bound / m)
                worst = max(worst, m)
        self._last_cmd = out
        if worst > 0.0:
            now = time.perf_counter()
            if now - self._guard_warn_time >= 2.0:
                self._guard_warn_time = now
                self._logger.warning(
                    "Output guard clamped a %.1f mrad command step to the "
                    "%.1f mrad/tick contract — an upstream stage produced a "
                    "discontinuity (spread over the following ticks)",
                    1e3 * worst,
                    1e3 * bound,
                )
        return out

    # ------------------------------------------------------------------
    # Guarded return-to-rest (hardware flows)
    # ------------------------------------------------------------------

    async def guarded_return(
        self,
        *,
        send_step: Callable[[], Awaitable[object]],
        gravity_step: Callable[[], Awaitable[object]],
        torque_residuals: Callable[[], tuple[object, object]],
        reset_command_state: Callable[[], None],
        get_positions: Callable[[], tuple[np.ndarray, np.ndarray]],
        stopped: Callable[[], bool],
        announce: Callable[[str], None],
        on_contact: Callable[[], None] | None = None,
        hold_tick: Callable[[], None] | None = None,
        move_timeout_s: float = 30.0,
    ) -> None:
        """Play the pending return-to-rest guarded by the contact watchdog.

        The single engine behind every VR-flow rest move (native ``axol
        teleop`` and ``collect-data``), so the sequencing cannot drift
        between them. Await with a reset already pending or playing
        (``is_resetting``); returns once the arms are home or the flow
        stopped. The move plays at the normal session gains — accurate
        tracking of the collision-checked path — and a torque residual
        sustained above ``config.reset_torque_threshold`` (see
        :class:`~almond_axol.robot.control.ContactWatchdog`) cancels it
        where it is and drops the arms into a limp gravity-comp hold. The
        operator hand-guides them clear and presses reset, which replans
        from wherever they were left. The hold has no timeout: if the
        headset has left VR (or the link died) the arms simply stay limp
        until the operator is back in the headset and presses reset.

        Args:
            send_step: Advance the flow's control pipeline by one step —
                compute the smoothed output (which plays the trajectory) and
                command the robot. Must call :meth:`compute_output` exactly
                once.
            gravity_step: Apply one gravity-compensation cycle (the hold).
            torque_residuals: ``(left, right)`` per-joint measured-minus-
                gravity torques, ``None`` for an absent arm.
            reset_command_state: Clear the robot's command history after the
                arms moved out-of-band (max-step safety check).
            get_positions: Measured ``(left, right)`` arm positions used to
                re-sync the pipeline after hand-guiding.
            stopped: Flow shutdown flag; checked every cycle.
            announce: Operator-facing status line (e.g. ``logger.info``).
            on_contact: Extra flow hook run once per trip, before the hold
                (e.g. unblock the headset's reset button).
            hold_tick: Flow hook run every hold cycle (e.g. consume teleop
                events so a stray record press is answered).
            move_timeout_s: Cap on each individual play attempt.
        """
        interval = 1.0 / self.config.frequency

        async def _play() -> str:
            """One guarded play attempt: ``done`` | ``contact`` | ``stopped``."""
            watchdog = ContactWatchdog(self.config.reset_torque_threshold)
            cap = time.perf_counter() + move_timeout_s
            deadline = time.perf_counter()
            while self.is_resetting and time.perf_counter() < cap:
                if stopped():
                    return "stopped"
                deadline += interval
                await send_step()
                tripped = watchdog.update(torque_residuals())
                if tripped is not None:
                    joint, residual = tripped
                    self._logger.warning(
                        "return-to-rest contact: %s torque residual %.1f "
                        "exceeds %.1f — going limp",
                        joint,
                        residual,
                        self.config.reset_torque_threshold,
                    )
                    return "contact"
                await asyncio.sleep(max(0.0, deadline - time.perf_counter()))
            if self._reset_error is not None:
                announce(f"Reset path rejected: {self._reset_error}")
                # A shutdown park reads reset_error itself and stops; it
                # must not wait in a hold for a reset press nobody will make.
                return "done" if self._parking else "blocked"
            return "stopped" if stopped() else "done"

        while not stopped():
            outcome = await _play()
            if outcome not in ("contact", "blocked"):
                return
            # A refused plan goes limp like a contact so the operator can
            # hand-guide the arms somewhere the planner accepts, then retry.
            hold = await self._contact_hold_until_reset(
                gravity_step=gravity_step,
                reset_command_state=reset_command_state,
                get_positions=get_positions,
                stopped=stopped,
                announce=announce,
                on_contact=on_contact,
                hold_tick=hold_tick,
                reason=outcome,
            )
            if hold != "reset":
                return
            announce("Returning to rest pose.")

    async def contact_hold(
        self,
        *,
        gravity_step: Callable[[], Awaitable[object]],
        reset_command_state: Callable[[], None],
        get_positions: Callable[[], tuple[np.ndarray, np.ndarray]],
        stopped: Callable[[], bool],
        announce: Callable[[str], None],
        on_contact: Callable[[], None] | None = None,
        hold_tick: Callable[[], None] | None = None,
        reason: str = "contact",
    ) -> None:
        """Limp gravity-comp hold after a *tracking-time* contact trip or fault.

        The tracking-phase counterpart of :meth:`guarded_return`'s contact
        fallback: the flow's control loop tripped its
        ``config.teleop_torque_threshold`` watchdog while the operator was
        driving the arms (``reason="contact"``), or a fault ended a recorded
        take under the operator, such as a camera that stopped delivering
        frames (``reason="fault"``). A fault never sends the arms home on its
        own: the operator may be mid-task with an object in the gripper.
        Disengages tracking (re-engaging afterwards needs a
        deliberate both-grips engage), drops the arms into the limp hold, and
        waits for a reset press. On reset, the pipeline is re-synced to the
        hand-guided positions and the latched reset is left pending, so the
        caller's normal reset path plans the return-to-rest from wherever the
        arms were left. Other arguments as in :meth:`guarded_return`.
        """
        self.pause_ik()
        self.cancel_reset()
        self._disengage_all(f"Teleop disabled ({reason})")
        hold = await self._contact_hold_until_reset(
            gravity_step=gravity_step,
            reset_command_state=reset_command_state,
            get_positions=get_positions,
            stopped=stopped,
            announce=announce,
            on_contact=on_contact,
            hold_tick=hold_tick,
            reason=reason,
        )
        if hold == "reset":
            # The reset press that ended the hold is still latched
            # (dispatch was paused): the caller's reset path picks it up.
            announce("Returning to rest pose.")

    async def _contact_hold_until_reset(
        self,
        *,
        gravity_step: Callable[[], Awaitable[object]],
        reset_command_state: Callable[[], None],
        get_positions: Callable[[], tuple[np.ndarray, np.ndarray]],
        stopped: Callable[[], bool],
        announce: Callable[[str], None],
        on_contact: Callable[[], None] | None,
        hold_tick: Callable[[], None] | None,
        reason: str = "contact",
    ) -> str:
        """Shared limp-hold engine: ``reset`` | ``released`` | ``stopped``.

        ``reason`` is ``"contact"``, ``"blocked"`` (the planner refused the
        return path) or ``"fault"`` (a fault ended a recorded take); it only
        changes the operator prompt. ``on_contact``
        runs either way: it is the flows' "arms went limp" hook.

        Freezes the IK pipeline, holds the arms limp until a reset press
        (or the flow stops), then hands position control back re-synced to
        wherever the operator left the arms. There is deliberately no
        timeout: a headset that has left VR (or a dead link) leaves the arms
        in gravity comp — free to hand-guide, never stiffening on their own
        — until the operator is back in the headset and presses reset.
        """
        interval = 1.0 / self.config.frequency
        # Freeze the IK pipeline before the arms go limp — a reset
        # latched during the hold must not dispatch from a solution
        # the hand-guided arms no longer match — then drop the
        # interrupted plan.
        self.pause_ik()
        self.cancel_reset()
        if on_contact is not None:
            on_contact()
        announce(_HOLD_PROMPTS.get(reason, _HOLD_PROMPTS["contact"]))
        alert_kind = reason if reason in _HOLD_ALERTS else "contact"
        self.raise_alert(alert_kind, *_HOLD_ALERTS[alert_kind])
        deadline = time.perf_counter()
        self._hold_release = False
        while not stopped() and not self.reset_pending and not self._hold_release:
            deadline += interval
            await gravity_step()
            if hold_tick is not None:
                hold_tick()
            await asyncio.sleep(max(0.0, deadline - time.perf_counter()))
        if stopped():
            # The session is ending with the arms limp: leave the alert up
            # for the teardown to replace.
            return "stopped"
        released = self._hold_release and not self.reset_pending
        self._hold_release = False
        self.clear_alert(alert_kind)
        # Hand position control back from wherever the operator left
        # the arms: clear the stale command history (max-step safety
        # check) and re-seed the pipeline from the measured
        # positions, so the first commands hold the true pose with
        # no transient and the replan starts from it.
        reset_command_state()
        pos_l, pos_r = get_positions()
        self.resync_to_positions(pos_l, pos_r)
        self.resume_ik()
        return "released" if released else "reset"

    # ------------------------------------------------------------------
    # IK dispatch loop (IK thread)
    # ------------------------------------------------------------------

    def run_ik_loop(
        self,
        conn: multiprocessing.connection.Connection,
        get_frame: Callable[[], object],
        stop_event: threading.Event,
        process_alive: Callable[[], bool],
        on_ik_sample: Callable[[float], None],
        get_measured: Callable[[], MeasuredArms | None] | None = None,
        get_lift: Callable[[], float | None] | None = None,
    ) -> None:
        """Dispatch VR frames to the IK subprocess and publish raw targets.

        Runs in a dedicated daemon thread owned by the adapter: its blocking
        pipe reads release the GIL while the solver works, so the caller's CAN
        control loop isn't starved by cross-thread GIL contention. Only updates
        the raw target / engage / reset state — the smoothing runs in
        :meth:`compute_output` on the control loop.

        Args:
            conn: Pipe to the IK worker subprocess.
            get_frame: Returns the latest VR frame (or ``None``).
            stop_event: Set to stop the loop.
            process_alive: Returns ``False`` if the IK subprocess has died.
            on_ik_sample: Called with ``time.perf_counter()`` after each solve,
                for the adapter's IK-rate readout.
            get_measured: Optional; returns the arms' measured joint
                positions and joint stiffness (see :func:`measured_arms`),
                or ``None``. Read before every frame while box mode is
                engaged and forwarded to the worker as ``("meas", left,
                right, kp_left, kp_right)`` for the squeeze lean
                (``IKWorker.note_measured``). Hardware flows only.
            get_lift: Optional; returns the lift's height as a fraction of
                its travel (``Jelly.lift_raised``), or ``None`` while it is
                unknown. Forwarded as ``("lift", raised)`` whenever it moves,
                so the solver's collision checks follow the deck up as the
                lift lowers (``KinematicsSolver.set_lift``); until the first
                reading the solver takes the lift as fully raised, and an
                unknown height keeps the last one sent.

        The commanded gripper openings (``l_grip`` / ``r_grip``) go to the
        worker as ``("grip", left, right)`` whenever they move, so the
        collision checks place the fingers where the gripper puts them
        (``KinematicsSolver.set_gripper``).
        """
        ik_interval = 1.0 / self.config.ik_frequency
        self._ik_conn = conn
        last_frame = None
        recv_timeout_count = 0
        last_dead_warn = 0.0
        sent_lift: float | None = None
        sent_grip: tuple[float, float] | None = None
        # Set when the lift moves; cleared once an idle "clear" step (see
        # _clear_lift_idle) leaves the arms where they are.
        lift_clear_pending = False

        while not stop_event.is_set():
            # Paused (arms moved out-of-band, e.g. gravity comp): idle without
            # dispatching frames or a latched reset — see :meth:`pause_ik`.
            if self._ik_paused:
                time.sleep(0.02)
                continue

            t0 = time.perf_counter()

            if get_lift is not None:
                try:
                    raised = get_lift()
                except Exception:  # noqa: BLE001 - never stall the solve
                    self._logger.exception("lift height readout failed")
                    raised = None
                # 1 permille steps: the lift reports permille of its travel.
                if raised is not None and (
                    sent_lift is None or abs(raised - sent_lift) >= 1e-3
                ):
                    try:
                        conn.send(("lift", float(raised)))
                        sent_lift = raised
                        lift_clear_pending = True
                    except OSError:
                        pass  # the dead-process path below reports it

            grip = (float(self.l_grip), float(self.r_grip))
            if (
                sent_grip is None
                or max(abs(a - b) for a, b in zip(grip, sent_grip)) >= _GRIP_SEND_STEP
            ):
                try:
                    conn.send(("grip", *grip))
                    sent_grip = grip
                except OSError:
                    pass  # the dead-process path below reports it

            if self._record_raw_tcp:
                with self._raw_tcp_lock:
                    tracking_lost = self._raw_tcp_tracking_lost
                    self._raw_tcp_tracking_lost = False
                if tracking_lost:
                    self._disengage_all("Teleop disabled (tracker sample invalid)")
                    # Even an identical recovered pose must reach the worker
                    # with locks low before a fresh engage can re-anchor it.
                    last_frame = None

            # Nothing below may wait for an answer while the worker still owes
            # one: a latched reset stays latched until the pipe is in step.
            if self._ik_owed and not self._settle_ik_replies(
                conn, stop_event, process_alive
            ):
                continue

            # Reset (return-to-rest) takes priority over normal tracking. Leave
            # the latch set if we can't dispatch yet (no solution, or a
            # trajectory already playing) so a press is never dropped.
            if (
                self._reset_latched
                and self.q is not None
                and not self.reset_interp.is_active()
            ):
                # The page may have moved the arms: plan from where it holds
                # them, never from this core's stale target.
                synced_before = self._sync_seq
                if not self._handover_sync(conn):
                    self._reset_latched = False
                    self._reset_error = "could not take the arms over from the page"
                    self.reset_error = self._reset_error
                    self._pace(t0, ik_interval)
                    continue
                handed_over = self._sync_seq != synced_before
                # Clear a refused plan's reason before the latch drops, so a
                # guarded_return polling is_resetting never pairs this new
                # dispatch with the previous rejection.
                self._reset_error = None
                self._reset_latched = False
                self._reset_cancel = False
                goal = self._reset_goal
                self._reset_goal = "rest"
                self.reset_error = None
                if self.box_mode:
                    # Going home leaves box mode: the arms come back as two
                    # arms, and the next engage is a deliberate one.
                    self._set_box_mode(False, engage=False)
                    self._notify_mode("box_mode", False)
                # Keep is_resetting true across the (possibly seconds-long)
                # planning round trip so callers waiting on it don't observe a
                # false gap between the latch and the trajectory playback.
                self._reset_dispatching = True
                try:
                    # Plan from the last *commanded* joints, not the raw IK
                    # solution: the smoothed command lags raw q by the EMA +
                    # trapezoid lag (tens of mrad mid-motion), and a trajectory
                    # planned from raw q would join the command stream with a
                    # step the playback path never filters. Holding the target
                    # there also freezes the output for the (possibly
                    # seconds-long) planning window, so playback starts exactly
                    # where the arm stopped.
                    # After a handover the synced target is the command (the
                    # filters are seeded there on the next control tick).
                    q_plan = self.q.copy()
                    pos_l = None if handed_over else self.smooth_left.position
                    pos_r = None if handed_over else self.smooth_right.position
                    if pos_l is not None and self.left_indices:
                        q_plan[self.left_indices] = pos_l
                    if pos_r is not None and self.right_indices:
                        q_plan[self.right_indices] = pos_r
                    self._hold_target(q_plan)
                    q_goal: np.ndarray | None = None
                    if goal == "zero":
                        # Shutdown park's second leg: an explicit all-zero
                        # goal for the same collision-aware planner.
                        q_goal = q_plan.copy()
                        q_goal[self.left_indices] = 0.0
                        q_goal[self.right_indices] = 0.0
                        conn.send(("reset", q_plan.copy(), q_goal.copy()))
                    else:
                        conn.send(("reset", q_plan.copy()))
                    result = conn.recv()
                    if self._reset_cancel:
                        # cancel_reset() fired mid-planning: drop the plan —
                        # the owner took the arms out-of-band and re-syncs q
                        # before any next dispatch.
                        pass
                    elif _reply_tag(result) == "reset_error":
                        self._reset_error = str(result[1])
                        # A park reads the public field after each leg.
                        self.reset_error = self._reset_error
                        self._disengage_all("Teleop disabled (reset path rejected)")
                        self._at_rest = False
                        self._logger.error("Reset path rejected: %s", self._reset_error)
                    elif _reply_tag(result) == "reset_traj":
                        _, q_default, trajectory = result
                        if q_goal is not None:
                            trajectory = self._check_park_plan(
                                q_plan, q_goal, q_default, trajectory
                            )
                        # Read at adoption, not dispatch: a park that began
                        # during the (possibly seconds-long) planning round
                        # trip must still hold its grasp through this move.
                        hold = self._park_grippers if self._parking else None
                        if hold is not None:
                            # Shutdown park: the grippers stay at the grasp
                            # that was commanded when the park began.
                            self.l_grip, self.r_grip = hold
                        if trajectory:
                            self.reset_interp.set_trajectory(
                                trajectory,
                                self.l_grip,
                                self.r_grip,
                                hold_grippers=hold is not None,
                            )
                            if hold is None and self._parking:
                                # begin_park() landed between the read above
                                # and this adoption; it found nothing playing.
                                self.reset_interp.freeze_grippers(*self._park_grippers)
                            self._disengage_all()
                            self._at_rest = True
                            self._rest_target = np.asarray(
                                trajectory[-1], dtype=np.float32
                            ).copy()
                        self._hold_target(np.asarray(q_default, dtype=np.float32))
                    elif q_goal is not None:
                        raise ValueError(f"unexpected park planner reply: {result!r}")
                except Exception as e:  # noqa: BLE001 - keep the loop alive
                    self.reset_error = str(e)
                    self._logger.error("Reset error: %s", e)
                finally:
                    self._reset_dispatching = False
                    self._reset_cancel = False
                self._pace(t0, ik_interval)
                continue

            # A reset/startup trajectory is playing back; compute_output advances
            # it at the control rate, so just don't dispatch new IK meanwhile.
            if self.reset_interp.is_active():
                time.sleep(0.001)
                continue

            # Guard the sampling + engage steps: an exception here previously
            # killed this thread silently, freezing teleop at the last target
            # with nothing in the logs.
            try:
                frame = get_frame()
            except Exception:
                self._logger.exception("VR frame sampling failed; keeping last target")
                self._pace(t0, ik_interval)
                continue
            if frame is None or (frame is last_frame and not self._stowing):
                # (While a stow runs the last frame is sent again: the worker
                # moves the pair on every solve, even with the hand still.)
                # No new frame (idle headset, or none connected): live
                # settings still apply — the panel may be changing them.
                self._apply_live_requests()
                if (
                    lift_clear_pending
                    and not self.teleop_enabled
                    and not self.config.absolute_mode
                    and process_alive()
                ):
                    lift_clear_pending = self._clear_lift_idle(conn, stop_event)
                if frame is not None:
                    # PoseInterpolator deliberately preserves object identity
                    # when the rendered pose is numerically unchanged, but
                    # advances t_host as equal-valued raw samples arrive. The
                    # action is still current without another IK solve, so
                    # carry that live capture heartbeat into Mantis dataset
                    # timestamps/QA.
                    pose_ts = getattr(frame, "t_host", None)
                    if pose_ts is not None and not self._record_raw_tcp:
                        self.last_pose_host_ts = pose_ts
                        snapshot = self.last_tcp_snapshot
                        if snapshot is not None:
                            self.last_tcp_snapshot = replace(
                                snapshot, pose_host_ts=pose_ts
                            )
                self._maybe_disengage_stale(conn, last_frame, process_alive)
                time.sleep(0.001)
                continue
            last_frame = frame
            self.last_tracking = self._validated_tracking_flags(frame)
            if self.last_tracking != {
                "left": bool(frame.l_tracked),
                "right": bool(frame.r_tracked),
            }:
                # Feed the combined optical+datum validity through the same
                # forced-disengage/release→squeeze gate as a camera occlusion.
                frame = frame.model_copy(
                    update={
                        "l_tracked": self.last_tracking["left"],
                        "r_tracked": self.last_tracking["right"],
                    }
                )
            self.last_trigger_live = {
                "left": bool(getattr(frame, "l_trigger_live", True)),
                "right": bool(getattr(frame, "r_trigger_live", True)),
            }

            if not self._accept_tracking_frame(frame):
                self._pace(t0, ik_interval)
                continue

            try:
                self.update_engage(frame)
            except Exception:
                self._logger.exception("Engage update failed; keeping last target")
                self._pace(t0, ik_interval)
                continue

            # The headset wants the arms while the page still holds them:
            # take over from the page's pose before this frame engages the
            # worker (its engage snapshot is then where the arms are).
            if self.teleop_enabled and not self._handover_sync(conn):
                self._disengage_all("Teleop disabled (the page kept the arms)")
                self._pace(t0, ik_interval)
                continue

            if self._ik_owed:
                # The engage step asked the worker something and gave up
                # waiting (the DAgger sync): this frame waits for that reply.
                self._pace(t0, ik_interval)
                continue

            if not process_alive():
                self.stop_tracking_for_good(
                    "ik",
                    "Tracking stopped: IK failed",
                    "The arms are holding where they are and won't follow "
                    "the controllers. Stop the session from the control "
                    "panel and start it again.",
                )
                # Rate-limited: this used to log per iteration (~120 Hz).
                if t0 - last_dead_warn >= 5.0:
                    last_dead_warn = t0
                    self._logger.error(
                        "IK process is not alive — teleop is holding its last "
                        "target; restart teleop to recover"
                    )
                self._pace(t0, ik_interval)
                continue

            try:
                # Synthesize lock state so the IK worker tracks our per-arm
                # engage state rather than the raw button state; in box mode
                # also tell it which hand leads the pair.
                frame_to_send = frame.model_copy(
                    update={
                        "l_lock": self.left_enabled,
                        "r_lock": self.right_enabled,
                        "box_leader": (
                            self._box_leader
                            if self.box_mode and self.teleop_enabled
                            else None
                        ),
                        # The worker only ever sees the *effective* mode.
                        "reengage": self.reengage,
                        "box_stow": self._stow_pulse and self.box_mode,
                        "arm_stow": self._arm_stowing,
                    }
                )
                # Live config changes the worker's pickled config must
                # mirror (fire-and-forget; see run_ik_worker).
                if self._worker_updates:
                    for key, value in self._worker_updates:
                        conn.send(("set", key, value))
                    self._worker_updates = []
                if get_measured is not None and self.box_mode and self.teleop_enabled:
                    try:
                        measured = get_measured()
                    except Exception:  # noqa: BLE001 - never stall the solve
                        self._logger.exception("measured-arm readout failed")
                        measured = None
                    if measured is not None:
                        conn.send(("meas", *measured))
                with self._raw_tcp_lock:
                    tcp_epoch = self._raw_tcp_epoch
                conn.send(frame_to_send)
                result = recv_with_timeout(conn, _IK_RECV_TIMEOUT, stop_event)
                if result is not None:
                    # Absolute (Mantis) mode replies are ("q", q, base_msg,
                    # tcp_msg); relative mode replies are (q, status) — see
                    # _unpack_solution.
                    if _is_absolute_reply(result):
                        _, q_arr, base_msg, tcp_msg = result[:4]
                        self.set_target(q_arr)
                        base_msg, calibration = _split_calibration(base_msg)
                        if self._handle_engage_rejection(base_msg):
                            # The worker refused the base fit; no anchor exists,
                            # so the arms hold and the operator must re-engage.
                            base_msg = None
                            calibration = None
                        self.abs_base = base_msg
                        self.abs_calibration = calibration
                        pose_host_ts = getattr(frame, "t_host", None)
                        if self._record_raw_tcp:
                            self._adopt_raw_tcp_mapping(
                                result[4] if len(result) > 4 else None,
                                tcp_epoch,
                                frame,
                            )
                        else:
                            self._publish_tcp_pose(tcp_msg, pose_host_ts)
                        self._maybe_broadcast_urdf_state()
                    elif _reply_tag(result) is not None:
                        raise ValueError(
                            f"expected a frame solution, got {_reply_tag(result)!r}"
                        )
                    else:
                        self.set_target(self._unpack_solution(result))
                    if not self._record_raw_tcp:
                        self.last_pose_host_ts = getattr(frame, "t_host", None)
                    recv_timeout_count = 0
                    on_ik_sample(time.perf_counter())
                else:
                    if not stop_event.is_set():
                        self._note_ik_timeout(_IK_RECV_TIMEOUT)
                    recv_timeout_count += 1
                    if recv_timeout_count <= 3 or recv_timeout_count % 100 == 0:
                        self._logger.warning(
                            "IK recv timeout (no response in %.1fs)", _IK_RECV_TIMEOUT
                        )
            except Exception as e:  # noqa: BLE001 - keep the loop alive
                self._logger.error("IK dispatch error: %s", e)

            self._pace(t0, ik_interval)

    def _note_ik_timeout(self, waited: float) -> None:
        """Record that the worker still owes the reply to a request.

        Call when a wait for a reply gave up after ``waited`` seconds. The
        worker answers every request in order, so that reply still arrives.
        """
        now = time.perf_counter()
        if self._ik_owed == 0:
            self._ik_owed_since = now - waited
            self._ik_owed_warned = now
        self._ik_owed += 1

    def _settle_ik_replies(
        self,
        conn: multiprocessing.connection.Connection,
        stop_event: threading.Event,
        process_alive: Callable[[], bool],
    ) -> bool:
        """Discard the replies the worker still owes; whether none are left.

        A plan can outlast ``_IK_RECV_TIMEOUT`` (an arm stow takes the worker
        several seconds), and its reply arrives after the wait gave up. Read
        as the answer to the next request it would pair every later reply
        with the wrong request: a reset would adopt a frame solution and a
        frame a reset trajectory planned from an old pose. So the loop sends
        nothing that needs an answer until each late reply has arrived, and
        drops it: it answers a frame the operator has long moved on from.

        Waits at most ``_IK_SETTLE_POLL`` per call so a pause or a stop is
        still noticed. A dead worker owes nothing; the dead-process path
        reports it.
        """
        while self._ik_owed:
            if not process_alive():
                self._ik_owed = 0
                break
            try:
                late = recv_with_timeout(conn, _IK_SETTLE_POLL, stop_event)
            except (EOFError, OSError):
                self._ik_owed = 0
                break
            now = time.perf_counter()
            if late is None:
                if now - self._ik_owed_warned >= _IK_SETTLE_WARN_S:
                    self._ik_owed_warned = now
                    self._logger.warning(
                        "Still waiting for the IK worker (%.0f s). The arms "
                        "hold their position until it answers.",
                        now - self._ik_owed_since,
                    )
                return False
            self._ik_owed -= 1
            if self._ik_owed == 0:
                self._logger.info(
                    "IK worker answered after %.1f s", now - self._ik_owed_since
                )
        return True

    def _clear_lift_idle(
        self, conn: multiprocessing.connection.Connection, stop_event: threading.Event
    ) -> bool:
        """Move the arms out of the way of Jelly's deck with no frames arriving.

        On the mobile Axol the deck rises toward the arms as the lift lowers.
        While frames arrive, the IK worker moves arms that aren't tracking
        out of its way on every solve. This covers the lift lowered from the
        control panel with no headset streaming: one ``("clear",)`` step
        (``IKWorker.clear_lift``). Returns whether the arms moved, so the
        caller keeps stepping until they are clear.
        """
        try:
            conn.send(("clear",))
            reply = recv_with_timeout(conn, _IK_RECV_TIMEOUT, stop_event)
        except Exception as e:  # noqa: BLE001 - keep the loop alive
            self._logger.error("IK lift clearance dispatch error: %s", e)
            return False
        if reply is None and not stop_event.is_set():
            self._note_ik_timeout(_IK_RECV_TIMEOUT)
        if not (
            isinstance(reply, tuple)
            and len(reply) == 3
            and isinstance(reply[0], str)
            and reply[0] == "cleared"
        ):
            self._logger.warning("Unexpected IK lift clearance reply: %r", reply)
            return False
        _, q, moved = reply
        if moved:
            self.set_target(q)
        return bool(moved)

    def _handle_engage_rejection(self, base_msg: object) -> bool:
        """Disengage on an IK-worker ``{"rejected": reason}`` base message.

        The worker refuses an absolute engage whose gripper orientations say
        the left/right rigs are in the opposite hands (see
        ``IKWorker._side_swap_rejection``). Nothing was anchored, so the
        session goes through the same forced-disengage gate as a tracking
        loss: both grips must be released and squeezed again. Returns
        ``True`` when ``base_msg`` was such a rejection.
        """
        if not isinstance(base_msg, dict) or "rejected" not in base_msg:
            self._last_engage_rejection = None
            return False
        reason = str(base_msg["rejected"])
        if reason != self._last_engage_rejection:
            self._last_engage_rejection = reason
            self._logger.error("Teleop engage rejected: %s", reason)
        self._disengage_all()
        return True

    def _publish_tcp_pose(
        self, tcp_msg: dict[str, Any] | None, pose_host_ts: float | None
    ) -> None:
        """Publish a TCP pose and its source timestamp as one sample."""
        previous = self.last_tcp_snapshot
        snapshot = (
            TCPPoseSnapshot.from_message(tcp_msg, pose_host_ts)
            if tcp_msg is not None
            else None
        )
        # Stamp the last *changed* TCP (two seven-float tuples per side) so
        # recording can tell a live pose stream from a frozen one. Timestamp
        # heartbeat changes alone do not count as TCP motion.
        if snapshot is not None and (
            previous is None
            or snapshot.left != previous.left
            or snapshot.right != previous.right
        ):
            self.last_tcp_change_ts = time.perf_counter()
        # This single reference write is the synchronization point for readers.
        self.last_tcp_snapshot = snapshot

    def calibrated_pose_snapshot(self, frame: object) -> TCPPoseSnapshot | None:
        """Map a raw managed-tracker frame into the base frame at its capture time.

        Mantis recording reads this instead of :attr:`last_tcp_snapshot`: the
        IK path publishes a pose only after its solve returns, and stamps it
        with the interpolator's playout instant, so a fresh tracker pose could
        already be on hand while the recorded one was still the older,
        processed sample (and stale-pose QA rejected the take). The tracker
        bridge stamps each frame with its poses' host capture time, which is
        kept as is.

        ``None`` unless both arms are engaged under a calibration the worker
        still reports as active, the frame comes from a managed tracker, and
        both sides are tracked; callers then fall back to the IK snapshot.
        """
        calibration = self.abs_calibration
        if (
            calibration is None
            or frame is None
            or not (self.left_enabled and self.right_enabled)
            or getattr(frame, "pose_source_kind", None) != "tracker"
            or getattr(frame, "t", None) is None
            or not (frame.l_tracked and frame.r_tracked)
            or not all(self.last_tracking.values())
        ):
            return None
        poses = []
        for ee, side in ((frame.l_ee, "left"), (frame.r_ee, "right")):
            pos = np.array([ee.position.x, ee.position.y, ee.position.z])
            quat = np.array(
                [ee.quaternion.x, ee.quaternion.y, ee.quaternion.z, ee.quaternion.w]
            )
            if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(quat))):
                return None
            if np.linalg.norm(quat) < 1e-6:
                return None
            poses.append(calibration.base_pose(side, pos, quat))
        previous = self.last_tcp_snapshot
        return TCPPoseSnapshot(
            pose_host_ts=float(frame.t) / 1000.0,
            left=poses[0],
            right=poses[1],
            # Reach is judged on the IK target; carry the latest verdict.
            out_of_reach=previous.out_of_reach if previous is not None else (),
        )

    def maybe_broadcast_joints(
        self,
        out: np.ndarray,
        robot: object,
        lift: float | None = None,
        head: Any = None,
    ) -> None:
        """Push the joint state and pair status to the headset, throttled.

        Throttled to :data:`JOINT_BROADCAST_HZ`; call from the control loop
        with the 16-DOF command ``out`` (see :meth:`compute_output`). Measured
        positions are preferred when ``robot`` exposes them (``AxolArm``
        ``positions``), falling back to the command in sim. ``lift`` is
        Jelly's lift height as a fraction of its travel (1 = fully raised,
        :attr:`~almond_axol.robot.jelly.Jelly.lift_raised`), ``None`` without
        one. ``head`` is the running motorized head
        (:class:`~almond_axol.robot.head.Head`) or ``None``; its measured pan
        and tilt go out so the headset can keep the head camera's picture
        where the camera points. The message also names this Axol's URDF (under the VR server's
        ``/urdf`` mount), so the headset can draw the robot as it stands.
        Both teleop adapters (``axol teleop`` and collect-data) send it, so
        the headset's robot model and box readout work in each.
        """
        if self._broadcast_json is None:
            return
        now = time.perf_counter()
        if now - self._last_joint_broadcast < 1.0 / JOINT_BROADCAST_HZ:
            return
        self._last_joint_broadcast = now

        from ..constants import urdf_arm_joint_names

        left = out[:8]
        right = out[8:]
        for side in ("left", "right"):
            try:
                meas = getattr(getattr(robot, side, None), "positions", None)
            except Exception:  # noqa: BLE001 - telemetry must never break the loop
                meas = None
            if meas is not None and len(meas) >= 8 and np.all(np.isfinite(meas[:8])):
                if side == "left":
                    left = np.asarray(meas)
                else:
                    right = np.asarray(meas)
        q = {
            name: round(float(v), 4)
            for name, v in zip(urdf_arm_joint_names(is_left=True), left[:7])
        }
        q.update(
            {
                name: round(float(v), 4)
                for name, v in zip(urdf_arm_joint_names(is_left=False), right[:7])
            }
        )
        self._broadcast_json(
            {
                "type": "joints",
                "value": {
                    "q": q,
                    "l_grip": round(float(left[7]), 3),
                    "r_grip": round(float(right[7]), 3),
                    "grip_joints": (
                        {
                            name: round(v, 4)
                            for name, v in self._gripper_joints.values(
                                float(left[7]), float(right[7])
                            ).items()
                        }
                        if self._gripper_joints is not None
                        else {}
                    ),
                    "engaged": self.teleop_enabled,
                    "urdf": self._urdf_file,
                    "lift": (
                        round(float(lift), 4)
                        if lift is not None and math.isfinite(lift)
                        else None
                    ),
                    "head": (
                        {
                            "pan": round(head.position.pan, 4),
                            "tilt": round(head.position.tilt, 4),
                        }
                        if head is not None and head.running
                        else None
                    ),
                    # Gripper-pair geometry from the IK worker: the headset
                    # shows "aligned" when the pair already sits in the
                    # box-mode grasp, i.e. a good moment to switch modes.
                    "pair": self.pair_status,
                },
            }
        )

    def maybe_broadcast_haptics(self, robot: object) -> None:
        """Push each controller's haptic levels to the headset, throttled.

        Call from the control loop next to :meth:`maybe_broadcast_joints`.
        Every call feeds the torque-residual low-pass (hardware only: a
        ``robot`` with ``torque_residuals()``); pushes go out at
        :data:`HAPTICS_BROADCAST_HZ` while any level is non-zero, plus one
        all-zero push when they stop. See :meth:`haptic_levels` for the
        message.
        """
        now = time.perf_counter()
        self._update_torque_lp(robot, now)
        if not self.teleop_enabled:
            # The worker stops reporting proximity once both arms let go;
            # don't replay the last reading at the next engage.
            self.collision_near = None
        if now - self._last_haptics_broadcast < 1.0 / HAPTICS_BROADCAST_HZ:
            return
        dt = now - self._last_haptics_broadcast
        self._last_haptics_broadcast = now
        self._update_push(robot, dt)
        if self._broadcast_json is None:
            return
        levels = self.haptic_levels()
        playing = any(v > 0.0 for side in levels.values() for v in side.values())
        if not playing and not self._haptics_playing:
            return
        self._haptics_playing = playing
        self._broadcast_json({"type": "haptics", "value": levels})

    def haptic_levels(self) -> dict[str, dict[str, float]]:
        """Haptic levels per controller, ``{"left": {"near", "force"}, "right": ...}``.

        Each level is 0 to 1. ``near`` is how close that arm is to the IK
        collision boundary (:attr:`collision_near`), ``force`` how far its
        largest low-passed torque residual (measured minus model gravity,
        less the weight its gripper holds: :attr:`held_loads`) is past
        ``config.haptic_torque``, full at
        ``_HAPTIC_TORQUE_FULL`` times it. A joint under a spring cap
        (:meth:`spring_caps`) starts at ``_HAPTIC_CAP_START`` of its cap if
        that is lower and is full at the cap. Only an engaged arm plays, and
        nothing plays with ``config.haptics`` off or during a return to
        rest, and ``near`` stays 0 with ``config.haptic_near`` off. In
        box mode both arms follow the leading controller, so it
        plays the stronger of the two and the other controller is quiet.
        """
        levels = {side: {"near": 0.0, "force": 0.0} for side in ("left", "right")}
        if not self.config.haptics or self.is_resetting:
            return levels
        near = self.collision_near or {}
        start, full = self._haptic_torque_band()
        for side, engaged in (
            ("left", self.left_enabled),
            ("right", self.right_enabled),
        ):
            if not engaged:
                continue
            raw = float(near.get(side, 0.0)) if self.config.haptic_near else 0.0
            levels[side]["near"] = round(
                max(0.0, (raw - _HAPTIC_NEAR_DEADBAND) / (1.0 - _HAPTIC_NEAR_DEADBAND)),
                3,
            )
            push = self._push.get(side)
            if start is not None and push is not None and push.size:
                n = min(push.size, start.size)
                force = (np.abs(push[:n]) - start[:n]) / (full[:n] - start[:n])
                levels[side]["force"] = round(
                    min(max(float(np.max(force)), 0.0), 1.0), 3
                )
        if self.box_mode and self._box_leader in ("left", "right"):
            leader = self._box_leader
            other = "right" if leader == "left" else "left"
            levels[leader] = {
                key: max(levels[leader][key], levels[other][key])
                for key in ("near", "force")
            }
            levels[other] = {"near": 0.0, "force": 0.0}
        return levels

    def _haptic_torque_band(self) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
        """Per arm joint, the push torque (Nm) where the force cue starts and
        where it is full; ``(None, None)`` with the cue off
        (``config.haptic_torque`` 0). See :meth:`haptic_levels`."""
        torque = float(self.config.haptic_torque)
        if torque <= 0.0:
            return None, None
        start = np.full(len(ARM_JOINTS), torque)
        full = np.full(len(ARM_JOINTS), torque * _HAPTIC_TORQUE_FULL)
        for joint, cap in (self.spring_caps() or {}).items():
            i = ARM_JOINTS.index(joint)
            start[i] = min(start[i], _HAPTIC_CAP_START * cap)
            full[i] = max(min(full[i], cap), start[i] + 1e-3)
        return start, full

    def _update_torque_lp(self, robot: object, now: float) -> None:
        """Feed one torque-residual sample into the haptics low-pass."""
        read = getattr(robot, "torque_residuals", None)
        if not callable(read):
            return
        try:
            residuals = read()
        except Exception:  # noqa: BLE001 - haptics must never break the loop
            return
        dt = 0.0 if self._torque_lp_t is None else now - self._torque_lp_t
        self._torque_lp_t = now
        alpha = 1.0 - float(np.exp(-max(dt, 0.0) / _HAPTIC_TORQUE_TAU_S))
        for side, res in zip(("left", "right"), residuals):
            if res is None:
                self._torque_lp.pop(side, None)
                continue
            # a4 joints can report NaN torque; they add nothing.
            sample = np.nan_to_num(
                np.asarray(res, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            lp = self._torque_lp.get(side)
            if lp is None or lp.shape != sample.shape:
                self._torque_lp[side] = sample
            else:
                lp += alpha * (sample - lp)

    def _update_push(self, robot: object, dt: float) -> None:
        """Refresh the push cue: each arm's low-passed residual less its held load.

        Runs at the haptics rate rather than every control tick: the
        held-load fit costs a few hundred microseconds per arm.
        """
        self._push = {
            side: lp - self._held_torque(robot, side, lp, dt)
            for side, lp in self._torque_lp.items()
        }

    def prepare_haptics(self) -> None:
        """Build the kinematics the held-load estimate needs, before control starts.

        Building them compiles the MuJoCo model and reads the robot's
        calibration, which looks up the arm hub by running ``udevadm`` once
        per CAN interface: 60-180 ms on the Jetson. :meth:`maybe_broadcast_haptics`
        runs on the control loop and never builds them, so owners call this
        once before their control loop starts; otherwise the first grasp of a
        session froze the loop (commands, feedback and recording) for that
        long. Idempotent, and a no-op when the held-load estimate is off.
        """
        if (
            self._held_kinematics is None
            and self.config.haptic_held_load
            and float(self.config.haptic_torque) > 0.0
        ):
            self._held_kinematics = GravityCompensator()

    def _held_torque(
        self, robot: object, side: str, residual: np.ndarray, dt: float
    ) -> np.ndarray:
        """The part of one arm's low-passed ``residual`` its gripper's load explains.

        A gripper holds something while its command is closed, or while box
        mode clamps the box between both grippers. In box mode the fit also
        models the squeeze, so it stays out of the weight estimate, but only
        the weight is explained: the squeeze stays in the push cue. Opening
        the gripper, or leaving box mode, drops the estimate (see
        :class:`~almond_axol.teleop.held_load.HeldLoad`). Zero while nothing
        is held, with ``config.haptic_held_load`` off, or without measured
        joint positions to evaluate the load at.
        """
        zero = np.zeros_like(residual)
        grip = self.l_grip if side == "left" else self.r_grip
        box = self.box_mode and self.teleop_enabled
        start = float(self.config.haptic_torque)
        holding = box or float(grip) < _HELD_GRIP_CLOSED
        if (
            not holding
            or not self.config.haptic_held_load
            or start <= 0.0
            or residual.shape != (len(ARM_JOINTS),)
        ):
            self.held_loads.pop(side, None)
            self._held_q.pop(side, None)
            return zero
        try:
            q = np.asarray(getattr(robot, side).positions, dtype=np.float64)[:7]
        except Exception:  # noqa: BLE001 - no arm or no reading yet
            return zero
        if q.shape != (len(ARM_JOINTS),) or not np.all(np.isfinite(q)):
            return zero
        held = self.held_loads.get(side)
        if held is None or held.squeeze != box:
            held = self.held_loads[side] = HeldLoad(squeeze=box)
        if self._held_kinematics is None:
            # Never built here: this runs on the control loop, and building
            # the model stalls it (see prepare_haptics). Unprepared, the cue
            # simply doesn't explain held loads.
            return zero
        _, rot, jac = self._held_kinematics.mount_jacobian(q, is_left=side == "left")
        last_q = self._held_q.get(side)
        self._held_q[side] = q
        slow = (
            last_q is not None
            and dt > 0.0
            and float(np.max(np.abs(q - last_q))) <= _HELD_SLOW_RAD_S * dt
        )
        learn = 1.0 - float(np.exp(-dt / _HELD_LEARN_TAU_S)) if slow else 0.0
        return held.explain(
            load_regressor(jac, rot, squeeze=box),
            residual,
            tol=_HELD_FIT_TOL * start,
            learn=learn,
        )

    def _maybe_broadcast_urdf_state(self) -> None:
        """Push the URDF overlay state to the headset, throttled to ~60 Hz.

        Only meaningful in absolute (Mantis) mode: the message carries the
        engage-calibrated base transform in VR world coords plus the current
        IK arm solution keyed by URDF joint name, so the web client can render
        the virtual robot exactly where the calibration placed it. The client
        hides the robot while ``base`` is null (before the first engage).
        """
        if self._broadcast_json is None or self.q is None:
            return
        now = time.perf_counter()
        if now - self._last_urdf_broadcast < 1.0 / 60.0:
            return
        self._last_urdf_broadcast = now

        from ..constants import urdf_arm_joint_names

        if self._urdf_joint_names is None:
            self._urdf_joint_names = urdf_arm_joint_names(
                is_left=True
            ) + urdf_arm_joint_names(is_left=False)
        indices = self.left_indices + self.right_indices
        joints = {
            name: float(self.q[qi]) for name, qi in zip(self._urdf_joint_names, indices)
        }
        self._broadcast_json(
            {
                "type": "urdf_state",
                # File under the server's /urdf mount for this Axol version.
                "urdf": self._urdf_file,
                "base": self.abs_base,
                "joints": joints,
                "engaged": self.teleop_enabled,
                # Lighthouse coordinates are unrelated to a
                # view-only Quest's local-floor origin/yaw unless the two
                # installations were explicitly co-registered. Never render
                # a plausible-looking but spatially false calibration overlay.
                "viewer_world_aligned": (
                    self.config.urdf_viewer_world_aligned is not False
                ),
            }
        )

    def _maybe_disengage_stale(
        self,
        conn: multiprocessing.connection.Connection,
        last_frame: object,
        process_alive: Callable[[], bool],
    ) -> None:
        """Force-disengage when the pose stream stops (``disengage_timeout``).

        The pose stream only flows while the headset is presenting, so a gap
        means the operator left VR (or the link died) — through *any* exit
        path, including ones that never deliver the Y-press reset frame
        (system menu, headset doffed, app crash, WiFi drop).

        Staying engaged across the gap is what makes the arms jerk on the
        next VR entry: the resumed frames are measured against the old engage
        snapshot, so the target jumps by however far the controllers moved in
        the meantime. Disengaging freezes the arms in place and makes
        re-entry inert until the operator deliberately re-engages (fresh
        engage snapshot — no jump).

        That freeze is deliberately where it ends: the arms *hold position*
        until an operator acts. A lost link, a quit app, or a crashed headset
        must never move the robot on its own — the operator reconnects and
        either re-engages (tracking resumes from where the arms are) or
        presses reset (X) to send them home.

        Runs on the IK thread. Frame arrivals are timestamped at ingest
        (:meth:`note_frame_reset`) rather than via ``get_frame`` identity,
        which cannot distinguish "stream stopped" from "operator perfectly
        still" (the interpolator's render frame is identity-stable while the
        pose holds).
        """
        last_seen = self._last_frame_time
        if last_seen is None:
            return
        gap = time.perf_counter() - last_seen

        timeout = self.config.disengage_timeout
        if self.teleop_enabled and 0 < timeout <= gap:
            self._logger.info(
                "Teleop disabled: no VR poses for %.2fs (operator left VR or "
                "the link dropped); holding position — re-engage with both "
                "grips, or press reset (X) to return to rest",
                gap,
            )
            self._disengage_all()
            self.raise_alert("link", *self._LINK_ALERT)
            # Also deactivate the IK worker so its next engaged frame performs
            # a fresh engage-snap. Without this, a client that resumes already
            # holding both grips (or a reconnecting SDK client streaming
            # l_lock/r_lock true) would have its first frame solved against the
            # stale snapshot — the exact jump this disengage exists to prevent.
            if last_frame is not None and process_alive():
                try:
                    conn.send(
                        last_frame.model_copy(  # type: ignore[attr-defined]
                            update={"l_lock": False, "r_lock": False}
                        )
                    )
                    result = recv_with_timeout(conn, _IK_RECV_TIMEOUT)
                    if result is not None:
                        # Absolute (Mantis) mode replies are ("q", q, base, tcp).
                        if _is_absolute_reply(result):
                            self.set_target(result[1])
                        else:
                            self.set_target(self._unpack_solution(result))
                    else:
                        self._note_ik_timeout(_IK_RECV_TIMEOUT)
                        self._logger.warning(
                            "IK recv timeout during stale-stream disengage"
                        )
                except Exception as e:  # noqa: BLE001 - keep the loop alive
                    self._logger.error("IK disengage dispatch error: %s", e)

    @staticmethod
    def _pace(t0: float, interval: float) -> None:
        rem = interval - (time.perf_counter() - t0)
        if rem > 0.0:
            time.sleep(rem)
