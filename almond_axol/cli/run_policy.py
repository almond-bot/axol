"""
axol run-policy

Run a trained policy on the Axol robot with its local ZED cameras using
LeRobot's async inference (``lerobot.async_inference``). By default a
``PolicyServer`` is auto-launched in a child process on localhost; pass
``--server_host`` to use a remote inference server started with
``axol inference-server`` on a more powerful machine instead (joint
positions + camera frames are streamed to it over gRPC and it returns
action chunks). ``--policy_type custom`` connects to a compatible external
endpoint over the continuation-capable WebSocket contract (wire version 2).
It sends timestamped observations and accepted-plan references, then adopts
the unexpired suffix of each reply. Model selection, instruction text and
temporal ensembling belong to the external endpoint. Both modes use an
``AxolRobotClient`` (a ``RobotClient`` subclass) with timestamp-aligned camera
and joint observations (see ``AxolRobot.get_observation``).

Each episode runs until the operator types ``s`` (save), ``r`` (rerecord
+ discard), or ``q`` (quit + discard) on stdin. ``--episode_time_s`` is a
safety cap that falls back to the same ``[Enter]=save / r / q`` prompt
when no key has been pressed.
"""

from __future__ import annotations

import gc
import logging
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from lerobot.robots.config import RobotConfig

from .. import progress
from ..constants import PARK_TIMEOUT_S, PARK_ZERO_TIMEOUT_S
from ..lerobot.camera.configuration_zed import ZedCameraConfig
from ..lerobot.robot.config_axol import AxolRobotConfig
from ..lerobot.rollout import (
    ActionPublisher,
    IKResetController,
    RolloutCaptureThread,
    arms_reporting,
)
from ..policy.plan_scheduler import PlanRuntimeConfig
from ..recording import (
    EpisodeDurabilityError,
    make_episode_durable,
    restore_dataset_ownership,
)
from ..robot.base import HardwareCleanupError, mark_hardware_cleanup_uncertain
from ..robot.control import ContactWatchdog
from ..robot.head import HeadConfig, hold_straight_ahead
from ..robot.head import release as release_head
from ..robot.start_pose import StartPoseError, check_start_pose
from ..teleop.config import VRTeleopConfig
from ..teleop.filter import TrapezoidalFilter
from ..utils.logquiet import quiet_noisy_loggers
from .collect_data import check_resume_consistency
from .config import AggregateFn, LogLevel, RunPolicyType, parse

if TYPE_CHECKING:
    from pathlib import Path

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from ..lerobot.robot.robot_axol import AxolRobot

_logger = logging.getLogger(__name__)

# Custom policy servers (``--policy_type custom``): the ``hello`` reply covers
# endpoint preparation — typically a model load — so it gets far
# longer than a steady-state inference round trip.
CUSTOM_POLICY_SETUP_TIMEOUT_S = 300.0


def _default_robot_config() -> AxolRobotConfig:
    """Default Axol robot config for inference: local ZED cameras.

    All three slots (overhead, left_arm, right_arm) are seeded with the
    unassigned sentinel serial ``0`` so each stays reachable as a dotted
    ``--robot_config.cameras.<slot>.serial`` override (or control-panel field),
    but only the slots you assign a serial to are used — the rest are pruned by
    ``AxolRobotConfig.select_assigned_cameras`` (at least one must be assigned;
    assign the cameras the policy was trained on). draccus takes dict fields as
    one inline YAML/JSON value, so assign serials with e.g.
    ``--robot_config.cameras "{overhead: {serial: 41234567}}"``. Other fields
    are overridable too, e.g. ``--robot_config.axol_config.left_stiffness 0.8``
    (match the stiffness used at data-collection time).

    The camera backend keeps collect-data's default (``auto``: the gst
    pipeline when its stack is installed, else the ZED SDK). The two paths
    deliver visibly different frames, and a policy fed frames from a path
    other than the one its demonstrations were recorded through sees images
    it was never trained on, and can start far enough from the arm to trip
    ``max_step_rad``. Override with
    ``--robot_config.video_backend`` only to match a dataset recorded
    through the other path.
    """
    return AxolRobotConfig(
        cameras={
            "overhead": ZedCameraConfig(serial=0),
            "left_arm": ZedCameraConfig(serial=0),
            "right_arm": ZedCameraConfig(serial=0),
        },
    )


def _default_vcodec() -> str:
    """Pick a video codec that can actually open on this machine.

    LeRobot's "auto" prefers the NVIDIA hardware encoder (``h264_nvenc``)
    whenever the codec is compiled into ffmpeg, but on Jetson/Tegra (aarch64)
    there's no desktop ``libnvidia-encode`` to back it, so it fails to open and
    kills the encoder thread mid episode. Default to CPU "h264" (software
    libx264) on aarch64 and let "auto" pick the HW encoder everywhere else.
    """
    import platform

    return "h264" if platform.machine() == "aarch64" else "auto"


@dataclass
class RunPolicyConfig:
    """Config for ``axol run-policy``.

    ``robot_config`` is the full Axol robot config (cameras, per-joint
    gains); nest into it from the CLI (e.g.
    ``--robot_config.axol_config.left_stiffness 0.8``) or pass a
    whole-config file with ``--config_path``. The compliance/stiffness
    blend should match the values used at data-collection time.

    Inference runs on this machine by default (a ``PolicyServer`` child
    process on ``localhost:server_port``). To offload it, start ``axol
    inference-server`` on a GPU machine and pass its address via
    ``--server_host`` — ``policy_path`` / ``policy_type`` / ``device``
    then apply to that server (it downloads the policy itself, so the
    path must be reachable from it, e.g. a HF Hub repo id).

    ``policy_type custom`` connects to a compatible external endpoint using
    the continuation-capable policy contract (wire version 2). Point
    ``--server_host`` / ``--server_port`` at it (default ``127.0.0.1:8765``).
    Nothing is spawned or downloaded; model selection and instruction text
    belong to that endpoint. ``policy_path`` and ``device`` are unused, and
    ``task`` labels the local recording.
    """

    policy_type: RunPolicyType
    task: str
    # LeRobot checkpoint (local path or HF Hub repo id). Required for LeRobot
    # policy types; unused for custom endpoints, which own model selection.
    policy_path: str = ""
    robot_config: RobotConfig = field(default_factory=_default_robot_config)
    # The motorized head, when one is attached. It looks straight ahead for the
    # whole run: nothing else moves it, so the head camera sees one fixed view.
    head: HeadConfig = field(default_factory=HeadConfig)
    episode_time_s: int = 120  # 0 means operator-ended custom-policy episodes
    # An explicit q parks through rest and zero before releasing torque. Other
    # exits preserve support when enabled. Existing clients keep their normal
    # shutdown behavior unless explicitly opted in.
    soft_park_on_quit: bool = False
    # Control/recording rate — must equal the fps the policy was trained at
    # (collect-data's default, 30). A 60 fps checkpoint needs --fps 60; the
    # sanity check below refuses a mismatch rather than replaying actions at
    # the wrong speed.
    fps: int = 30
    # Escape hatch for the training-fps sanity check: when the checkpoint
    # records the fps its dataset was collected at (see _training_fps) and it
    # differs from --fps, run-policy refuses to start — actions would replay
    # at the wrong speed. Set true only for deliberate speed experiments.
    allow_fps_mismatch: bool = False
    # Video codec for the recorded LeRobot dataset; defaults per-platform (see
    # _default_vcodec). Override with any of LeRobot's VALID_VIDEO_CODECS
    # (e.g. auto, h264, libsvtav1).
    vcodec: str = field(default_factory=_default_vcodec)
    repo_id: str | None = None
    root: str | None = None
    push_to_hub: bool = False
    device: str = "cuda"
    server_host: str | None = None
    server_port: int = 8765
    # Custom policies use compressed observations and a plan dispatcher.
    plan_config: PlanRuntimeConfig = field(default_factory=PlanRuntimeConfig)
    actions_per_chunk: int = 50
    chunk_size_threshold: float = 0.9
    aggregate_fn: AggregateFn = "temporal_ensemble"
    temporal_ensemble_coeff: float = 0.01
    # Horizon fade for the temporal ensemble: each chunk's weight tapers to
    # near-zero over the last ``ensemble_blend_s`` seconds' worth of its
    # prediction horizon, so the ensemble doesn't step when the oldest
    # chunk's coverage expires mid-queue. 0 disables.
    ensemble_blend_s: float = 0.2
    # Chunk alignment: each incoming chunk's instantaneous offset from the
    # currently executing trajectory (the stale-observation re-anchor
    # disagreement, which scales with inference latency) is cancelled at
    # arrival and faded back in over this many seconds. Removes the ~5 Hz
    # advance/pull-back oscillation at its source while absolute corrections
    # still land with a ~1 s time constant; shape corrections (the actual
    # policy behavior) pass through unfaded. 0 disables.
    align_fade_s: float = 1.0
    # Per-joint velocity/acceleration limits for the execution-side
    # TrapezoidalFilter that shapes every command sent to the arms. The
    # defaults are teleop's constants — the only command profile the policy
    # ever saw in training — so legitimate policy motion passes through
    # essentially untouched while chunk-boundary snaps (which violate the
    # acceleration limit ~10x regardless of how slow the inference platform
    # is) get spread over the ticks the physical arm needs anyway. This is
    # what keeps the arm smooth on any inference hardware: a late chunk
    # decelerates the arm to a hold and ramps it back out instead of
    # freeze-then-lurch. Set either to 0 to disable the filter.
    exec_max_vel: float = VRTeleopConfig.teleop_max_vel
    exec_max_accel: float = VRTeleopConfig.teleop_max_accel
    # Start check for joint-space policies: the first action of each episode
    # must keep every arm joint within this many radians of the measured pose,
    # or the episode is discarded before anything moves. Demonstrations start
    # from rest, so a policy that is in distribution begins where the arm is;
    # a large first offset means its inputs are not (a different scene, or a
    # state channel that never varied in training blowing up the normalizer).
    # Grippers are exempt. 0 disables.
    max_first_action_offset_rad: float = 0.15
    # Contact watchdog for the between-episode return-to-rest: a joint torque
    # residual (measured minus modeled gravity, Nm) sustained above this
    # drops the arms into a limp gravity-comp hold instead of pulling
    # through — free them by hand, then continue (Enter / the panel's Start)
    # to replan from wherever they were left. 0 disables the watchdog.
    reset_torque_threshold: float = 6.0
    # Hard modeled clearance for the Mink reset planner (metres).
    mink_reset_collision_margin: float = 0.01
    # Shutdown park: on stop the arms return to rest and then continue to the
    # all-zero joint pose — hanging straight down — holding their grasp,
    # before the motors are released. False stops the park at rest. The
    # control panel's "Park to zero on stop" (``teleop.park_to_zero``).
    park_to_zero: bool = True
    # Optional deployment rest goals, in radians (seven arm joints per side).
    # Omitted sides retain the generic teleoperation rest configuration.
    rest_pose_left: list[float] | None = None
    rest_pose_right: list[float] | None = None
    # Contact watchdog while the *policy* drives the arms: the same
    # sustained-torque-residual trip, checked on every executed action. On a
    # trip the episode aborts (nothing is saved) and the arms drop into the
    # limp gravity-comp hold; clear them by hand, then continue to return to
    # rest and start the next attempt. 0 (the default) disables it — the
    # policy pushes on the scene on purpose, so only the return-to-rest
    # guard is always on; set a threshold (16 is the control panel's
    # suggested value) to enable.
    policy_torque_threshold: float = 0.0
    # Velocity damping (Nm·s/rad) for that contact-fallback hold; same
    # semantics as `axol gravity-comp --kd`.
    reset_gravity_comp_kd: float = 0.25
    rerun_ip: str | None = None
    rerun_port: int = 9876
    log_level: LogLevel = "INFO"


# ----------------------------------------------------------------------
# Episode control: abstracts how start/save/rerecord/quit decisions arrive.
#
# The CLI reads them from stdin (``s`` / ``r`` / ``q`` + Enter prompts); the
# web control panel pushes them through a queue from the API. ``_run`` is
# agnostic — it only calls the small surface below, and phrases its operator
# prompts without naming a key or a button, since each control renders the
# affordance its own surface has (the terminal appends "[Enter]", the panel
# draws a button). ``begin_gate`` / ``poll_gate`` are a non-blocking form of
# the between-episode gate for ``collect-dagger``, whose idle phase has to
# keep ticking VR teleop while it waits; ``begin_episode``'s optional subtask
# hook lets the operator switch a running policy's instruction mid-episode
# (``--subtasks``).
# ----------------------------------------------------------------------

# Buttons the panel renders per phase (see EpisodeControls in the web app).
# The gates aren't here: each has a single button whose label depends on what
# continuing does — start the next episode, or end a limp contact hold — so
# they're carried as gate state instead.
_POLICY_PHASE_CONTROLS: dict[str, tuple[dict[str, Any], ...]] = {
    "recording": (
        {"command": "s", "label": "Save"},
        {"command": "r", "label": "Discard"},
    ),
    # The time cap already stopped the rollout, but the operator still owes a
    # save/discard decision — so the same buttons stay live.
    "deciding": (
        {"command": "s", "label": "Save"},
        {"command": "r", "label": "Discard"},
    ),
}

# Panel status line per phase. The gate phases ("ready" / "contact") instead
# show their live gate message, which carries the operator instruction.
_POLICY_PHASE_MESSAGES: dict[str, str] = {
    "preparing": "Preparing…",
    "recording": "Episode running. Press Save to keep it or Discard to redo it.",
    "deciding": "Time limit reached. Press Save to keep it or Discard to redo it.",
    "resetting": "Returning to rest…",
}

# The guarded return-to-rest hit something and dropped the arms into a limp
# gravity-comp hold. Shared by both controls so the terminal prompt and the
# panel's status line say the same thing.
_CONTACT_PROMPT = (
    "The arms hit something while returning to rest and are now limp. "
    "Move them clear by hand, then press Return to rest."
)

# A discarded episode drops the arms into the same limp hold so the operator
# can untangle/reposition them by hand before anything moves on its own.
_DISCARD_LIMP_PROMPT = (
    "Episode discarded. The arms are limp, so you can move them by hand. "
    "Reset the scene, then press Return to rest."
)

# The tracking contact watchdog tripped mid-episode (the policy pushed or
# pulled on something sustained above the threshold), so the rollout was
# aborted and the arms dropped into the limp hold.
_EPISODE_CONTACT_PROMPT = (
    "The arms hit something, so the episode stopped and the arms are now "
    "limp. Move them clear by hand, then press Return to rest."
)

# Panel phases a gate can open in (snapshot() renders a single gate button
# for any of them). "contact" is the guarded return-to-rest's limp
# gravity-comp hold, badged as needing the operator rather than as a plain
# "ready to start"; "limp" is the discard-cleanup hold.
_GATE_READY = "ready"
_GATE_CONTACT = "contact"


class _StdinPolicyControl:
    """Terminal episode control: stdin keystrokes + Enter-to-continue prompts."""

    def __init__(
        self,
        *,
        eof_choice: str | None = None,
        immediate_quit: bool = False,
        quit_from_holds: bool = False,
    ) -> None:
        self._stop: "threading.Event | None" = None
        self._result: dict[str, str | None] = {"choice": None}
        self._thread: "threading.Thread | None" = None
        self.quit_requested = False
        self._eof_choice = eof_choice
        self._immediate_quit = immediate_quit
        # ``q`` at a limp contact/discard hold quits (and the arms lose their
        # gravity-comp support at teardown). Only the custom policy interface
        # opts in; elsewhere a hold keeps its original "any input returns to
        # rest" prompt so a stray ``q`` can't drop the arms.
        self._quit_from_holds = quit_from_holds

    def await_continue(
        self, message: str, label: str = "Start episode", phase: str = _GATE_READY
    ) -> bool:
        quittable = phase == _GATE_READY or self._quit_from_holds
        try:
            raw = input(
                f"{message} [Enter]=continue, q=quit: "
                if quittable
                else f"{message} [Enter] "
            )
            self.quit_requested = False
            if quittable and raw.strip().lower() == "q":
                self.quit_requested = phase == _GATE_READY
                return False
            return True
        except (EOFError, KeyboardInterrupt):
            self.quit_requested = False
            return False

    def await_contact_clear(self) -> bool:
        return self.await_continue(_CONTACT_PROMPT, phase=_GATE_CONTACT)

    def await_episode_contact_clear(self) -> bool:
        return self.await_continue(_EPISODE_CONTACT_PROMPT, phase=_GATE_CONTACT)

    def await_manual_reset(self) -> bool:
        return self.await_continue(_DISCARD_LIMP_PROMPT, phase="limp")

    def begin_gate(
        self, message: str, label: str = "Start episode", phase: str = _GATE_READY
    ) -> None:
        _logger.info(message)

    def note_gate(
        self, message: str, label: str = "Start episode", phase: str = _GATE_READY
    ) -> None:
        # Panel-only: a terminal session reads the announcements instead.
        pass

    def note_episode(self, episode: int) -> None:
        # Panel-only readout; the terminal announces episodes via the log.
        pass

    def note_dataset(self, repo_id: str, root: "Path") -> None:
        # Panel-only: names the dataset the panel's preview follows.
        pass

    def poll_gate(self) -> str | None:
        # Terminal collect-dagger opens an episode from the VR record button
        # only, so there is nothing to poll here.
        return None

    def begin_episode(
        self,
        on_subtask: "Callable[[int], None] | None" = None,
        num_subtasks: int = 0,
    ) -> None:
        self._start_reader(on_subtask, num_subtasks)

    def _start_reader(
        self,
        on_subtask: Callable[[int], None] | None = None,
        num_subtasks: int = 0,
        *,
        allowed_choices: tuple[str, ...] = ("s", "r", "q"),
    ) -> None:
        from ..lerobot.rollout import stdin_watcher

        self._stop = threading.Event()
        self._result = {"choice": None}
        self.quit_requested = False
        ready = threading.Event()
        self._thread = threading.Thread(
            target=stdin_watcher,
            args=(self._stop, self._result, on_subtask, num_subtasks),
            kwargs={
                "eof_choice": self._eof_choice,
                "immediate_quit": self._immediate_quit,
                "ready_event": ready,
                "allowed_choices": allowed_choices,
            },
            name="axol-stdin-watcher",
            daemon=True,
        )
        self._thread.start()
        if not ready.wait(timeout=1.0):
            self.end_episode()
            raise RuntimeError("stdin watcher did not become ready")
        self._check_reader_error()

    def _check_reader_error(self) -> None:
        if error := self._result.get("error"):
            raise RuntimeError(f"Episode input reader failed: {error}")

    def poll_choice(self) -> str | None:
        self._check_reader_error()
        choice = self._result.get("choice")
        if choice == "q":
            self.quit_requested = True
        return choice

    def resolve_timeout(self, episode_time_s: int) -> str:
        try:
            raw = input(
                f"Episode time cap ({episode_time_s}s) reached. [Enter]=save, r=rerecord, q=quit: "
            )
        except (EOFError, KeyboardInterrupt):
            self.quit_requested = False
            return "abort"
        raw = raw.strip().lower()
        self.quit_requested = raw == "q"
        return "q" if raw == "q" else ("r" if raw == "r" else "s")

    def end_episode(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                raise RuntimeError("stdin watcher did not stop before the next prompt")
        self._check_reader_error()

    def discard_quit_input(self) -> None:
        """Do not let a trailing Enter acknowledge a later parking failure."""
        if self._immediate_quit and self.quit_requested:
            import sys
            import termios

            if sys.stdin.isatty():
                termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)

    def note_saved(self) -> None:
        # Web-control-only bookkeeping; the terminal path shows saves via the log.
        pass

    def close(self) -> None:
        self.end_episode()


class _QueuePolicyControl:
    """Web episode control: decisions arrive as API-pushed queue commands.

    Accepts ``s`` / ``r`` / ``q`` for the running episode and ``continue``
    (alias ``start``) to advance through a gate — the between-episode "reset
    the scene" one, or the limp hold a contact during the return-to-rest
    drops the arms into.

    :meth:`snapshot` is what the control panel renders — the phase, a status
    line, and the buttons that make sense right now — so the panel follows the
    run without hardcoding this flow.
    """

    def __init__(self, stop_event: "threading.Event") -> None:
        import queue

        self._q: "queue.Queue[str]" = queue.Queue()
        self._stop = stop_event
        self._choice: str | None = None
        self.quit_requested = False
        self._on_subtask: "Callable[[int], None] | None" = None
        self._num_subtasks = 0
        # Episode phase/count, read by the serve runner so the web control panel
        # on ANY connected computer can show the right controls (see snapshot()).
        self._state_lock = threading.Lock()
        self._phase = "preparing"
        self._episodes_recorded = 0
        # The (1-based) dataset episode being recorded, when the session
        # numbers episodes off the dataset (a resumed dataset counts past the
        # session's own saves) — see note_episode(). None falls back to the
        # session count.
        self._episode: int | None = None
        # Instruction + button label of the gate currently open, if any.
        self._gate_message = ""
        self._gate_label = "Start episode"
        # The dataset this session records into (note_dataset), so the
        # panel's dataset preview can follow it.
        self._dataset: dict[str, str] | None = None

    def push(self, command: str) -> None:
        self._q.put(command)

    def _set_phase(self, phase: str) -> None:
        with self._state_lock:
            self._phase = phase

    def note_saved(self) -> None:
        with self._state_lock:
            self._episodes_recorded += 1

    def note_episode(self, episode: int) -> None:
        """The (1-based) dataset episode about to be recorded."""
        with self._state_lock:
            self._episode = episode

    def note_dataset(self, repo_id: str, root: "Path") -> None:
        """The dataset this session records into (the snapshot's ``dataset``)."""
        from pathlib import Path

        with self._state_lock:
            self._dataset = {"repoId": repo_id, "root": str(Path(root).resolve())}

    def snapshot(self) -> dict[str, Any]:
        """Thread-safe phase/count/message/buttons for the /api/op/status API."""
        with self._state_lock:
            phase = self._phase
            if phase in ("ready", "contact", "limp"):
                message = self._gate_message
                controls = [{"command": "start", "label": self._gate_label}]
            else:
                message = _POLICY_PHASE_MESSAGES.get(phase, "")
                controls = [dict(c) for c in _POLICY_PHASE_CONTROLS.get(phase, ())]
            snap: dict[str, Any] = {
                "phase": phase,
                # Saves are what number an episode, so a discarded rollout is
                # re-recorded under the same number — as the log line says.
                # note_episode() overrides for sessions numbering off the
                # dataset (a resume counts past the session's own saves).
                "episode": (
                    self._episode
                    if self._episode is not None
                    else self._episodes_recorded + 1
                ),
                "episodesRecorded": self._episodes_recorded,
                "message": message,
                "controls": controls,
            }
            if self._dataset is not None:
                snap["dataset"] = dict(self._dataset)
            return snap

    def _drain(self) -> None:
        import queue

        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    @staticmethod
    def _gate_decision(cmd: str) -> str | None:
        """Map a queued command to a gate decision, or None to keep waiting."""
        if cmd in ("continue", "start", "s"):
            return "go"
        return "quit" if cmd == "q" else None

    def _take_subtask(self, cmd: str) -> bool:
        """Route a subtask number to the live policy. True if ``cmd`` was one."""
        if not (self._num_subtasks and self._on_subtask and cmd.isdigit()):
            return False
        idx = int(cmd)
        if 1 <= idx <= self._num_subtasks:
            self._on_subtask(idx)
        return True

    def begin_gate(
        self, message: str, label: str = "Start episode", phase: str = _GATE_READY
    ) -> None:
        _logger.info(message)
        with self._state_lock:
            self._phase = phase
            self._gate_message = message
            self._gate_label = label

    def note_gate(
        self, message: str, label: str = "Start episode", phase: str = _GATE_READY
    ) -> None:
        """Re-label the open gate for the panel, without re-announcing it.

        ``begin_gate`` speaks its message, which is right when a gate opens
        and wrong for a transient swap *inside* one — a contact hold that
        interrupts an idle-phase home states its own instruction and then
        hands the gate back unchanged, and neither hand-off should be announced
        again.
        """
        with self._state_lock:
            self._phase = phase
            self._gate_message = message
            self._gate_label = label

    def poll_gate(self) -> str | None:
        """Non-blocking gate check, for callers that must keep ticking."""
        import queue

        while True:
            try:
                cmd = self._q.get_nowait()
            except queue.Empty:
                return None
            decision = self._gate_decision(cmd)
            if decision is not None:
                return decision

    def _await_gate(self, phase: str, message: str, label: str) -> bool:
        """Open a gate for the panel and block until the operator resolves it."""
        import queue

        _logger.info(message)
        with self._state_lock:
            self._phase = phase
            self._gate_message = message
            self._gate_label = label
        while not self._stop.is_set():
            try:
                cmd = self._q.get(timeout=0.25)
            except queue.Empty:
                continue
            decision = self._gate_decision(cmd)
            if decision is not None:
                self.quit_requested = decision == "quit" and phase == _GATE_READY
                return decision == "go"
        return False

    def await_continue(
        self, message: str, label: str = "Start episode", phase: str = _GATE_READY
    ) -> bool:
        cleared = self._await_gate(phase, message, label)
        if cleared and phase == _GATE_CONTACT:
            # The return replans and plays from here, so drop the contact
            # buttons rather than leave them up over a moving arm.
            self._set_phase("resetting")
        return cleared

    def await_contact_clear(self) -> bool:
        cleared = self._await_gate("contact", _CONTACT_PROMPT, "Return to rest")
        if cleared:
            # The return replans and plays from here, so drop the contact
            # buttons rather than leave them up over a moving arm.
            self._set_phase("resetting")
        return cleared

    def await_episode_contact_clear(self) -> bool:
        """Gate for the mid-episode contact hold; resolves to a return-to-rest."""
        cleared = self._await_gate("contact", _EPISODE_CONTACT_PROMPT, "Return to rest")
        if cleared:
            self._set_phase("resetting")
        return cleared

    def await_manual_reset(self) -> bool:
        """Gate for the discard-cleanup limp hold; resolves to a return-to-rest."""
        cleared = self._await_gate("limp", _DISCARD_LIMP_PROMPT, "Return to rest")
        if cleared:
            self._set_phase("resetting")
        return cleared

    def begin_episode(
        self,
        on_subtask: "Callable[[int], None] | None" = None,
        num_subtasks: int = 0,
    ) -> None:
        self._choice = None
        self.quit_requested = False
        self._on_subtask = on_subtask
        self._num_subtasks = num_subtasks
        self._drain()
        self._set_phase("recording")

    def poll_choice(self) -> str | None:
        import queue

        if self._choice is not None:
            return self._choice
        while True:
            try:
                cmd = self._q.get_nowait()
            except queue.Empty:
                return None
            if cmd in ("s", "r", "q"):
                self._choice = cmd
                if cmd == "q":
                    self.quit_requested = True
                return cmd
            # Subtask switches keep the episode running; anything else is
            # ignored rather than mistaken for a decision.
            self._take_subtask(cmd)

    def resolve_timeout(self, episode_time_s: int) -> str:
        import queue

        _logger.info(
            f"Episode time cap ({episode_time_s}s) reached — choose save/rerecord/quit."
        )
        # The cap stopped recording, but the operator still owes a save/rerecord/
        # quit decision — keep the choice controls live (begin/end_episode leave
        # the phase at "recording"/"resetting", neither of which enables them).
        self._set_phase("deciding")
        while not self._stop.is_set():
            try:
                cmd = self._q.get(timeout=0.25)
            except queue.Empty:
                continue
            if cmd in ("s", "r", "q"):
                self._set_phase("resetting")
                self.quit_requested = cmd == "q"
                return cmd
        return "abort"

    def end_episode(self) -> None:
        # The episode ended; the loop returns to rest before the next gate.
        self._on_subtask = None
        self._set_phase("resetting")

    def close(self) -> None:
        pass


def main(argv: list[str]) -> None:
    """Parse the CLI config and run the policy, exiting cleanly on hardware faults."""
    cfg = parse(RunPolicyConfig, argv, settings_op="run-policy")
    # force=True: importing lerobot (at module load) installs a root handler
    # and leaves the root level at WARNING, which would otherwise make this a
    # no-op and silently drop every _logger.info() status line.
    logging.basicConfig(level=getattr(logging, cfg.log_level), force=True)
    quiet_noisy_loggers()

    # Translate operator-actionable hardware faults into a clean non-zero
    # exit instead of a multi-frame traceback.
    import sys

    import can

    from ..motor.errors import MotorError

    try:
        _run(cfg)
    except (MotorError, can.CanError) as exc:
        _logger.error("Robot hardware error: %s. Exiting.", exc)
        sys.exit(1)


def _wait_for_port(host: str, port: int, timeout: float = 30.0) -> None:
    """Block until ``host:port`` accepts a TCP connection or ``timeout`` elapses."""
    deadline = time.perf_counter() + timeout
    last_exc: Exception | None = None
    while time.perf_counter() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError as exc:
            last_exc = exc
            time.sleep(0.25)
    raise TimeoutError(
        f"PolicyServer at {host}:{port} did not become reachable within "
        f"{timeout:.1f}s (last error: {last_exc!r})."
    )


def _training_fps(policy_path: str) -> int | None:
    """Safely resolve the fps the checkpoint was trained at from JSON metadata."""
    from ..lerobot.action_schema import resolve_policy_training_fps

    return resolve_policy_training_fps(policy_path)


def _check_training_fps(cfg: RunPolicyConfig) -> None:
    """Refuse to run when ``--fps`` differs from the checkpoint's training fps.

    A policy trained on 30 Hz data but executed at 60 Hz replays every action
    chunk at double speed (and drifts the chunk-timestep bookkeeping), so a
    detectable mismatch is a hard error unless ``--allow_fps_mismatch`` is
    set. A Hub checkpoint whose training fps cannot be determined is rejected:
    unlike a local hand-built checkpoint, there is no operator-controlled
    colocated metadata to justify guessing its execution rate.
    """
    trained_fps = _training_fps(cfg.policy_path)
    if trained_fps is None:
        from pathlib import Path

        if not Path(cfg.policy_path).is_dir():
            raise ValueError(
                "Could not determine the training fps for Hub policy "
                f"{cfg.policy_path!r} from its train_config.json / training "
                "dataset meta/info.json. Refusing to guess an execution rate: "
                "publish the dataset metadata referenced by the checkpoint, "
                "or use a local checkpoint with verified metadata."
            )
        _logger.warning(
            "Could not determine the fps the policy at %s was trained at "
            "(no readable train_config.json / dataset meta); skipping the "
            "fps sanity check. Make sure --fps matches the training data.",
            cfg.policy_path,
        )
        return
    if trained_fps == cfg.fps:
        return
    if cfg.allow_fps_mismatch:
        _logger.warning(
            "--fps %d does not match the policy's training fps %d; continuing "
            "because --allow_fps_mismatch is set.",
            cfg.fps,
            trained_fps,
        )
        return
    raise ValueError(
        f"--fps {cfg.fps} does not match the fps this policy was trained at "
        f"({trained_fps}, recorded by the checkpoint's train_config.json / "
        f"training-dataset meta). Actions would replay at the wrong speed. "
        f"Pass --fps {trained_fps}, or --allow_fps_mismatch true to override "
        f"deliberately."
    )


def _serve_policy_server(server_cfg_dict: dict[str, Any]) -> None:
    """Entry point for the policy-server child process.

    Lives at module scope so it's picklable by ``mp.get_context('spawn')``.
    SIGINT is ignored so Ctrl+C in the parent terminal doesn't dump a gRPC
    traceback; the parent explicitly terminates the server during cleanup.

    Args:
        server_cfg_dict: ``PolicyServerConfig`` keyword arguments.
    """
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)

    from ..lerobot.inference_patch import (
        disable_observation_similarity_filter,
        enable_action_schema_handshake,
    )

    disable_observation_similarity_filter()
    enable_action_schema_handshake()

    # Register the Mantis relative-EE processor steps so checkpoints trained with
    # `axol mantis.train` deserialize their processor pipelines here.
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.async_inference.policy_server import serve

    from ..mantis import processor as _mantis_processor  # noqa: F401

    serve(PolicyServerConfig(**server_cfg_dict))


def _measured_joint_action(
    action_names: "tuple[str, ...]", left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    """Measured arm positions laid out in the joint action schema's order.

    The joint schema is the left arm's keys then the right arm's, each in
    Joint order with the gripper key dropped on the gripperless SKU, while
    ``AxolRobot.positions`` always reports (8,) per arm — so the first
    ``len(action_names) // 2`` entries of each side line up with the schema.
    """
    per_arm = len(action_names) // 2
    return np.concatenate(
        [np.asarray(left)[:per_arm], np.asarray(right)[:per_arm]]
    ).astype(np.float32)


def _first_action_offset(
    target: np.ndarray,
    measured: np.ndarray,
    arm_indices: "list[int]",
    action_names: "tuple[str, ...]",
) -> tuple[str, float]:
    """The arm joint whose first target lies furthest from the measured pose."""
    deltas = np.abs(np.asarray(target)[arm_indices] - np.asarray(measured)[arm_indices])
    worst = int(np.argmax(deltas))
    return action_names[arm_indices[worst]], float(deltas[worst])


def _snap_to_newest_indices(
    action_features: "list[str] | dict[str, Any]",
) -> tuple[int, ...]:
    """Indices of the action dims that bypass temporal-ensemble averaging.

    These dims snap to the newest contributing chunk's value instead of the
    recency-weighted average (see ``_ensemble_chunks``). Derived from the
    action feature names — never hardcoded positions — so they track both the
    joint layout (16-dim, grippers at 7/15, no EE axes) and the Cartesian
    layout (14-dim, grippers at 6/13, EE rotation axes at 3-5/10-12):

    - Grippers (``*gripper.pos``): averaging would smear bang-bang grasp
      commands into a slow squeeze.
    - Rotation-vector dims (``*_ee.rx/.ry/.rz``): rotation vectors
      double-cover SO(3), and the composed absolute rotvecs the Mantis policy
      emits are canonicalized to angle in [0, pi]. Two nearly identical
      orientations near the pi boundary can therefore arrive as ``+pi*a``
      and ``-pi*a`` in successive chunks; their weighted average is ~the
      identity rotation — a violent wrist snap through the workspace.
      Averaging rotvecs is only valid for nearby representatives, which the
      ensemble cannot guarantee, so orientation follows the newest chunk
      verbatim.

    Args:
        action_features: The robot's ordered action feature names (dict keys
            or list), e.g. ``AxolRobot.action_features``.

    Returns:
        Sorted tuple of flat action-vector indices to snap.
    """
    return tuple(
        i
        for i, key in enumerate(action_features)
        if key.endswith("gripper.pos") or key.endswith((".rx", ".ry", ".rz"))
    )


def _align_action_chunk(
    incoming_actions: Any,
    *,
    last_target: Any,
    latest_action: int,
    align_ticks: int,
    exempt_indices: tuple[int, ...],
) -> None:
    """Fade a chunk's linear offset from the last executed target in place.

    ``exempt_indices`` must include non-linear or discrete action dimensions.
    In particular, Cartesian rotation vectors cannot be componentwise aligned:
    the physically equivalent representatives ``+pi * axis`` and ``-pi * axis``
    would look about ``2*pi`` apart and create a large artificial wrist sweep.
    Grippers are exempt for the same reason they bypass ensembling (bang-bang
    commands should not be smeared).

    This is kept separate from the LeRobot client subclass so the physical
    continuity boundary can be regression-tested without opening a gRPC client.
    """
    if align_ticks <= 0 or not incoming_actions or last_target is None:
        return

    import torch

    sorted_in = sorted(incoming_actions, key=lambda action: action.get_timestep())
    anchor_ts = latest_action + 1
    origin = sorted_in[0].get_timestep()
    idx = min(max(anchor_ts - origin, 0), len(sorted_in) - 1)
    anchor_action = sorted_in[idx].get_action()
    previous = torch.as_tensor(
        last_target, dtype=anchor_action.dtype, device=anchor_action.device
    )
    offset = previous - anchor_action
    for exempt_idx in exempt_indices:
        offset[exempt_idx] = 0.0
    for timed_action in sorted_in:
        fade = 1.0 - (timed_action.get_timestep() - anchor_ts) / align_ticks
        fade = min(max(fade, 0.0), 1.0)
        if fade > 0.0:
            timed_action.get_action().add_(offset * fade)


def _lingering_episode_thread_error(
    threads: list[tuple[str, Any]],
) -> HardwareCleanupError | None:
    """Return a fail-closed error if any episode worker missed its join bound."""
    alive = [
        name for name, thread in threads if thread is not None and thread.is_alive()
    ]
    if not alive:
        return None
    return HardwareCleanupError(
        f"episode worker(s) did not stop: {', '.join(alive)}; hardware access may still be active"
    )


def _shutdown_policy_server_process(
    process: Any,
    *,
    terminate_timeout: float = 5.0,
    kill_timeout: float = 2.0,
) -> None:
    """Terminate, reap, and prove exit of the retained policy-server child.

    ``terminate()`` and ``kill()`` only request shutdown.  Each request is
    followed by a bounded join and liveness probe, including the final kill,
    and failures never prevent the stronger remaining actions from running.
    Any cleanup failure is propagated even when a later probe proves exit.
    """
    failures: list[tuple[str, BaseException]] = []

    def join(label: str, timeout: float) -> None:
        try:
            process.join(timeout=timeout)
        except BaseException as error:
            failures.append((label, error))

    def is_alive(label: str) -> bool:
        try:
            return bool(process.is_alive())
        except BaseException as error:
            failures.append((label, error))
            # An unavailable liveness proof must receive the same escalation
            # as a definitely-live server.
            return True

    alive = is_alive("initial liveness check")
    if not alive:
        # Reap an already-exited child as well; a liveness probe alone does not
        # collect its process-table entry.
        join("reap join", 0.0)
        alive = is_alive("post-reap liveness check")
    if alive:
        try:
            process.terminate()
        except BaseException as error:
            failures.append(("terminate", error))
        join("post-terminate join", terminate_timeout)
        alive = is_alive("post-terminate liveness check")
    if alive:
        try:
            process.kill()
        except BaseException as error:
            failures.append(("kill", error))
        join("post-kill join", kill_timeout)
        alive = is_alive("post-kill liveness check")

    if not alive and not failures:
        return

    if alive:
        error = RuntimeError(
            "policy server did not stop; background process ownership is uncertain"
        )
    else:
        error = RuntimeError(
            "policy server cleanup encountered an error after exit was proved"
        )
    for label, failure in failures:
        error.add_note(
            f"additional policy-server {label} failure: {type(failure).__name__}: {failure}"
        )
    if failures:
        raise error from failures[0][1]
    raise error


def _stop_episode_workers(
    *,
    client: Any,
    capture: RolloutCaptureThread | None,
    workers: list[tuple[str, Any]],
    join_timeout: float = 5.0,
) -> tuple[bool, BaseException | None]:
    """Stop and prove exit for every worker before its resources are mutated.

    The first pass is graceful. If any started worker remains, close the gRPC
    channel and disconnect capture cameras to unblock network/frame reads, then
    retry the exact retained thread objects. ``False`` is returned unless every
    final liveness probe proves exit; callers must then skip dataset buffer
    mutation/finalization and robot disconnect entirely.
    """
    failures: list[tuple[str, BaseException]] = []

    def remember(label: str, error: BaseException) -> None:
        failures.append((label, error))

    try:
        client.shutdown_event.set()
    except BaseException as error:
        remember("client stop signal", error)
    if capture is not None:
        try:
            capture.request_stop()
        except BaseException as error:
            remember("capture stop signal", error)
    # A partial thread-start failure can leave one worker waiting forever for
    # the other barrier parties. Abort is harmless after a completed rendezvous.
    try:
        client.start_barrier.abort()
    except BaseException as error:
        remember("episode start barrier abort", error)

    def join_and_probe() -> list[str]:
        for name, thread in workers:
            if thread is None:
                continue
            try:
                # join() raises for a thread whose start() never ran. Such a
                # thread owns nothing and its final is_alive() proves that.
                if getattr(thread, "ident", None) is not None or thread.is_alive():
                    thread.join(timeout=join_timeout)
            except BaseException as error:
                remember(f"{name} join", error)

        alive: list[str] = []
        for name, thread in workers:
            if thread is None:
                continue
            try:
                if thread.is_alive():
                    alive.append(name)
            except BaseException as error:
                remember(f"{name} liveness check", error)
                # Failure to prove exit is indistinguishable from liveness for
                # ownership purposes and must trigger the escalation/fail-close.
                alive.append(name)
        return alive

    alive = join_and_probe()
    escalated = bool(alive)
    if alive:
        # Closing the channel releases a receiver blocked in GetActions and
        # makes the client unusable for another episode, so even a successful
        # retry ends this run rather than silently continuing on a torn client.
        try:
            client.stop()
        except BaseException as error:
            remember("client channel close", error)
        camera_reader_alive = any(name in {"capture", "observation"} for name in alive)
        if capture is not None and camera_reader_alive:
            try:
                capture.unblock_inputs()
            except BaseException as error:
                remember("capture input unblock", error)
        elif camera_reader_alive:
            # Recording is optional, but the observation worker always reads
            # cameras. With no capture object available, disconnect each
            # camera directly so a native frame read still gets a chance to
            # return. Motor/CAN teardown remains deferred until all workers
            # have exited.
            camera_error: BaseException | None = None
            for name, camera in getattr(client.robot, "cameras", {}).items():
                try:
                    disconnect = getattr(camera, "disconnect", None)
                    if callable(disconnect):
                        disconnect()
                except BaseException as error:
                    if camera_error is None:
                        camera_error = error
                    else:
                        camera_error.add_note(
                            f"additional rollout camera {name} disconnect failure: "
                            f"{type(error).__name__}: {error}"
                        )
            if camera_error is not None:
                remember("observation input unblock", camera_error)
        alive = join_and_probe()

    if alive:
        error = HardwareCleanupError(
            "episode worker(s) did not stop after input unblocking: "
            f"{', '.join(alive)}; dataset and robot ownership remain active"
        )
        for label, failure in failures:
            error.add_note(
                f"additional episode-worker {label} failure: {type(failure).__name__}: {failure}"
            )
        return False, error

    if escalated or failures:
        error = RuntimeError(
            "episode workers required forced input unblocking; ending this run "
            "after safe dataset and robot cleanup"
        )
        for label, failure in failures:
            error.add_note(
                f"additional episode-worker {label} failure: {type(failure).__name__}: {failure}"
            )
        return True, error
    return True, None


def _clear_episode_buffer_after_workers(
    dataset: Any,
    *,
    workers_stopped: bool,
) -> None:
    """Clear a rollout buffer only after capture-thread exit is proven."""
    if not workers_stopped:
        raise HardwareCleanupError(
            "refusing to clear the rollout buffer while an episode worker may still be writing it"
        )
    dataset.clear_episode_buffer()


def _cleanup_after_episode_workers(
    *,
    workers_stopped: bool,
    label: str,
    cleanup: Callable[[], None],
) -> BaseException | None:
    """Run one resource cleanup only when no episode worker can use it."""
    if not workers_stopped:
        _logger.error("skipping %s because episode-worker exit was not proved", label)
        return None
    try:
        cleanup()
    except BaseException as error:
        _logger.exception("%s failed", label)
        return error
    return None


def _ensemble_chunks(
    chunks: "list[tuple[int, Any]]",
    grid_min_ts: int,
    coeff: float,
    snap_indices: tuple[int, ...],
    blend_steps: int = 0,
) -> "tuple[Any, list[int]] | None":
    """Blend overlapping action chunks over a shared timestep grid (ACT Alg. 2).

    Each grid timestep ``ts >= grid_min_ts`` covered by at least one chunk
    gets ``ensembled[ts] = Σ wᵢ · chunkᵢ[ts] / Σ wᵢ`` with ``wᵢ =
    exp(-coeff · i)`` and ``i = 0`` the oldest chunk, times a per-timestep
    fade over the last ``blend_steps`` of each chunk's horizon (see the
    taper comment below). Dims listed in ``snap_indices`` (grippers +
    rotation vectors — see :func:`_snap_to_newest_indices`) bypass the
    average and take the newest contributing chunk's value verbatim. Pure
    function (no client state) so the aggregation math is unit-testable;
    the rebuild is one batched op over an ``(n_chunks, n_ts, action_dim)``
    grid, sub-ms even with ~20 chunks in flight.

    Args:
        chunks: ``(origin_timestep, packed_actions)`` per buffered chunk,
            sorted oldest-first, with ``packed_actions`` a
            ``(chunk_len, action_dim)`` tensor.
        grid_min_ts: First timestep to emit (the caller passes
            ``latest_action + 1``).
        coeff: Exponential recency-decay coefficient.
        snap_indices: Flat action dims that snap to the newest chunk.
        blend_steps: Ticks over which each chunk's ensemble weight fades to
            near-zero at the end of its prediction horizon (0 = off).

    Returns:
        ``(ensembled, contributed)`` where ``ensembled`` is an
        ``(n_ts, action_dim)`` tensor over the grid starting at
        ``grid_min_ts`` and ``contributed`` lists the grid offsets covered
        by at least one chunk — or ``None`` when no chunk reaches
        ``grid_min_ts``.
    """
    import torch

    grid_max_ts = max(origin + packed.shape[0] - 1 for origin, packed in chunks)
    if grid_min_ts > grid_max_ts:
        return None

    sample = chunks[0][1]
    n_chunks = len(chunks)
    n_ts = grid_max_ts - grid_min_ts + 1
    dtype = sample.dtype
    device = sample.device
    action_dim = sample.shape[1]

    # ``mask[ci, ts]`` is 1.0 where chunk ``ci`` covers ``ts`` (binary,
    # used for coverage and the snap newest-chunk one-hot).
    # ``taper[ci, ts]`` additionally fades each chunk's ensemble weight to
    # near-zero over the last ``blend_steps`` timesteps of its horizon:
    # without it, the timestep where the oldest chunk's coverage ends loses
    # a full contributor at once and the ensemble steps by ~1/n_chunks of
    # the inter-chunk spread — tens of mrad executed mid-queue, where the
    # install-time blend can't reach. With the fade, a chunk's influence is
    # already ~1/fade of its weight when it expires, and late-horizon ACT
    # predictions are the least accurate anyway.
    action_grid = torch.zeros((n_chunks, n_ts, action_dim), dtype=dtype, device=device)
    mask = torch.zeros((n_chunks, n_ts), dtype=dtype, device=device)
    taper = torch.zeros((n_chunks, n_ts), dtype=dtype, device=device)
    fade = max(1, blend_steps)
    for ci, (origin, packed) in enumerate(chunks):
        chunk_max = origin + packed.shape[0] - 1
        lo = max(origin, grid_min_ts)
        hi = min(chunk_max, grid_max_ts)
        if lo > hi:
            continue
        src_start = lo - origin
        src_stop = hi - origin + 1
        dst_start = lo - grid_min_ts
        dst_stop = hi - grid_min_ts + 1
        action_grid[ci, dst_start:dst_stop] = packed[src_start:src_stop]
        mask[ci, dst_start:dst_stop] = 1.0
        # Remaining horizon per covered ts: chunk_max - ts + 1 (>= 1), so
        # the fade never reaches exactly zero and a timestep covered by a
        # single chunk still averages to that chunk's value.
        remaining = torch.arange(
            chunk_max - lo + 1, chunk_max - hi, -1, dtype=dtype, device=device
        )
        taper[ci, dst_start:dst_stop] = (remaining / fade).clamp(max=1.0)

    chunk_weights = torch.exp(
        -coeff * torch.arange(n_chunks, dtype=dtype, device=device)
    )
    weighted_mask = chunk_weights.unsqueeze(1) * mask * taper  # (n_chunks, n_ts)
    norm = weighted_mask.sum(dim=0).clamp(min=1e-12)
    ensembled = (action_grid * weighted_mask.unsqueeze(-1)).sum(dim=0) / norm.unsqueeze(
        -1
    )  # (n_ts, action_dim)

    # Snap carve-out: overwrite the snap dims with the newest contributing
    # chunk's value via a reverse-cumsum one-hot (cheaper than ``torch.max``
    # on tiny CPU tensors).
    reverse_cumsum = mask.flip(0).cumsum(dim=0).flip(0)
    newest_mask = mask * (reverse_cumsum == 1).to(dtype)
    for sidx in snap_indices:
        ensembled[:, sidx] = (action_grid[:, :, sidx] * newest_mask).sum(dim=0)

    contributed = mask.any(dim=0).nonzero(as_tuple=False).flatten().tolist()
    return ensembled, contributed


# ----------------------------------------------------------------------
# AxolRobotClient: thin RobotClient subclass that reuses our connected robot
# ----------------------------------------------------------------------


def _build_axol_robot_client(
    *,
    config: Any,
    robot: "AxolRobot",
    publisher: ActionPublisher,
    aggregate_strategy: str = "temporal_ensemble",
    temporal_ensemble_coeff: float = 0.01,
    ensemble_blend_s: float = 0.2,
    align_fade_s: float = 1.0,
    exec_max_vel: float = VRTeleopConfig.teleop_max_vel,
    exec_max_accel: float = VRTeleopConfig.teleop_max_accel,
    policy_torque_threshold: float = 0.0,
    max_first_action_offset_rad: float = 0.0,
    custom_policy_url: str | None = None,
    plan_config: PlanRuntimeConfig | None = None,
) -> Any:
    """Construct an ``AxolRobotClient`` against an already-connected robot.

    Wrapped in a helper so the lerobot imports stay lazy.

    Args:
        config: Built ``RobotClientConfig``.
        robot: Connected ``AxolRobot`` instance, reused across episodes.
        publisher: Sink for executed actions, drained by the capture thread.
        aggregate_strategy: One of the ``--aggregate_fn`` choices.
        temporal_ensemble_coeff: Decay coefficient for temporal_ensemble.
        ensemble_blend_s: Ensemble horizon-fade duration (seconds); 0
            disables (see ``RunPolicyConfig.ensemble_blend_s``).
        align_fade_s: Chunk-alignment offset fade duration (seconds); 0
            disables (see ``RunPolicyConfig.align_fade_s``).
        exec_max_vel: Execution filter joint-velocity limit (rad/s); 0
            disables the filter (see ``RunPolicyConfig.exec_max_vel``).
        exec_max_accel: Execution filter joint-acceleration limit (rad/s²);
            0 disables the filter (see ``RunPolicyConfig.exec_max_accel``).
        policy_torque_threshold: Tracking contact watchdog threshold (Nm)
            checked on every executed action; a trip sets
            ``contact_tripped`` and shuts the episode down. ``<= 0``
            disables (the default; see
            ``RunPolicyConfig.policy_torque_threshold``).
        max_first_action_offset_rad: Start check for joint-space actions
            (rad): the episode's first action must keep every arm joint
            within this of the measured pose, or ``start_rejected`` is set
            and the episode shuts down before anything is sent. ``<= 0``
            disables (the default here; ``run-policy`` passes
            ``RunPolicyConfig.max_first_action_offset_rad``).
        custom_policy_url: When set, use the continuation-capable custom
            policy endpoint at this ``ws://`` URL instead of a LeRobot
            ``PolicyServer``. Local action shaping and the configured contact
            watchdog remain shared; chunk alignment and ensembling are bypassed.
        plan_config: Scheduling and observation settings for custom policies.
    """
    import threading as _threading
    from queue import Queue

    import grpc
    from lerobot.async_inference.helpers import (
        FPSTracker,
        TimedAction,
        TimedObservation,
        map_robot_keys_to_lerobot_features,
    )
    from lerobot.async_inference.robot_client import RobotClient
    from lerobot.transport import services_pb2, services_pb2_grpc
    from lerobot.transport.utils import grpc_channel_options, send_bytes_in_chunks

    from ..lerobot.action_schema import (
        ActionSchemaError,
        AxolRemotePolicyConfig,
        confirmed_schema_from_metadata,
        encode_axol_policy_setup,
        require_exact_action_schema,
    )
    from ..lerobot.inference_wire import (
        InferenceWireError,
        decode_timed_actions,
        encode_timed_observation,
    )

    class AxolRobotClient(RobotClient):  # type: ignore[misc, valid-type]
        """``RobotClient`` adapted to reuse a pre-connected ``AxolRobot``.

        Diverges from upstream in three places:

        - ``_aggregate_action_queues`` dispatches to a vectorized
          ``temporal_ensemble`` (ACT smoothing) when selected, otherwise
          falls through to the scalar blends. The final queue swap goes
          through ``_install_future_queue`` to avoid re-popping a
          just-executed timestep.
        - ``control_loop`` only pops actions; observation capture + send
          moves to ``observation_loop`` so the ~60-70 ms ZED read + gRPC
          send can't stall the 60 Hz action stream.
        - ``control_loop_action`` updates ``latest_action`` atomically
          with the queue pop (upstream updates it after ``send_action``,
          which leaves a re-pop race for the aggregator).

        Everything here is built on public ``RobotClient`` API (public
        instance attributes + public ``control_loop_observation`` /
        ``send_action`` / ``actions_available``) with one unavoidable
        exception: overriding ``_aggregate_action_queues``. LeRobot calls
        the aggregator by that private name inside the public
        ``receive_actions`` (robot_client.py), and its only public
        aggregation hook (``RobotClientConfig.aggregate_fn_name``) selects
        one of four *stateless, pairwise* blend functions — which cannot
        express our stateful, multi-chunk, recency-weighted
        ``temporal_ensemble``. Overriding the private method is therefore
        the minimal seam. ``__init__`` asserts the symbol still exists so a
        LeRobot bump that renames it fails loudly instead of silently
        disabling ensembling. (Upstreaming a public aggregator hook would
        remove this last dependency.)

        The constructor also skips ``make_robot_from_config`` / connect so
        re-recording doesn't pay the camera reconnect cost, publishes
        executed actions to ``ActionPublisher``, and ``stop()`` tears
        down only the gRPC channel (the robot is shared across episodes).
        No per-step post-filter is applied (training actions are already
        EMA + trapezoidal-filtered in ``collect_data``); the only smoothing
        added on top of the ensemble is chunk-boundary continuity: the
        execution-side ``TrapezoidalFilter`` (same class and constants as
        teleop, i.e. the exact command profile the training data went
        through) shapes every command sent to the arms, and the horizon
        fade in ``_temporal_ensemble_aggregate`` removes chunk-expiry
        steps in the ensembled signal itself.
        """

        def __init__(  # type: ignore[no-untyped-def]
            self,
            config,
            robot,
            publisher,
            aggregate_strategy,
            temporal_ensemble_coeff,
            ensemble_blend_s,
            align_fade_s,
            exec_max_vel,
            exec_max_accel,
            policy_torque_threshold,
            max_first_action_offset_rad=0.0,
        ):
            # We override the private RobotClient._aggregate_action_queues to
            # inject temporal_ensemble (no public hook can express it — see the
            # class docstring). If a LeRobot upgrade renames it, receive_actions
            # would call the new name and our override would silently never run,
            # disabling ensembling. Fail loudly at construction instead.
            if not hasattr(RobotClient, "_aggregate_action_queues"):
                raise RuntimeError(
                    "lerobot RobotClient no longer defines "
                    "'_aggregate_action_queues'; AxolRobotClient's "
                    "temporal_ensemble override needs review against the new "
                    "LeRobot version."
                )

            self.config = config
            self.robot = robot
            # Indices of the gripper entries in the flat action vector,
            # derived from the robot's action space so it tracks both the
            # joint layout (16-dim, grippers at 7/15) and the Cartesian
            # layout (14-dim, grippers at 6/13). Used by the exec filter's
            # arm/gripper split and the chunk-alignment gripper exemption.
            self._gripper_indices = tuple(
                i
                for i, key in enumerate(robot.action_features)
                if key.endswith("gripper.pos")
            )
            # Action dims that snap to the newest contributing chunk instead
            # of being recency-averaged: grippers (bang-bang grasps must not
            # be smeared) and Cartesian rotation-vector dims (rotvec
            # double-cover — averaging is only valid for nearby
            # representatives; see _snap_to_newest_indices for the full
            # rationale). Derived from the robot's action space so it tracks
            # both the joint and Cartesian layouts.
            self._snap_indices = _snap_to_newest_indices(list(robot.action_features))
            self._publisher = publisher
            self._aggregate_strategy = aggregate_strategy
            self._temporal_ensemble_coeff = float(temporal_ensemble_coeff)
            # Ticks over which each chunk's ensemble weight fades to near-zero
            # at the end of its prediction horizon (0 = off).
            self._blend_steps = max(0, round(float(ensemble_blend_s) * config.fps))
            # Ticks over which a chunk's arrival-time alignment offset fades
            # back to its absolute prediction (0 = alignment off).
            self._align_ticks = max(0, round(float(align_fade_s) * config.fps))
            # Execution-side command shaper: every popped action's arm-joint
            # entries pass through a TrapezoidalFilter (velocity + acceleration
            # limited target tracker — the same class and constants teleop runs
            # and the training data was recorded through), so the commands the
            # motors see are C1-smooth no matter how discontinuous the chunk
            # stream is. Grippers bypass it (bang-bang by design), and the
            # Cartesian action layout is excluded — its values are EE poses,
            # not joint radians, so rad/s limits don't apply here; the robot
            # applies the same shaping to the IK *output* instead (see
            # ``AxolRobot._cartesian_action_to_targets``), so Cartesian
            # policies get the identical guarantee post-IK.
            self._arm_indices = [
                i
                for i in range(len(robot.action_features))
                if i not in self._gripper_indices
            ]
            self._joint_actions = not getattr(
                robot,
                "cartesian_actions",
                getattr(robot.config, "observe_cartesian", False),
            )
            self._exec_filter = None
            if exec_max_vel > 0.0 and exec_max_accel > 0.0 and self._joint_actions:
                self._exec_filter = TrapezoidalFilter(
                    float(exec_max_vel),
                    float(exec_max_accel),
                    config.environment_dt,
                )
            # Start check (joint actions only): the measured pose captured at
            # episode reset, consumed by the first send. ``start_rejected``
            # records ``(joint, offset_rad)`` when the first action was too
            # far from it; the episode supervisor discards the attempt.
            self._max_first_action_offset = float(max_first_action_offset_rad)
            self._start_pose: np.ndarray | None = None
            self.start_rejected: "tuple[str, float] | None" = None
            # Full unfiltered target of the last popped action (numpy), kept
            # so starvation ticks can keep converging toward it.
            self._exec_last_target: Any | None = None
            # ``(origin, packed_actions, timestamp)`` per chunk, sorted
            # oldest-first. ``packed_actions`` is a (chunk_size, action_dim)
            # tensor so aggregation runs as one batched op.
            self._chunk_buffer: list[tuple[int, Any, float]] = []
            self._race_fix_warned: bool = False
            # Surfaces unhandled control-loop exceptions (typically CAN
            # faults) to the episode supervisor for an immediate teardown.
            self.fatal_error: BaseException | None = None
            # Tracking contact watchdog: checked after every executed action.
            # A trip records the offending joint here and signals shutdown so
            # the episode supervisor aborts the rollout and holds limp.
            self._contact_threshold = float(policy_torque_threshold)
            self._contact_watchdog = ContactWatchdog(self._contact_threshold)
            self.contact_tripped: "tuple[str, float] | None" = None

            lerobot_features = map_robot_keys_to_lerobot_features(self.robot)

            self.server_address = config.server_address
            self._expected_action_schema = tuple(robot.action_features)
            self._action_schema_confirmed = False
            self.policy_config = AxolRemotePolicyConfig(
                config.policy_type,
                config.pretrained_name_or_path,
                lerobot_features,
                config.actions_per_chunk,
                config.policy_device,
                action_schema=self._expected_action_schema,
            )

            self.logger = RobotClient.logger
            self._open_transport()

            self.shutdown_event = _threading.Event()
            self.latest_action_lock = _threading.Lock()
            self.latest_action = -1
            self.action_chunk_size = -1
            self.action_queue = Queue()
            self.action_queue_lock = _threading.Lock()
            self.action_queue_size = []
            # Receiver + control + observation threads sync at episode start.
            self.start_barrier = _threading.Barrier(3)
            self.fps_tracker = FPSTracker(target_fps=self.config.fps)
            self.must_go = _threading.Event()
            self.must_go.set()

        def _open_transport(self) -> None:
            """Create the gRPC channel to the LeRobot ``PolicyServer``."""
            self.channel = grpc.insecure_channel(
                self.server_address,
                grpc_channel_options(
                    initial_backoff=f"{self.config.environment_dt:.4f}s"
                ),
            )
            self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)
            self.logger.info(
                f"AxolRobotClient connecting to server at {self.server_address}"
            )

        def _reset_server(self) -> None:
            """Clear the server's per-episode state (see ``reset_episode_state``)."""
            self.stub.Ready(services_pb2.Empty())

        def start(self) -> bool:  # type: ignore[override]
            """Load the policy and prove its ordered action schema.

            LeRobot's setup response is otherwise an empty protobuf, so a
            same-width joint/Cartesian mismatch survives until tensors are
            mapped positionally to motors.  Axol's patched server returns the
            independently resolved checkpoint schema as versioned gRPC
            metadata; no robot connection or receiver thread starts unless it
            exactly equals this client's ordered ``robot.action_features``.
            """
            try:
                started = time.perf_counter()
                self.stub.Ready(services_pb2.Empty())
                self.logger.debug(
                    "Connected to policy server in %.4fs",
                    time.perf_counter() - started,
                )

                setup = services_pb2.PolicySetup(
                    data=encode_axol_policy_setup(self.policy_config)
                )
                self.logger.info(
                    "Sending policy instructions and expected action schema to server"
                )
                _, call = self.stub.SendPolicyInstructions.with_call(setup)
                confirmed = confirmed_schema_from_metadata(call.initial_metadata())
                require_exact_action_schema(
                    confirmed,
                    self._expected_action_schema,
                    policy_label="Policy server",
                )
                self._action_schema_confirmed = True
                self.shutdown_event.clear()
                self.logger.info(
                    "Policy action schema confirmed (%d ordered dimensions).",
                    len(confirmed),
                )
                return True
            except ActionSchemaError:
                self._action_schema_confirmed = False
                raise
            except grpc.RpcError as exc:
                self._action_schema_confirmed = False
                if exc.code() == grpc.StatusCode.FAILED_PRECONDITION:
                    raise ActionSchemaError(
                        f"Policy server rejected the action-schema handshake: {exc.details()}"
                    ) from exc
                self.logger.error("Failed to connect to policy server: %s", exc)
                return False

        def send_observation(self, obs: TimedObservation) -> bool:  # type: ignore[override]
            """Send a bounded numeric/image frame; never pickle robot data."""
            if not self.running or not self._action_schema_confirmed:
                raise ActionSchemaError(
                    "Refusing to send observations before the safe policy handshake."
                )
            try:
                payload = encode_timed_observation(
                    obs, self.policy_config.lerobot_features
                )
                chunks = send_bytes_in_chunks(
                    payload,
                    services_pb2.Observation,
                    log_prefix="[CLIENT] Safe observation",
                    silent=True,
                )
                self.stub.SendObservations(chunks)
                return True
            except InferenceWireError as exc:
                self.fatal_error = exc
                self.shutdown_event.set()
                raise
            except grpc.RpcError as exc:
                self.logger.error(
                    "Safe observation send failed at step %s: %s",
                    obs.get_timestep(),
                    exc,
                )
                if exc.code() in {
                    grpc.StatusCode.FAILED_PRECONDITION,
                    grpc.StatusCode.INVALID_ARGUMENT,
                    grpc.StatusCode.DATA_LOSS,
                    grpc.StatusCode.RESOURCE_EXHAUSTED,
                    grpc.StatusCode.INTERNAL,
                }:
                    error = InferenceWireError(
                        f"Policy server rejected the safe observation protocol: {exc.details()}"
                    )
                    self.fatal_error = error
                    self.shutdown_event.set()
                return False
            except Exception as exc:  # noqa: BLE001
                self.logger.error(
                    "Safe observation encoding/sending failed locally: %s", exc
                )
                self.fatal_error = exc
                self.shutdown_event.set()
                raise

        def _accept_action_payload(
            self,
            payload: bytes,
            *,
            verbose: bool = False,
            receive_time: float | None = None,
        ) -> None:
            """Validate and install one safe action response (testable seam)."""
            self._install_timed_actions(
                decode_timed_actions(payload, self._expected_action_schema),
                verbose=verbose,
                receive_time=receive_time,
            )

        def _install_timed_actions(
            self,
            timed_actions: list[TimedAction],
            *,
            verbose: bool = False,
            receive_time: float | None = None,
        ) -> None:
            """Aggregate one validated chunk into the action queue."""
            client_device = self.config.client_device
            if client_device != "cpu":
                for timed_action in timed_actions:
                    timed_action.action = timed_action.get_action().to(client_device)

            self.action_chunk_size = max(self.action_chunk_size, len(timed_actions))
            if verbose:
                receive_time = receive_time if receive_time is not None else time.time()
                with self.latest_action_lock:
                    latest_action = self.latest_action
                old_size, old_timesteps = self._inspect_action_queue()
                if not old_timesteps:
                    old_timesteps = [latest_action]
                incoming_timesteps = [action.get_timestep() for action in timed_actions]
                latency_ms = (receive_time - timed_actions[0].get_timestamp()) * 1000
                self.logger.info(
                    "Received safe actions %d:%d | latest=%d | latency=%.2fms",
                    incoming_timesteps[0],
                    incoming_timesteps[-1],
                    latest_action,
                    latency_ms,
                )

            started = time.perf_counter()
            self._aggregate_action_queues(timed_actions, self.config.aggregate_fn)
            if verbose:
                new_size, new_timesteps = self._inspect_action_queue()
                self.logger.debug(
                    "Safe action queue update %.3fms | before=%d %s | after=%d %s",
                    (time.perf_counter() - started) * 1000,
                    old_size,
                    old_timesteps,
                    new_size,
                    new_timesteps,
                )
            self.must_go.set()

        def receive_actions(self, verbose: bool = False) -> None:  # type: ignore[override]
            """Receive only bounded numeric action frames; malformed is fatal."""
            if not self._action_schema_confirmed:
                error = ActionSchemaError(
                    "Refusing to receive policy actions before exact action-schema confirmation."
                )
                self.fatal_error = error
                self.shutdown_event.set()
                return
            self.start_barrier.wait()
            self.logger.info("Safe action receiver starting")
            while self.running:
                try:
                    response = self.stub.GetActions(services_pb2.Empty())
                    if not response.data:
                        continue
                    self._accept_action_payload(
                        response.data,
                        verbose=verbose,
                        receive_time=time.time(),
                    )
                except InferenceWireError as exc:
                    self.logger.error(
                        "Rejected malformed policy action payload: %s; shutting down",
                        exc,
                    )
                    self.fatal_error = exc
                    self.shutdown_event.set()
                    return
                except grpc.RpcError as exc:
                    self.logger.error("Error receiving safe actions: %s", exc)
                    if exc.code() in {
                        grpc.StatusCode.FAILED_PRECONDITION,
                        grpc.StatusCode.INVALID_ARGUMENT,
                        grpc.StatusCode.DATA_LOSS,
                        grpc.StatusCode.RESOURCE_EXHAUSTED,
                        grpc.StatusCode.INTERNAL,
                    }:
                        error = InferenceWireError(
                            f"Policy server rejected the safe action protocol: {exc.details()}"
                        )
                        self.fatal_error = error
                        self.shutdown_event.set()
                        return
                except Exception as exc:  # noqa: BLE001
                    self.logger.error(
                        "Safe action receiver failed locally: %s; shutting down", exc
                    )
                    self.fatal_error = exc
                    self.shutdown_event.set()
                    return

        def reset_episode_state(self) -> None:
            """Reset client queues/flags AND the server's per-episode state.

            Observation timesteps restart at 0 every episode, but the
            ``PolicyServer`` keeps its ``_predicted_timesteps`` set (and
            observation queue) across episodes. Without a server-side reset,
            ``_obs_sanity_checks`` silently drops every later-episode
            observation whose timestep collided with episode 1, and the run
            executes one chunk then freezes. Re-issuing the ``Ready`` RPC —
            exactly the server-reset part of the ``start()`` handshake — fixes
            that: its handler runs ``PolicyServer._reset_server()``, which
            clears the predicted-timestep set and observation queue and
            nothing else. The policy/processors are loaded only by
            ``SendPolicyInstructions``, which ``start()`` sends once per run,
            so ``Ready`` is safe to re-send mid-connection. (The server's
            ``last_processed_obs`` is left in place, but the first observation
            of an episode is must-go and bypasses the similarity check.)
            """
            self._reset_server()
            if getattr(self.robot, "cartesian_actions", False):
                self.robot.reset_cartesian_seed()
            with self.action_queue_lock:
                self.action_queue = Queue()
                self.action_queue_size = []
                self._chunk_buffer = []
            with self.latest_action_lock:
                self.latest_action = -1
            # Seed the filter at the arm's measured pose. Unseeded, it passes
            # its first target through and takes it as the arm's position: a
            # policy whose first target is far from the arm then went out as
            # one step (dropped by max_step_rad), and the filter went on
            # tracking a trajectory the arm never followed until a later
            # target slipped under the limit as a single jump.
            self._start_pose = None
            self.start_rejected = None
            if self._joint_actions:
                left, right = self.robot.positions
                self._start_pose = _measured_joint_action(
                    self._expected_action_schema, left, right
                )
                if self._exec_filter is not None:
                    self._exec_filter.reset(seed=self._start_pose[self._arm_indices])
            self._exec_last_target = None
            self.action_chunk_size = -1
            self.must_go.set()
            self.fps_tracker.reset()
            self.shutdown_event.clear()
            self.start_barrier = _threading.Barrier(3)
            self._race_fix_warned = False
            self.fatal_error = None
            self._contact_watchdog = ContactWatchdog(self._contact_threshold)
            self.contact_tripped = None
            if self._publisher is not None:
                self._publisher.reset()

        def _install_future_queue(self, future_queue) -> None:  # type: ignore[no-untyped-def]
            """Swap in ``future_queue``, dropping already-executed timesteps.

            The control thread can pop further actions between the
            aggregator reading ``latest_action`` and the queue swap. Holding
            ``action_queue_lock`` while re-filtering against the live
            ``latest_action`` prevents the post-swap queue from walking
            ``latest_action`` backwards and snapping the arm.

            Discontinuities in the installed queue (chunk-boundary re-anchor
            snaps) are tolerated here: the execution-side TrapezoidalFilter
            in ``control_loop_action`` shapes whatever is popped before it
            reaches the motors.

            Args:
                future_queue: Newly aggregated action queue to install.
            """
            with self.action_queue_lock:
                with self.latest_action_lock:
                    live_latest = self.latest_action
                filtered = Queue()
                dropped = 0
                while not future_queue.empty():
                    ta = future_queue.get_nowait()
                    if ta.get_timestep() > live_latest:
                        filtered.put(ta)
                    else:
                        dropped += 1
                self.action_queue = filtered
            if dropped and not self._race_fix_warned:
                self._race_fix_warned = True
                _logger.warning(
                    "Aggregator race fix engaged: %d timestep(s) popped "
                    "during aggregation were filtered out of the new "
                    "queue (informational; fix handled it).",
                    dropped,
                )

        def _temporal_ensemble_aggregate(self, incoming_actions):  # type: ignore[no-untyped-def]
            """Aggregate buffered chunks with ACT Algorithm 2.

            Maintains the chunk buffer (append the incoming chunk, drop
            fully-executed ones) and delegates the blend to the pure
            :func:`_ensemble_chunks`: every future timestep
            ``ts > latest_action`` gets a recency-weighted average — times a
            per-timestep fade over the last ``_blend_steps`` of each chunk's
            horizon (see the taper comment there) — except the
            ``_snap_indices`` dims (grippers + rotation vectors), which snap
            to the newest contributing chunk's value. Incoming chunks are
            already aligned to the executing trajectory by
            ``_align_incoming_chunk`` before they reach this method.

            Args:
                incoming_actions: Latest action chunk from the policy
                    server. Empty input is a no-op.
            """
            import torch
            from lerobot.async_inference.helpers import TimedAction

            if not incoming_actions:
                return

            # Pack into a tensor sorted by ascending timestep. Upstream
            # always emits contiguous chunks via ``_time_action_chunk``;
            # fail loudly if that invariant is violated.
            sorted_incoming = sorted(incoming_actions, key=lambda a: a.get_timestep())
            new_origin = sorted_incoming[0].get_timestep()
            chunk_size = len(sorted_incoming)
            sample = sorted_incoming[0].get_action()
            new_packed = torch.empty(
                (chunk_size, sample.shape[0]),
                dtype=sample.dtype,
                device=sample.device,
            )
            for offset, ta in enumerate(sorted_incoming):
                if ta.get_timestep() != new_origin + offset:
                    raise RuntimeError(
                        "temporal_ensemble: incoming chunk timesteps are "
                        f"non-contiguous (expected {new_origin + offset}, "
                        f"got {ta.get_timestep()} at offset {offset})"
                    )
                new_packed[offset] = ta.get_action()
            new_timestamp = sorted_incoming[0].get_timestamp()

            with self.latest_action_lock:
                latest_action = self.latest_action

            self._chunk_buffer.append((new_origin, new_packed, new_timestamp))
            self._chunk_buffer.sort(key=lambda entry: entry[0])

            # Drop chunks whose entire range has already been executed.
            self._chunk_buffer = [
                entry
                for entry in self._chunk_buffer
                if entry[0] + entry[1].shape[0] - 1 > latest_action
            ]
            n_chunks = len(self._chunk_buffer)
            if n_chunks == 0:
                self._install_future_queue(Queue())
                return

            # Grid: every future timestep covered by ≥1 buffered chunk.
            grid_min_ts = latest_action + 1
            result = _ensemble_chunks(
                [(origin, packed) for origin, packed, _ in self._chunk_buffer],
                grid_min_ts=grid_min_ts,
                coeff=self._temporal_ensemble_coeff,
                snap_indices=self._snap_indices,
                blend_steps=self._blend_steps,
            )
            if result is None:
                self._install_future_queue(Queue())
                return
            ensembled, contributed_indices = result

            # The chunk-boundary continuity blend runs in
            # ``_install_future_queue`` (inside the queue lock), so the ramp is
            # applied to exactly the entries that survive the pop-race filter.
            future_queue = Queue()
            for ti in contributed_indices:
                future_queue.put(
                    TimedAction(
                        timestamp=new_timestamp,
                        timestep=grid_min_ts + ti,
                        action=ensembled[ti].clone(),
                    )
                )
            self._install_future_queue(future_queue)

        def _align_incoming_chunk(self, incoming_actions) -> None:  # type: ignore[no-untyped-def]
            """Align an incoming chunk to the currently executing trajectory.

            A chunk is predicted from an observation taken one inference
            round-trip before it lands, of an arm that physically lags its
            command — so at arrival it systematically disagrees with the
            trajectory being executed by roughly the tracking error, and
            installing it unmodified yanks the target backward by that offset
            (a 5-6 Hz sawtooth measured on the CAN bus; with the execution
            filter it survives as a bounded-acceleration wobble the arm still
            tracks). Cancel the disagreement at the source: measure the
            chunk's instantaneous offset from the executing trajectory at the
            next-to-execute timestep once, at arrival, and add it to the
            chunk's values in place — faded out linearly over
            ``_align_ticks`` so the command still converges to the policy's
            absolute intent. Corrections live in the chunk's *shape* and pass
            through unfaded; only the stale-state DC disagreement is
            smoothed. The offset magnitude scales with inference latency, so
            a slow platform cancels a proportionally bigger step — smoothness
            stays independent of the inference hardware.

            Runs at the aggregation dispatch so every strategy benefits
            (``temporal_ensemble`` and the upstream scalar blends alike), and
            it aligns only linear dimensions: grippers (bang-bang by design)
            and Cartesian rotation vectors (non-unique axis-angle
            representation) are exempt through ``_snap_indices``.

            Args:
                incoming_actions: Chunk from the policy server; mutated in
                    place (tensors are owned by the receive path).
            """
            if self._align_ticks <= 0 or not incoming_actions:
                return
            last_target = self._exec_last_target
            if last_target is None:
                return
            with self.latest_action_lock:
                latest_action = self.latest_action
            _align_action_chunk(
                incoming_actions,
                last_target=last_target,
                latest_action=latest_action,
                align_ticks=self._align_ticks,
                exempt_indices=self._snap_indices,
            )

        def _aggregate_action_queues(self, incoming_actions, aggregate_fn=None):  # type: ignore[no-untyped-def]
            """Align the chunk, then dispatch to the configured aggregation."""
            self._align_incoming_chunk(incoming_actions)
            if self._aggregate_strategy == "temporal_ensemble":
                return self._temporal_ensemble_aggregate(incoming_actions)
            return super()._aggregate_action_queues(incoming_actions, aggregate_fn)

        def _shape_and_send(self, target_vec):  # type: ignore[no-untyped-def]
            """Run ``target_vec`` through the execution filter and send it.

            The arm-joint entries track the target under teleop's velocity +
            acceleration limits; grippers pass through raw. With the filter
            disabled the target is sent as-is.

            Args:
                target_vec: Full action vector (numpy, robot action order).

            The episode's first joint-space send is also the start check: if
            it puts any arm joint more than ``max_first_action_offset_rad``
            from the pose measured at reset, nothing is sent, now or for the
            rest of the episode, and ``start_rejected`` is set.

            Returns:
                The dict returned by ``robot.send_action``, or ``None`` when
                the start check rejected the episode.
            """
            if not self._action_schema_confirmed:
                raise ActionSchemaError(
                    "Refusing to send a policy action before exact action-schema confirmation."
                )
            if np.shape(target_vec) != (len(self._expected_action_schema),):
                raise ActionSchemaError(
                    "Policy server returned an action with shape "
                    f"{np.shape(target_vec)}, expected exactly "
                    f"({len(self._expected_action_schema)},) for the confirmed "
                    "ordered action schema."
                )
            if self.start_rejected is not None:
                return None
            if self._start_pose is not None:
                start_pose, self._start_pose = self._start_pose, None
                if self._max_first_action_offset > 0.0:
                    joint, offset = _first_action_offset(
                        target_vec,
                        start_pose,
                        self._arm_indices,
                        self._expected_action_schema,
                    )
                    if offset > self._max_first_action_offset:
                        _logger.warning(
                            "Policy's first action puts %s %.3f rad from the "
                            "measured pose (limit %.3f rad); nothing was sent "
                            "and the episode is discarded. A policy that starts "
                            "away from the arm is usually seeing inputs it was "
                            "not trained on: check the scene matches the "
                            "demonstrations, and the checkpoint's state "
                            "normalization for channels that never varied.",
                            joint,
                            offset,
                            self._max_first_action_offset,
                        )
                        self.start_rejected = (joint, offset)
                        self.shutdown_event.set()
                        return None
            out = target_vec
            if self._exec_filter is not None:
                shaped = self._exec_filter.update(target_vec[self._arm_indices])
                out = target_vec.copy()
                out[self._arm_indices] = shaped
            # Inlined from upstream RobotClient._action_tensor_to_action_dict
            # so we depend only on the public ``robot.action_features`` rather
            # than a private LeRobot method. Maps the flat action vector to a
            # {motor_name: float} dict by position.
            action = {
                key: float(out[i]) for i, key in enumerate(self.robot.action_features)
            }
            performed = self.robot.send_action(action)
            if self._publisher is not None and performed is not None:
                recorded = performed
                if any(key not in recorded for key in self.robot.action_features):
                    # Mink returns the joint commands actually dispatched. A
                    # Cartesian dataset needs their FK poses, not the original
                    # policy targets (which IK may not have reached).
                    recorded = self.robot.action_to_dataset(performed)
                self._publisher.publish(recorded)
            # Tracking contact watchdog: a torque residual sustained above
            # the threshold means the policy is pushing/pulling on something
            # beyond legitimate task contact — abort the episode so the
            # supervisor can hold the arms limp instead of grinding on.
            if self.contact_tripped is None:
                tripped = self._contact_watchdog.update(self.robot.torque_residuals())
                if tripped is not None:
                    joint, residual = tripped
                    _logger.warning(
                        "policy contact: %s torque residual %.1f exceeds "
                        "%.1f — stopping the episode",
                        joint,
                        residual,
                        self._contact_threshold,
                    )
                    self.contact_tripped = tripped
                    self.shutdown_event.set()
            return performed

        def control_loop_action(self, verbose: bool = False):  # type: ignore[no-untyped-def]
            """Pop the next action, advance ``latest_action``, send to robot.

            ``latest_action`` is updated inside the queue lock so the
            aggregator can never see a stale value and re-insert a
            just-popped timestep — a race that fires ~0.8/s at 60 Hz with
            upstream's pop-then-update ordering.
            """
            with self.action_queue_lock:
                self.action_queue_size.append(self.action_queue.qsize())
                timed_action = self.action_queue.get_nowait()
                with self.latest_action_lock:
                    self.latest_action = timed_action.get_timestep()
                qs_after = self.action_queue.qsize()

            target_vec = timed_action.get_action().numpy().astype(np.float32)
            self._exec_last_target = target_vec
            performed = self._shape_and_send(target_vec)

            if verbose:
                self.logger.debug(
                    f"Ts={timed_action.get_timestamp()} | "
                    f"Action #{timed_action.get_timestep()} performed | "
                    f"Queue size: {qs_after}"
                )
            return performed

        def control_loop(self, task, verbose: bool = False):  # type: ignore[no-untyped-def,override]
            """Action-only control loop; obs send is on ``observation_loop``.

            Upstream interleaves microsecond action pops with the 60-70 ms
            obs send on one thread, collapsing 60 Hz down to ~27 Hz on
            Axol. Decoupling restores the target rate. Unhandled
            exceptions (typically CAN faults from ``send_action``) are
            captured in ``self.fatal_error`` and trigger shutdown.
            """
            self.start_barrier.wait()
            self.logger.info("Action-only control loop starting (obs send decoupled)")
            try:
                while self.running:
                    control_loop_start = time.perf_counter()
                    if self.actions_available():
                        self.control_loop_action(verbose)
                    elif (
                        self._exec_filter is not None
                        and self._exec_last_target is not None
                        and self._exec_filter.position is not None
                        and not np.array_equal(
                            self._exec_filter.position,
                            self._exec_last_target[self._arm_indices],
                        )
                    ):
                        # Queue starvation (slow inference platform or a lost
                        # chunk): keep ticking the filter toward the last
                        # target so the arm decelerates smoothly to a hold
                        # instead of freezing mid-velocity, and ramps back out
                        # when the late chunk lands. Once converged this stops
                        # sending (the impedance controller holds position).
                        self._shape_and_send(self._exec_last_target)
                    elapsed = time.perf_counter() - control_loop_start
                    time.sleep(max(0.0, self.config.environment_dt - elapsed))
            except Exception as exc:  # noqa: BLE001
                self.logger.error(
                    f"Control loop hit an unhandled exception ({exc!r}); "
                    "signalling shutdown so the episode tears down."
                )
                self.fatal_error = exc
                self.shutdown_event.set()

        def observation_loop(self, task, verbose: bool = False):  # type: ignore[no-untyped-def]
            """Dedicated thread: capture and send paced observations.

            Upstream fires an observation whenever the queue is below
            ``chunk_size_threshold`` — but chunks are consumed from the
            moment they land, so with chunking latency the queue almost
            never sits above the threshold and the loop free-runs: every
              camera-capture interval it ships another multi-MB serialized
            observation whose serialization competes with the 60 Hz
            control thread for the GIL, and the server dedups most of
            them by timestep anyway. Two extra gates restore the
            intended cadence:

            - progress gate: skip while ``latest_action`` hasn't
              advanced since the last send — a re-send would carry the
              same timestep the server already predicted (this alone
              removes the episode-start burst while the first chunk is
              still being inferred);
            - pace gate: at most one send per drained-threshold's worth
              of executed actions
              (``(1 - chunk_size_threshold) × actions_per_chunk`` ticks).

            A stale-send timeout overrides the progress gate so a lost
            observation or chunk can't deadlock the episode.
            """
            self.start_barrier.wait()
            self.logger.info("Observation loop thread starting (paced)")
            min_interval = (
                (1.0 - self.config.chunk_size_threshold)
                * self.config.actions_per_chunk
                * self.config.environment_dt
            )
            resend_timeout = max(1.0, 2.0 * min_interval)
            last_sent_step = -1
            last_send_time = float("-inf")
            while self.running:
                try:
                    # Inlined from upstream RobotClient._ready_to_send_observation
                    # so we read only public state (``action_queue``,
                    # ``action_chunk_size``) and the public
                    # ``config.chunk_size_threshold`` instead of the private
                    # method/attribute. Send once the queue drains to threshold.
                    with self.action_queue_lock:
                        queue_fraction = (
                            self.action_queue.qsize() / self.action_chunk_size
                        )
                    with self.latest_action_lock:
                        # Match the timestep the observation would carry
                        # (control_loop_observation clamps the same way).
                        current_step = max(self.latest_action, 0)
                    now = time.perf_counter()
                    stale = (now - last_send_time) >= resend_timeout
                    if (
                        queue_fraction <= self.config.chunk_size_threshold
                        and (now - last_send_time) >= min_interval
                        and (current_step != last_sent_step or stale)
                    ):
                        self.control_loop_observation(task, verbose)
                        last_sent_step = current_step
                        last_send_time = time.perf_counter()
                    else:
                        time.sleep(self.config.environment_dt)
                except Exception as exc:  # noqa: BLE001
                    self.logger.error(f"Observation loop error: {exc!r}; continuing")
                    time.sleep(self.config.environment_dt)

        def stop(self) -> None:  # type: ignore[override]
            """Tear down the gRPC channel; the shared robot stays connected."""
            self.shutdown_event.set()
            self._action_schema_confirmed = False
            try:
                self.channel.close()
            except Exception:  # noqa: BLE001
                pass
            self.logger.debug("AxolRobotClient channel closed (robot left connected)")

    class AxolPlanPolicyClient(AxolRobotClient):
        """Custom policy interface (v2) transport and dispatcher.

        Model semantics stay on the server.

        The observation worker captures a coherent sensor/continuation request;
        the receiver owns the single network round trip; the control worker
        dispatches an unchanged row on an absolute periodic clock. Only local
        scheduler bookkeeping is protected by ``_plan_ready``. Neither image
        work, a network call nor a hardware send holds that lock.
        """

        def _open_transport(self) -> None:
            from ..policy.plan_client import PlanPolicyClient
            from ..policy.plan_scheduler import PlanScheduler

            self._plan_config = plan_config or PlanRuntimeConfig()
            self._scheduler = PlanScheduler(
                fps=self.config.fps,
                horizon=self.config.actions_per_chunk,
                width=len(self._expected_action_schema),
                config=self._plan_config,
            )
            self._policy_client = PlanPolicyClient(
                custom_policy_url,
                reply_timeout=self._plan_config.reply_timeout_s,
            )
            self._plan_ready = _threading.Condition(_threading.RLock())
            self._plan_slot = None
            self._network_busy = False
            self._episode = 0
            self._plan_last_target = None
            # (scheduler generation, published-plan row successfully sent).
            # A new accepted plan need not have dispatched any of its rows.
            self._plan_last_dispatched = None
            self._wire_generation = None

        def start(self) -> bool:
            from ..lerobot.inference_wire import _observation_layout
            from ..policy import CameraSpec
            from ..policy.plan_protocol import PlanSpec

            state_names, cameras = _observation_layout(
                self.policy_config.lerobot_features
            )
            self._state_names = state_names
            self._camera_names = tuple(name for name, _ in cameras)
            cfg = self._plan_config
            prepared_cameras = tuple(
                CameraSpec(
                    name,
                    (
                        (cfg.output_height, cfg.output_width, 3)
                        if cfg.output_width
                        else shape
                    ),
                )
                for name, shape in cameras
            )
            spec = PlanSpec(
                state_names=state_names,
                action_names=self._expected_action_schema,
                cameras=prepared_cameras,
                fps=self.config.fps,
                actions_per_chunk=self.config.actions_per_chunk,
                request_interval=cfg.request_interval,
                max_adoption_offset_steps=cfg.max_adoption_offset_steps,
                dispatch_feedback=True,
            )
            self._policy_client.reply_timeout = CUSTOM_POLICY_SETUP_TIMEOUT_S
            try:
                accepted = self._policy_client.connect(spec)
            finally:
                self._policy_client.reply_timeout = cfg.reply_timeout_s
            if accepted != spec:
                raise ValueError(
                    "custom policy endpoint did not accept the exact execution specification"
                )
            self._action_schema_confirmed = True
            self.shutdown_event.clear()
            self.logger.info(
                "Custom policy interface (v2) ready: %d Hz, horizon=%d, interval=%d, late=%s; "
                "lossless compressed images; on-arrival replacement without blending",
                spec.fps,
                spec.actions_per_chunk,
                cfg.request_interval,
                cfg.late_policy,
            )
            return True

        def _reset_server(self) -> None:
            # _run proves the old episode workers exited before calling this.
            with self._plan_ready:
                if self._network_busy:
                    raise RuntimeError(
                        "cannot reset while plan inference is still running"
                    )
                self._scheduler.reset()
                self._plan_slot = None
                self._plan_last_target = None
                self._plan_last_dispatched = None
                self._episode += 1
            self._policy_client.reset(self._episode)
            self._wire_generation = self._scheduler.generation

        def reset_episode_state(self) -> None:
            super().reset_episode_state()
            # Seed the first-step safety check from measured FK, not the first
            # policy target. Subsequent checks use the actual dispatched target.
            if getattr(self.robot, "cartesian_actions", False):
                left, right = self.robot.positions
                measured = self.robot._joints_to_cartesian(left, right)
                self._plan_last_target = np.array(
                    [measured[name] for name in self._expected_action_schema],
                    dtype=np.float32,
                )

        def _plan_fail(self, exc: BaseException) -> None:
            if self.running:
                self.fatal_error = exc
                self.logger.error("Custom policy interface failed: %s", exc)
            self.shutdown_event.set()
            with self._plan_ready:
                self._scheduler.invalidate()
                self._plan_slot = None
                self._plan_last_dispatched = None
                self._plan_ready.notify_all()

        def _capture_plan_observation(self, startup_deadline_ns: int | None):
            """Wait for sensor publication after startup stalls, before any plan.

            Only initial acquisition retries timing/availability failures. Once
            a valid observation has been acquired, the normal fatal timing
            checks apply. Timestamps and freshness limits are never changed.
            """
            from ..lerobot.robot.robot_axol import PolicyObservationNotReady
            from ..policy.plan_scheduler import SensorTimingError, validate_sensor_times

            started_ns = time.perf_counter_ns()
            last_error = None
            while self.running:
                try:
                    raw, state_ns, camera_ns = (
                        self.robot.get_observation_with_sensor_timestamps()
                    )
                    now_ns = time.perf_counter_ns()
                    if set(camera_ns) != set(self._camera_names):
                        raise ValueError(
                            "camera timestamps do not match negotiated cameras"
                        )
                    validate_sensor_times(
                        state_ns, camera_ns, now_ns, self._plan_config
                    )
                except (PolicyObservationNotReady, SensorTimingError) as exc:
                    if startup_deadline_ns is None or (
                        isinstance(exc, SensorTimingError) and not exc.retriable
                    ):
                        raise
                    remaining_s = (startup_deadline_ns - time.perf_counter_ns()) / 1e9
                    if remaining_s <= 0:
                        raise TimeoutError(
                            "Timed out waiting for a fresh initial policy observation "
                            f"after {self._plan_config.startup_observation_timeout_s:g}s: "
                            f"{exc}"
                        ) from exc
                    if last_error is None:
                        self.logger.warning(
                            "Waiting for fresh initial policy observation: %s", exc
                        )
                    last_error = exc
                    self.shutdown_event.wait(min(0.01, remaining_s))
                    continue
                if not self.running:
                    return None
                if startup_deadline_ns is not None:
                    if now_ns > startup_deadline_ns:
                        raise TimeoutError(
                            "Initial policy observation capture exceeded the "
                            f"{self._plan_config.startup_observation_timeout_s:g}s "
                            "startup deadline"
                        )
                    self.logger.info(
                        "Initial policy observation ready after %.1f ms: "
                        "state age=%.1f ms; camera ages=%s ms",
                        (now_ns - started_ns) / 1e6,
                        (now_ns - state_ns) / 1e6,
                        {
                            name: round((now_ns - stamp) / 1e6, 1)
                            for name, stamp in camera_ns.items()
                        },
                    )
                return raw, state_ns, camera_ns, now_ns
            return None

        def observation_loop(self, task, verbose: bool = False) -> None:
            from ..policy.plan_protocol import Continuation, PlanObservation
            from ..policy.plan_scheduler import (
                prepare_plan_images,
            )

            try:
                self.start_barrier.wait()
                startup_deadline_ns = time.perf_counter_ns() + round(
                    self._plan_config.startup_observation_timeout_s * 1e9
                )
                while self.running:
                    with self._plan_ready:
                        if (
                            self._network_busy
                            or self._plan_slot is not None
                            or not self._scheduler.request_due
                        ):
                            self._plan_ready.wait(timeout=self.config.environment_dt)
                            continue
                        generation = self._scheduler.generation
                    captured = self._capture_plan_observation(startup_deadline_ns)
                    if captured is None:
                        return
                    raw, state_ns, camera_ns, now_ns = captured
                    startup_deadline_ns = None
                    with self._plan_ready:
                        if (
                            not self.running
                            or generation != self._scheduler.generation
                            or not self._scheduler.request_due
                        ):
                            continue
                        pending = self._scheduler.begin_request(now_ns)
                        dispatched = self._plan_last_dispatched
                        last_dispatched = (
                            dispatched[1]
                            if dispatched is not None and dispatched[0] == generation
                            else None
                        )
                        delay = (
                            self._scheduler.delay_steps
                            if self._plan_config.advertise_delay
                            else None
                        )
                    # Row origin, continuation and dispatch feedback are frozen; time
                    # spent preparing/encoding images consumes this request's
                    # original budget. Never replace only its observation.
                    images = prepare_plan_images(
                        {name: raw[name] for name in self._camera_names},
                        self._plan_config,
                    )
                    observation = PlanObservation(
                        request_id=pending.request_id,
                        state=np.asarray(
                            [raw[name] for name in self._state_names], dtype=np.float32
                        ),
                        images=images,
                        state_sample_time_ns=state_ns,
                        image_capture_time_ns=camera_ns,
                        continuation=(
                            None
                            if pending.prediction_id is None
                            else Continuation(
                                pending.prediction_id,
                                pending.from_row,
                            )
                        ),
                        delay_steps=delay,
                        last_dispatched=last_dispatched,
                    )
                    with self._plan_ready:
                        if self.running and self._scheduler.is_pending(
                            pending.request_id
                        ):
                            self._plan_slot = observation
                            self._plan_ready.notify_all()
            except _threading.BrokenBarrierError:
                if self.running:
                    self._plan_fail(
                        RuntimeError(
                            "custom policy interface episode start barrier broke"
                        )
                    )
            except Exception as exc:
                self._plan_fail(exc)

        def receive_actions(self, verbose: bool = False) -> None:
            from ..policy.plan_scheduler import (
                SensorTimingError,
                validate_sensor_times,
            )

            try:
                self.start_barrier.wait()
                while self.running:
                    with self._plan_ready:
                        self._plan_ready.wait_for(
                            lambda: self._plan_slot is not None or not self.running,
                            timeout=self.config.environment_dt,
                        )
                        if not self.running:
                            return
                        obs, self._plan_slot = self._plan_slot, None
                        if obs is None or not self._scheduler.is_pending(
                            obs.request_id
                        ):
                            continue
                        self._network_busy = True
                        generation = self._scheduler.generation
                    try:
                        if self._wire_generation != generation:
                            # Recovery/hold clears desktop conditioning only
                            # after old inference has drained. Local dispatch
                            # was invalidated immediately, without this RPC.
                            self._episode += 1
                            self._policy_client.reset(self._episode)
                            self._wire_generation = generation
                        try:
                            validate_sensor_times(
                                obs.state_sample_time_ns,
                                obs.image_capture_time_ns,
                                time.perf_counter_ns(),
                                self._plan_config,
                            )
                        except SensorTimingError as exc:
                            if not exc.retriable:
                                raise
                            with self._plan_ready:
                                self._scheduler.cancel_unsent(obs.request_id)
                            continue
                        reply = self._policy_client.infer(obs)
                        with self._plan_ready:
                            if self.running:
                                accepted = self._scheduler.adopt(
                                    reply.request_id,
                                    reply.actions,
                                    time.perf_counter_ns(),
                                    reply.max_adoption_offset_steps,
                                )
                                if not accepted and self._scheduler.last_recovery:
                                    self.logger.warning(
                                        "Custom policy interface recovery: %s",
                                        self._scheduler.last_recovery,
                                    )
                    finally:
                        with self._plan_ready:
                            self._network_busy = False
                            self._plan_ready.notify_all()
            except _threading.BrokenBarrierError:
                if self.running:
                    self._plan_fail(
                        RuntimeError(
                            "custom policy interface episode start barrier broke"
                        )
                    )
            except Exception as exc:
                self._plan_fail(exc)

        def _check_plan_step(self, target: np.ndarray) -> None:
            from ..policy.plan_scheduler import PlanSchedulingError

            if not np.isfinite(target).all():
                raise PlanSchedulingError("non-finite dispatch target")
            if self._plan_last_target is not None:
                names = self._expected_action_schema
                for side in ("left", "right"):
                    keys = [f"{side}_ee.{axis}" for axis in ("x", "y", "z")]
                    if all(key in names for key in keys):
                        indices = [names.index(key) for key in keys]
                        step = float(
                            np.linalg.norm(
                                target[indices] - self._plan_last_target[indices]
                            )
                        )
                        if step > self._plan_config.max_cartesian_step_m:
                            raise PlanSchedulingError(
                                f"{side} Cartesian step {step:.4f}m exceeds limit"
                            )

        def control_loop(self, task, verbose: bool = False) -> None:
            from ..policy.plan_protocol import LastDispatched

            try:
                self.start_barrier.wait()
                dt = self.config.environment_dt
                deadline = time.perf_counter()
                while self.running:
                    remaining = deadline - time.perf_counter()
                    if remaining > 0 and self.shutdown_event.wait(remaining):
                        return
                    now = time.perf_counter()
                    with self._plan_ready:
                        if now - deadline >= dt and self._scheduler.actions is not None:
                            self._scheduler.recover("control dispatch deadline overrun")
                            self._plan_slot = None
                        # Capture the identity before pop can exhaust/invalidate
                        # the plan, or an inference reply can replace it.
                        dispatch_generation = self._scheduler.generation
                        dispatch_id = self._scheduler.prediction_id
                        dispatch_row = (
                            self._scheduler.next_tick - self._scheduler.origin_tick
                        )
                        popped = self._scheduler.pop()
                        self._plan_ready.notify_all()
                    if popped is not None and self.running:
                        tick, target = popped
                        self._check_plan_step(target)
                        self._shape_and_send(target)
                        with self._plan_ready:
                            # A failed send never reaches this point. A hold or
                            # reset while sending must not resurrect an old ID
                            # after the desktop's prediction cache is cleared.
                            if (
                                self.running
                                and dispatch_generation == self._scheduler.generation
                            ):
                                self._plan_last_dispatched = (
                                    dispatch_generation,
                                    LastDispatched(dispatch_id, dispatch_row),
                                )
                                self._plan_ready.notify_all()
                        self._plan_last_target = target.copy()
                        self._exec_last_target = target
                        with self.latest_action_lock:
                            self.latest_action = tick
                        if time.perf_counter() >= deadline + dt:
                            with self._plan_ready:
                                self._scheduler.recover(
                                    "hardware dispatch exceeded control budget"
                                )
                                self._plan_slot = None
                                self._plan_ready.notify_all()
                    deadline += dt
                    # Missed slots never trigger a burst of catch-up commands.
                    if deadline < time.perf_counter():
                        deadline = time.perf_counter() + dt
            except _threading.BrokenBarrierError:
                if self.running:
                    self._plan_fail(
                        RuntimeError(
                            "custom policy interface episode start barrier broke"
                        )
                    )
            except Exception as exc:
                self._plan_fail(exc)

        def stop(self) -> None:
            self.shutdown_event.set()
            self._action_schema_confirmed = False
            with self._plan_ready:
                self._scheduler.invalidate()
                self._plan_slot = None
                self._plan_last_dispatched = None
                self._plan_ready.notify_all()
            self._policy_client.close()

    client_class = (
        AxolPlanPolicyClient if custom_policy_url is not None else AxolRobotClient
    )
    return client_class(
        config,
        robot,
        publisher,
        aggregate_strategy,
        temporal_ensemble_coeff,
        ensemble_blend_s,
        align_fade_s,
        exec_max_vel,
        exec_max_accel,
        policy_torque_threshold,
        max_first_action_offset_rad,
    )


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------


def _run(
    cfg: RunPolicyConfig,
    stop_event: "threading.Event | None" = None,
    control: "_StdinPolicyControl | _QueuePolicyControl | None" = None,
) -> None:
    """Drive the full run-policy session: spawn the policy server, connect the robot, and run episodes."""
    from ..lerobot.robot.config_mantis import MantisRobotConfig

    if isinstance(cfg.robot_config, MantisRobotConfig):
        raise ValueError("run-policy does not support Mantis hardware")

    import multiprocessing as mp
    import shutil
    from pathlib import Path

    if stop_event is None:
        stop_event = threading.Event()
    if control is None:
        # The custom policy interface's terminal contract: EOF aborts the
        # episode and ``q`` quits from any gate. LeRobot runs keep the original
        # behaviour (EOF lets the episode run to its cap; holds only continue).
        terminal_contract = cfg.policy_type == "custom" or getattr(
            cfg, "soft_park_on_quit", False
        )
        control = _StdinPolicyControl(
            eof_choice="abort" if terminal_contract else None,
            immediate_quit=getattr(cfg, "soft_park_on_quit", False),
            quit_from_holds=terminal_contract,
        )

    # Import lerobot's RobotClient module first, through the shim that undoes
    # its root-logger takeover — otherwise every CAN frame send gets debug-
    # logged to disk, which throttles the 60 Hz control loop (arm jitter).
    from ..lerobot.inference_patch import import_robot_client_preserving_logging

    import_robot_client_preserving_logging()

    from lerobot.async_inference.configs import RobotClientConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.processor import make_default_processors
    from lerobot.utils.constants import ACTION, HF_LEROBOT_HOME
    from lerobot.utils.visualization_utils import init_rerun

    from ..lerobot.robot.robot_axol import AxolRobot

    policy_path = cfg.policy_path
    policy_type = cfg.policy_type
    task = cfg.task
    episode_time_s = cfg.episode_time_s
    fps = cfg.fps
    vcodec = cfg.vcodec
    repo_id = cfg.repo_id
    root = cfg.root
    push_to_hub = cfg.push_to_hub
    device = cfg.device
    server_host = cfg.server_host
    server_port = cfg.server_port
    actions_per_chunk = cfg.actions_per_chunk
    chunk_size_threshold = cfg.chunk_size_threshold
    aggregate_fn = cfg.aggregate_fn
    temporal_ensemble_coeff = cfg.temporal_ensemble_coeff
    rerun_ip = cfg.rerun_ip
    rerun_port = cfg.rerun_port
    robot_config = cfg.robot_config

    custom_policy = policy_type == "custom"
    plan_config = getattr(cfg, "plan_config", None) or PlanRuntimeConfig()
    if custom_policy:
        if episode_time_s < 0:
            raise ValueError("episode_time_s must be nonnegative; 0 is continuous")
        plan_config.validate(fps=fps, horizon=actions_per_chunk)
        # Fail before camera discovery/robot construction if the selected
        # compressed transport's optional image dependency is absent.
        import PIL.Image  # noqa: F401
    if not custom_policy and not policy_path.strip():
        raise ValueError(
            f"--policy_path is required for a {policy_type!r} policy (a LeRobot "
            "checkpoint path or HF Hub repo id). To run your own model, use "
            "--policy_type custom with a compatible custom policy endpoint."
        )

    # Fail fast (before any hardware or server spawn) if --fps disagrees with
    # the fps the checkpoint was trained at. A custom policy has no checkpoint
    # to read; its endpoint must echo the exact control rate in its handshake.
    if not custom_policy:
        _check_training_fps(cfg)

    dataset_root: Path | None = None
    if repo_id:
        dataset_root = Path(root) if root else HF_LEROBOT_HOME / repo_id
        # Name the dataset for the panel's preview. getattr: a downstream
        # package may hand in its own control without this hook.
        if (note_dataset := getattr(control, "note_dataset", None)) is not None:
            note_dataset(repo_id, dataset_root)
        # The upload runs when the session ends; check the login now, not then.
        if push_to_hub:
            from ..recording.hub_auth import require_hub_login

            require_hub_login(repo_id)

    # Finalize the camera set before the robot opens the cameras: prune the
    # unassigned placeholder slots (at least one must be set, and should be the
    # cameras the policy was trained on) and flag any physically-stereo ZED X so
    # it opens on the stereo grab path (a mono open of a ZED X fails connect).
    # Shared with collect-data via ``prepare_capture_cameras`` so a policy sees
    # the same observation set it was trained on.
    if isinstance(robot_config, AxolRobotConfig):
        from ..zed import stereo_serials

        robot_config.prepare_capture_cameras(stereo_serials(), minimum=1)
        if not robot_config.observation_cameras():
            raise ValueError(
                "run-policy has no camera with recording enabled — every assigned "
                "camera is set to stream-only (or recording is turned off). The "
                "policy needs the cameras it was trained on; enable recording for "
                "them in the Cameras dialog."
            )

    robot_options = (
        {"mink_solve_hz": fps}
        if getattr(robot_config, "cartesian_controller", "jax") == "mink"
        else {}
    )
    robot = AxolRobot(robot_config, **robot_options)
    _, robot_action_proc, robot_obs_proc = make_default_processors()

    # Camera feature shapes must be known before either creating or resuming a
    # recording dataset. Run-policy does not use the downscaling relay, so the
    # config dimensions are the exact stored image dimensions.
    recording_features: dict[str, dict[str, Any]] | None = None
    if repo_id:
        incomplete_cams = [
            name
            for name, feat in robot.observation_features.items()
            if isinstance(feat, tuple) and None in feat
        ]
        if incomplete_cams:
            raise RuntimeError(
                "Cannot prepare a rollout dataset before the robot connects: "
                f"camera(s) {', '.join(incomplete_cams)} have no width/height set "
                "in their config. Set explicit dimensions in the camera config."
            )
        from ..recording.datasets import dataset_features_for_robot

        recording_features = dataset_features_for_robot(robot)

    # The dataset is constructed before the robot connects — letting us load
    # the policy first (see PolicyServer spawn below). Pre-connect, camera
    # feature shapes come from the camera configs; connect() later enforces
    # that the live streams match, so the shapes baked in here stay valid.
    dataset: "LeRobotDataset | None" = None
    resumed_dataset = False
    # A step the run skips (no dataset, no Cartesian IK to warm up) is
    # passed over.
    progress.plan((["dataset"] if repo_id else []) + ["policy", "arms", "ik", "home"])
    if repo_id:
        assert recording_features is not None
        assert dataset_root is not None
        meta = dataset_root / "meta"
        has_info = (meta / "info.json").exists()
        is_complete = (
            has_info
            and (meta / "tasks.parquet").exists()
            and (meta / "episodes").is_dir()
        )
        # Mirror collect-data's resume/refuse/wipe decision tree.
        if has_info and not is_complete:
            raise RuntimeError(
                f"Incomplete dataset found at {dataset_root} (missing "
                "tasks.parquet or episodes/). Move or delete that exact dataset "
                "directory, then rerun to start fresh."
            )
        if dataset_root.exists() and not is_complete:
            try:
                # Only clear a provably empty directory. A user-supplied
                # --root without Axol metadata may contain unrelated data and
                # must never be recursively erased.
                from ..utils.state_files import secure_rmdir

                secure_rmdir(dataset_root)
            except OSError as exc:
                raise RuntimeError(
                    f"Refusing to create a rollout dataset at {dataset_root}: "
                    "the existing path is not an empty directory. Choose a new "
                    "--root, or inspect and move/delete the existing data yourself."
                ) from exc
            _logger.info(f"Removed empty dataset directory at {dataset_root}.")

        from lerobot.configs.video import RGBEncoderConfig

        rgb_encoder = RGBEncoderConfig(vcodec=vcodec)
        progress.step("dataset")
        if is_complete:
            from ..recording.datasets import require_dataset_resume_schema

            require_dataset_resume_schema(
                dataset_root,
                recording_features,
                fps=fps,
                # RolloutCaptureThread measures the state-to-camera capture
                # skew when appending to a Mantis-created Cartesian dataset.
                allowed_extra_features=frozenset({"observation.pose_lag"}),
            )
            # Avoid mutating/truncating an incompatible dataset while checking
            # its torn episode tail.
            check_resume_consistency(dataset_root)
            _logger.info(f"Resuming existing dataset at {dataset_root}.")
            dataset = LeRobotDataset.resume(
                repo_id=repo_id,
                root=str(dataset_root),
                image_writer_threads=4,
                streaming_encoding=True,
                encoder_threads=4,
                rgb_encoder=rgb_encoder,
            )
            resumed_dataset = True
        else:
            dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=fps,
                root=root,
                features=recording_features,
                robot_type=robot.name,
                use_videos=True,
                image_writer_threads=4,
                streaming_encoding=True,
                encoder_threads=4,
                rgb_encoder=rgb_encoder,
            )
            # LeRobot's codebase_version only identifies its dataset schema;
            # record Axol's Cartesian world frame separately so this fresh
            # dataset can never be mistaken for pre-v0.1.32 data and rotated
            # a second time by migrate-dataset.
            action_names = (recording_features.get(ACTION) or {}).get("names") or []
            if any("_ee." in name for name in action_names):
                from ..recording.cartesian_frame import write_cartesian_frame_marker

                write_cartesian_frame_marker(dataset_root)

    server_proc = None
    reset_controller: IKResetController | None = None
    client = None
    episodes_recorded = 0
    # The exact thread objects stay retained until every final liveness probe
    # proves exit. Final cleanup consults the boolean before touching the robot
    # or dataset, so an unkillable native read cannot race either resource.
    episode_workers: list[tuple[str, Any]] = []
    episode_workers_stopped = True
    session_error: BaseException | None = None
    robot_connected = False
    head: Any = None
    normal_quit = False
    abort_requested = False
    # Disabling raised arms drops them under gravity, so the cleanup below
    # parks them (rest pose, then zero) first — once this session has moved
    # them, or whenever they are somewhere other than rest.
    arms_at_rest = True
    arms_moved = False
    try:
        if rerun_ip:
            init_rerun(session_name="axol_run_policy", ip=rerun_ip, port=rerun_port)

        # Local inference (default): spawn the policy server and load the
        # policy BEFORE connecting cameras — the model download + CUDA load is
        # a ~15 s network + GPU spike that can disrupt already-open camera
        # pipelines. Remote inference uses the already-running endpoint. Both
        # this child and the reset worker are created inside the lifecycle
        # guard so even a setup-time failure reaches the cleanup below. A
        # custom policy is the operator's own, already-running compatible
        # endpoint; nothing is spawned for it.
        custom_policy_url: str | None = None
        progress.step("policy")
        if custom_policy:
            from ..policy import policy_url

            server_host = server_host or "127.0.0.1"
            custom_policy_url = policy_url(server_host, server_port)
            _logger.info(f"Using custom policy server at {custom_policy_url}.")
        elif server_host is None:
            server_host = "127.0.0.1"
            server_cfg_dict = {
                "host": "127.0.0.1",
                "port": server_port,
                "fps": fps,
            }
            # Evict a leftover PolicyServer from a crashed/previous run before
            # spawning ours, otherwise _wait_for_port could attach to it.
            from ..utils.ports import reclaim_port

            reclaim_port(server_port)
            ctx = mp.get_context("spawn")
            server_proc = ctx.Process(
                target=_serve_policy_server,
                args=(server_cfg_dict,),
                name="axol-policy-server",
                daemon=True,
            )
            server_proc.start()
            _logger.info(
                f"Started PolicyServer on 127.0.0.1:{server_port} (pid={server_proc.pid})."
            )
        else:
            _logger.info(
                f"Using remote inference server at {server_host}:{server_port}."
            )

        # Prepare lifecycle motion using the policy's selected controller.
        from ..kinematics.config import KinematicsConfig

        reset_options = {}
        if getattr(cfg.robot_config, "cartesian_controller", "jax") == "mink":
            reset_options["vr_teleop_config"] = VRTeleopConfig(
                mink_reset_collision_margin=cfg.mink_reset_collision_margin
            )
        reset_controller = IKResetController(
            rest_pose_left=getattr(cfg, "rest_pose_left", None),
            rest_pose_right=getattr(cfg, "rest_pose_right", None),
            kinematics_config=KinematicsConfig(
                backend=getattr(cfg.robot_config, "cartesian_controller", "jax")
            ),
            **reset_options,
        )
        reset_controller.start()
        _logger.info("Started IK reset worker (collision-aware return-to-rest).")

        def _return_to_rest_guarded(
            *, final: bool = False, startup: bool = False
        ) -> bool:
            """Guarded return to rest; ``False`` when the operator aborted.

            ``startup=True`` is the session's first home, played through zero
            (the arms' natural resting pose) on the way out to rest.

            ``final=True`` is the teardown park played on the way out: rest,
            then zero, so the torque-off leaves the arms where they would
            settle anyway. The stop flag is already set by then, so a deadline
            bounds the move instead and there is no operator left to answer a
            contact retry.
            """
            nonlocal arms_at_rest
            assert reset_controller is not None
            if final:
                park_to_zero = bool(getattr(cfg, "park_to_zero", True))
                deadline = time.perf_counter() + PARK_TIMEOUT_S
                if park_to_zero:
                    deadline += PARK_ZERO_TIMEOUT_S
                contact = threading.Event()
                arms_at_rest = reset_controller.return_to_rest(
                    robot,
                    torque_threshold=cfg.reset_torque_threshold,
                    gravity_comp_kd=cfg.reset_gravity_comp_kd,
                    # A contact trip ends the park at once rather than holding
                    # limp until the deadline: the caller then holds the arms
                    # where they stopped (hold_where_stopped).
                    stopped=lambda: (
                        contact.is_set() or time.perf_counter() >= deadline
                    ),
                    on_contact=contact.set,
                    path=("rest", "zero") if park_to_zero else None,
                    # An arm may still be holding something: keep the grasp
                    # until the torque comes off.
                    hold_grasp=True,
                )
                return arms_at_rest
            arms_at_rest = reset_controller.return_to_rest(
                robot,
                torque_threshold=cfg.reset_torque_threshold,
                gravity_comp_kd=cfg.reset_gravity_comp_kd,
                stopped=stop_event.is_set,
                wait_retry=control.await_contact_clear,
                path=("zero", "rest") if startup else None,
            )
            return arms_at_rest

        if not custom_policy:
            # A custom server is reached with its own connect (a clear error
            # if it isn't up); only our own spawned/remote gRPC server needs
            # the startup grace period.
            _wait_for_port(server_host, server_port, timeout=30.0)

        # ``RobotClientConfig`` requires a name from upstream's registry;
        # ``temporal_ensemble`` is handled in our override so pass a
        # placeholder that the dispatcher short-circuits.
        if not custom_policy and aggregate_fn == "temporal_ensemble":
            _logger.info(
                f"Aggregation: temporal_ensemble "
                f"(coeff={temporal_ensemble_coeff:+.3f}, ACT default 0.01)."
            )
        elif not custom_policy:
            _logger.info(f"Aggregation: {aggregate_fn}.")
        client_cfg = RobotClientConfig(
            robot=robot_config,
            policy_type=policy_type,
            # LeRobot's config requires a nonempty placeholder. Custom
            # endpoints select their own model; this field is never sent.
            pretrained_name_or_path=policy_path or "custom",
            actions_per_chunk=actions_per_chunk,
            task=task,
            server_address=f"{server_host}:{server_port}",
            policy_device=device,
            client_device="cpu",
            chunk_size_threshold=chunk_size_threshold,
            fps=fps,
            aggregate_fn_name=(
                "latest_only" if aggregate_fn == "temporal_ensemble" else aggregate_fn
            ),
        )
        publisher = ActionPublisher()
        client = _build_axol_robot_client(
            config=client_cfg,
            robot=robot,
            publisher=publisher,
            aggregate_strategy=aggregate_fn,
            temporal_ensemble_coeff=temporal_ensemble_coeff,
            ensemble_blend_s=cfg.ensemble_blend_s,
            align_fade_s=cfg.align_fade_s,
            exec_max_vel=cfg.exec_max_vel,
            exec_max_accel=cfg.exec_max_accel,
            policy_torque_threshold=cfg.policy_torque_threshold,
            max_first_action_offset_rad=cfg.max_first_action_offset_rad,
            custom_policy_url=custom_policy_url,
            plan_config=plan_config,
        )

        _logger.info("Loading policy on server (one-time)...")
        if not client.start():
            raise RuntimeError("Failed to connect to policy server / load policy.")

        if getattr(cfg.robot_config, "cartesian_controller", "jax") == "mink":
            rest = VRTeleopConfig()
            robot.prepare_cartesian_actions()
            robot.set_cartesian_posture(
                cfg.rest_pose_left
                if cfg.rest_pose_left is not None
                else rest.rest_pose_left,
                cfg.rest_pose_right
                if cfg.rest_pose_right is not None
                else rest.rest_pose_right,
            )

        _logger.info("Connecting robot...")
        progress.step("arms")
        robot.connect()
        robot_connected = True
        # The first return to rest plays unsupervised; refuse it from far away.
        # Arms that far from zero may be raised, so a refusal keeps the
        # motors holding them through the teardown.
        try:
            check_start_pose(robot.positions)
        except StartPoseError:
            robot.hold_on_disconnect()
            raise

        head = hold_straight_ahead(cfg.head)

        # A Cartesian-action policy resolves each action to joints via IK in
        # send_action. Build that solver now, before the control loop, so its
        # one-time JIT warmup overlaps the return-to-rest + scene-reset prompt
        # below instead of stalling the first policy action.
        if (
            getattr(
                robot.config,
                "cartesian_actions",
                getattr(robot.config, "observe_cartesian", False),
            )
            and getattr(cfg.robot_config, "cartesian_controller", "jax") != "mink"
        ):
            _logger.info("Preparing Cartesian action solver (IK)...")
            progress.step("ik")
            robot.prepare_cartesian_actions()

        _logger.info("Returning to rest pose (through zero).")
        progress.step("home")
        arms_moved = True
        if not _return_to_rest_guarded(startup=True):
            return
        progress.ready()
        if not control.await_continue("Reset the scene, then start the first episode."):
            return

        while True:
            if stop_event.is_set():
                break
            _logger.info(f"Episode {episodes_recorded + 1}: starting in 1s.")
            time.sleep(1.0)

            if dataset is not None:
                _clear_episode_buffer_after_workers(
                    dataset, workers_stopped=episode_workers_stopped
                )

            client.reset_episode_state()
            publisher.reset()

            receiver_thread = threading.Thread(
                target=client.receive_actions,
                name="axol-recv-actions",
                daemon=True,
            )
            control_thread = threading.Thread(
                target=client.control_loop,
                args=(task,),
                name="axol-control-loop",
                daemon=True,
            )
            # Decoupled from the control thread — see AxolRobotClient.control_loop.
            obs_thread = threading.Thread(
                target=client.observation_loop,
                args=(task,),
                name="axol-obs-loop",
                daemon=True,
            )

            capture: RolloutCaptureThread | None = None
            if dataset is not None:
                capture = RolloutCaptureThread(
                    publisher=publisher,
                    robot=robot,
                    dataset=dataset,
                    robot_obs_proc=robot_obs_proc,
                    fps=fps,
                    task=task,
                    rerun_ip=rerun_ip,
                )

            control.begin_episode()

            episode_limit = (
                "continuous; operator ends the episode"
                if custom_policy and episode_time_s == 0
                else f"safety cap {episode_time_s}s"
            )
            quit_key = (
                "q (no Enter)"
                if getattr(cfg, "soft_park_on_quit", False)
                else "q+Enter"
            )
            print(
                f"  Press s+Enter=save, r+Enter=rerecord, {quit_key}=quit "
                f"({episode_limit}).",
                flush=True,
            )

            # CPython's cyclic GC is stop-the-world: a gen-2 pass over this
            # process (multi-MB observation graphs, grpc/protobuf cycles) was
            # measured at ~516 ms and fired once per episode at the same
            # allocation-driven point (~24 s in), freezing every thread
            # including the 60 Hz control loop — the arm halts mid-motion and
            # snaps. Sweep now, while the arm is still stationary, then hold
            # automatic collection for the episode: refcounting still frees
            # the (acyclic) tensors and frames immediately, and the deferred
            # cyclic garbage is collected in the ``finally`` below. The
            # re-enable lives in a ``finally`` because run-policy also runs
            # in-process under ``axol serve``: an exception escaping the
            # episode must not leave automatic collection off for the rest
            # of the serve process's lifetime.
            gc_t0 = time.perf_counter()
            gc.collect()
            gc.disable()
            _logger.info(
                "Pre-episode gc.collect: %.0f ms%s",
                (time.perf_counter() - gc_t0) * 1000.0,
                "; custom policy interface (v2) waits for fresh sensors before "
                "its first request"
                if custom_policy
                else "",
            )
            timed_out = False
            interrupted = False
            episode_error: BaseException | None = None
            worker_stop_error: BaseException | None = None
            try:
                episode_workers = [
                    ("capture", capture),
                    ("control", control_thread),
                    ("receiver", receiver_thread),
                    ("observation", obs_thread),
                ]
                episode_workers_stopped = False
                # The policy is about to drive the arms off the rest pose.
                arms_at_rest = False
                receiver_thread.start()
                control_thread.start()
                obs_thread.start()
                if capture is not None:
                    capture.start()

                deadline = (
                    float("inf")
                    if custom_policy and episode_time_s == 0
                    else time.perf_counter() + episode_time_s
                )
                try:
                    while True:
                        if stop_event.is_set():
                            break
                        if control.poll_choice() is not None:
                            break
                        if time.perf_counter() >= deadline:
                            timed_out = True
                            break
                        if client.fatal_error is not None:
                            # Hardware fault from the control loop — drop the
                            # episode and exit the run.
                            _logger.info(
                                f"Fatal error in control loop: "
                                f"{client.fatal_error!r}. Aborting run without "
                                "saving the current episode."
                            )
                            break
                        if client.contact_tripped is not None:
                            # Tracking contact — the client already signalled
                            # shutdown; the limp hold runs after teardown.
                            break
                        if client.start_rejected is not None:
                            # Start check — the client already signalled
                            # shutdown before sending anything.
                            break
                        time.sleep(0.1)
                except KeyboardInterrupt:
                    interrupted = True
                    abort_requested = True
            except BaseException as error:
                episode_error = error
            finally:
                try:
                    control.end_episode()
                except BaseException as error:
                    if episode_error is None:
                        episode_error = error
                    else:
                        episode_error.add_note(
                            "additional episode-control cleanup failure: "
                            f"{type(error).__name__}: {error}"
                        )
                episode_workers_stopped, worker_stop_error = _stop_episode_workers(
                    client=client,
                    capture=capture,
                    workers=episode_workers,
                )
                if episode_workers_stopped:
                    episode_workers = []
                # Sweep the cyclic garbage deferred during the episode. The
                # duration doubles as confirmation of the mid-episode GC stall
                # diagnosis: a multi-hundred-ms sweep here is the pause that
                # previously landed inside the control loop.
                gc.enable()
                gc_t0 = time.perf_counter()
                gc.collect()
                _logger.info(
                    "End-of-episode gc.collect: %.0f ms",
                    (time.perf_counter() - gc_t0) * 1000.0,
                )

            if worker_stop_error is not None:
                if client.fatal_error is not None:
                    worker_stop_error.add_note(
                        "The client had already reported: "
                        f"{type(client.fatal_error).__name__}: {client.fatal_error}"
                    )
                if episode_error is not None:
                    worker_stop_error.add_note(
                        "The episode had already reported: "
                        f"{type(episode_error).__name__}: {episode_error}"
                    )
                if not episode_workers_stopped:
                    _logger.info(f"Safety shutdown: {worker_stop_error}")
                    raise worker_stop_error
                if episode_error is not None:
                    episode_error.add_note(
                        "additional episode-worker cleanup failure: "
                        f"{type(worker_stop_error).__name__}: {worker_stop_error}"
                    )
                    raise episode_error
                client.fatal_error = worker_stop_error
                _logger.info(
                    f"Ending run after worker cleanup escalation: {worker_stop_error}"
                )
            elif episode_error is not None:
                raise episode_error

            if interrupted or stop_event.is_set():
                if dataset is not None:
                    _clear_episode_buffer_after_workers(
                        dataset, workers_stopped=episode_workers_stopped
                    )
                break
            if client.fatal_error is not None:
                if dataset is not None:
                    _clear_episode_buffer_after_workers(
                        dataset, workers_stopped=episode_workers_stopped
                    )
                break

            if client.contact_tripped is not None:
                # The tracking contact watchdog aborted the rollout: nothing
                # is saved, and the arms drop into the limp gravity-comp hold
                # so the operator can clear them by hand. The gate ("Return
                # to rest" on the panel, Enter on the terminal) then plans
                # the return from wherever the arms were left.
                joint, _residual = client.contact_tripped
                _logger.info(f"Contact on {joint} — episode aborted; arms are limp.")
                if dataset is not None:
                    _clear_episode_buffer_after_workers(
                        dataset, workers_stopped=episode_workers_stopped
                    )
                if not reset_controller.hold_limp(
                    robot,
                    gravity_comp_kd=cfg.reset_gravity_comp_kd,
                    wait=control.await_episode_contact_clear,
                    stopped=stop_event.is_set,
                ):
                    break
                _logger.info("Returning to rest pose.")
                if not _return_to_rest_guarded():
                    break
                if not control.await_continue(
                    "Reset the scene, then start the next episode."
                ):
                    break
                continue

            if client.start_rejected is not None:
                # The start check refused the policy's first action, so the
                # arms never left the pose they held at reset. Nothing is saved.
                joint, offset = client.start_rejected
                _logger.info(
                    f"Episode discarded: the policy's first {joint} target was "
                    f"{offset:.2f} rad from the arm."
                )
                if dataset is not None:
                    _clear_episode_buffer_after_workers(
                        dataset, workers_stopped=episode_workers_stopped
                    )
                if not control.await_continue(
                    f"Episode discarded: the policy's first {joint} target was "
                    f"{offset:.2f} rad from the arm. Check the scene matches the "
                    "demonstrations, then start the next episode."
                ):
                    break
                continue

            choice = control.poll_choice()
            if timed_out and choice is None:
                choice = control.resolve_timeout(episode_time_s)

            if choice in ("q", "abort"):
                normal_quit = choice == "q"
                if dataset is not None:
                    _clear_episode_buffer_after_workers(
                        dataset, workers_stopped=episode_workers_stopped
                    )
                break

            if choice == "r":
                _logger.info("Re-recording episode.")
                if dataset is not None:
                    _clear_episode_buffer_after_workers(
                        dataset, workers_stopped=episode_workers_stopped
                    )
                # A discarded episode usually means the arms are somewhere they
                # shouldn't be (hooked on the scene, mid-failure): drop them
                # into a limp gravity-comp hold for hand-repositioning instead
                # of pulling straight back to rest. The gate's "Return to rest"
                # (Enter on the terminal) then plans the return from wherever
                # the arms were left.
                _logger.info("Arms are limp for cleanup.")
                if not reset_controller.hold_limp(
                    robot,
                    gravity_comp_kd=cfg.reset_gravity_comp_kd,
                    wait=control.await_manual_reset,
                    stopped=stop_event.is_set,
                ):
                    break
                _logger.info("Returning to rest pose.")
                if not _return_to_rest_guarded():
                    break
                if not control.await_continue("Start the episode again when ready."):
                    break
                continue

            # choice == "s"
            if dataset is not None:
                dataset.save_episode()
                # The write already happened, so finalization must preserve it
                # even if the durability flush fails. Keep the acknowledgement
                # below gated on a successful flush.
                episodes_recorded += 1
                # Flush the episode to disk so a kill can't lose it (mirrors
                # collect-data — see make_episode_durable). A failure is fatal:
                # continuing could reuse uncertain writer state, so unwind to
                # the dataset finalizer without reporting the episode saved.
                try:
                    make_episode_durable(dataset)
                except Exception as error:
                    _logger.exception(
                        "rollout episode durability flush failed; terminating "
                        "recording so orderly finalization can recover the dataset"
                    )
                    raise EpisodeDurabilityError(
                        "rollout episode was written but could not be made "
                        "crash-durable; recording cannot continue safely"
                    ) from error
                # Keep hosted output root-owned/non-writable while exposing
                # read-only operator-group access after every save. After
                # the durable flush so the episode's freshly rotated files are
                # all on disk and covered by the chown.
                restore_dataset_ownership(dataset_root)
            else:
                episodes_recorded += 1
            control.note_saved()
            _logger.info(f"Saved episode {episodes_recorded}.")
            _logger.info("Returning to rest pose.")
            if not _return_to_rest_guarded():
                break
            if not control.await_continue(
                "Reset the scene, then start the next episode."
            ):
                break

        # Re-raise the control-loop fault so ``run()`` exits non-zero.
        if client is not None and client.fatal_error is not None:
            raise client.fatal_error

    except KeyboardInterrupt:
        abort_requested = True
    except BaseException as error:
        session_error = error
        raise
    finally:
        soft_park = getattr(cfg, "soft_park_on_quit", False)
        policy_failed = session_error is not None or (
            client is not None and client.fatal_error is not None
        )
        # Holding the last command after a failure is the custom policy
        # interface's contract (a remote endpoint's fault must not drop the
        # arms mid-plan). LeRobot policies keep their original teardown: a
        # failure disables the motors, as it always has.
        preserve_on_failure = custom_policy
        preserve_position = robot_connected and (
            (policy_failed and preserve_on_failure) or soft_park
        )
        cleanup_failures: list[tuple[str, BaseException]] = []
        input_stopped = False
        try:
            # begin_episode precedes the pre-episode GC and worker try block;
            # interruption there must still restore the terminal before gates.
            control.end_episode()
            input_stopped = True
        except BaseException as error:
            cleanup_failures.append(("episode input", error))
            policy_failed = True
            preserve_position = robot_connected and (preserve_on_failure or soft_park)
        client_stopped = False
        soft_parked = False
        parking_error: BaseException | None = None
        explicit_quit = normal_quit or getattr(control, "quit_requested", False) is True
        if (
            soft_park
            and robot_connected
            and explicit_quit
            and not policy_failed
            and not abort_requested
            and episode_workers_stopped
            and not stop_event.is_set()
            and client is not None
            and client.contact_tripped is None
        ):
            try:
                # All action, observation and capture workers have joined.
                # Invalidate queued plans and close the client BEFORE giving
                # the reset controller sole ownership of the command stream.
                control.end_episode()
                client.stop()
                client_stopped = True
                assert reset_controller is not None
                if not reset_controller.park(
                    robot,
                    torque_threshold=cfg.reset_torque_threshold,
                    stopped=stop_event.is_set,
                ):
                    raise RuntimeError("Soft park did not complete; preserving torque")
                preserve_position = False
                soft_parked = True
            except BaseException as error:
                parking_error = error
                cleanup_failures.append(("soft park", error))
                _logger.exception("Soft park failed; motor torque will be preserved")
        if (
            preserve_position
            and episode_workers_stopped
            and (policy_failed or parking_error is not None)
        ):
            # Workers have stopped sending targets. Keep the existing realtime
            # core alive at this gate, with its last-target hold and damping.
            # Neither acknowledgment nor EOF/interrupt authorizes torque-off.
            _logger.error(
                "Policy stopped after an error. Suppressing automatic torque-off "
                "and return-to-rest; motors remain energized."
            )
            if (
                input_stopped
                and not stop_event.is_set()
                and not isinstance(parking_error, (KeyboardInterrupt, EOFError))
            ):
                try:
                    if isinstance(control, _StdinPolicyControl):
                        control.discard_quit_input()
                    control.await_continue(
                        "Policy failed. Exit stops realtime damping and leaves "
                        "motors energized. Continue when ready.",
                        label="Exit with motors energized",
                    )
                except (KeyboardInterrupt, EOFError):
                    pass
                except BaseException as error:
                    # A failed operator surface must not skip preserving cleanup
                    # or replace the original policy exception.
                    _logger.exception("policy fault acknowledgment failed")
                    if session_error is not None:
                        session_error.add_note(f"fault acknowledgment failed: {error}")
        # Ignore SIGINT during cleanup so a second Ctrl+C can't abort
        # partway through disconnect/teardown. Restored at end of block.
        import signal

        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except (ValueError, OSError):
            pass

        _logger.info("Stopping.")
        if client is not None and not client_stopped:
            try:
                client.stop()
            except BaseException as exc:
                _logger.exception("policy client cleanup failed")
                cleanup_failures.append(("policy client", exc))
        # Park — rest pose, then zero — before the torque comes off:
        # ``disconnect()`` disables the motors, and arms left raised drop under
        # gravity; ending at zero leaves them where they would settle anyway.
        #
        # Skipped when the motors are being left energized instead (a custom
        # policy fault, or a failed soft park: preserve_position), after a
        # completed soft park (the arms are parked at zero on purpose), when
        # this session never moved the arms and they are at rest, when a limp
        # hold left
        # them in the operator's hands, when the bus no longer reports a pose
        # to plan from, or when a live episode worker may still be inside the
        # robot. (``collect-data`` reads the same three states off its teleop
        # core instead, because its rest moves are planned by the teleop IK
        # worker rather than by this out-of-band reset controller.)
        #
        # Bounded by the deadline ``final=True`` installs, polled once per
        # control cycle whose own robot call the driver caps at 1 s. Every
        # failure is swallowed, so the disconnect below happens either way. A
        # park that started but did not finish leaves the arms holding where
        # they stopped, and the disconnect keeps the motors on: turning them
        # off would drop raised arms.
        park_started = False
        try:
            if (
                episode_workers_stopped
                and not preserve_position
                and not soft_parked
                and (arms_moved or not arms_at_rest)
                and reset_controller is not None
                and not reset_controller.arms_limp
                and arms_reporting(robot)
            ):
                _logger.info(
                    "Parking the arms (rest pose, then zero) before disabling them."
                )
                park_started = True
                if not _return_to_rest_guarded(final=True):
                    reset_controller.hold_where_stopped(robot)
        except BaseException:
            _logger.exception("return to rest before disconnect failed")
            if park_started and reset_controller is not None:
                reset_controller.hold_where_stopped(robot)

        # ``disconnect()`` is null-safe and idempotent; always call it so a
        # ``connect()`` that bailed mid-enable doesn't leak the asyncio
        # event-loop thread or any already-opened CAN buses. The one exception
        # is an unproved episode-worker exit: a live control/observation thread
        # may still be inside the robot, so disconnecting beneath it would race
        # ownership. OperationRunner treats the HardwareCleanupError as a
        # process-lifetime lockout instead.
        release_head(head)
        robot_error = _cleanup_after_episode_workers(
            workers_stopped=episode_workers_stopped,
            label="robot disconnect",
            cleanup=(
                robot.disconnect_preserving_position
                if preserve_position
                else robot.disconnect
            ),
        )
        if robot_error is not None:
            cleanup_failures.append(("robot disconnect", robot_error))
        elif preserve_position and episode_workers_stopped:
            _logger.warning(
                "Exited with motor torque preserved at the last command. "
                "The realtime controller has stopped; this is not an active "
                "long-term support controller."
            )

        if reset_controller is not None:
            try:
                reset_controller.stop()
            except BaseException as exc:
                _logger.exception("IK reset worker cleanup failed")
                cleanup_failures.append(("IK reset worker", exc))

        if server_proc is not None:
            try:
                _shutdown_policy_server_process(server_proc)
            except BaseException as exc:
                _logger.exception("policy server cleanup failed")
                cleanup_failures.append(("policy server", exc))

        if dataset is not None:

            def _finalize_rollout_dataset() -> None:
                dataset.finalize()
                if push_to_hub and episodes_recorded > 0:
                    dataset.push_to_hub()

            dataset_error = _cleanup_after_episode_workers(
                workers_stopped=episode_workers_stopped,
                label="dataset finalization",
                cleanup=_finalize_rollout_dataset,
            )
            if dataset_error is not None:
                cleanup_failures.append(("dataset finalization", dataset_error))

        # Auto-wipe only a freshly-created, never-written dataset. Resumed
        # datasets already have saved rollouts on disk and must be kept.
        empty_fresh_dataset = (
            dataset_root is not None
            and episode_workers_stopped
            and not resumed_dataset
            and episodes_recorded == 0
            and dataset_root.exists()
        )
        if empty_fresh_dataset:
            from ..utils.state_files import privileged_service_active

            if privileged_service_active():
                # LeRobot creates a nested tree even before an episode is
                # saved. Do not recursively delete through operator-writable
                # names as root; leave the empty recording for the operator.
                _logger.warning(
                    "Keeping the empty rollout dataset at %s because the hosted "
                    "service will not recursively delete operator-owned paths",
                    dataset_root,
                )
            else:
                try:
                    shutil.rmtree(dataset_root)
                    _logger.info(
                        f"No episodes saved — removed empty dataset at {dataset_root}."
                    )
                except OSError as exc:
                    _logger.warning(
                        "Failed to remove empty dataset at %s: %s", dataset_root, exc
                    )
        if (
            episode_workers_stopped
            and dataset_root is not None
            and dataset_root.exists()
        ):
            # Finalize wrote the last meta/stats files as root; adopt them too.
            # After the optional wipe above, so a deleted dataset is skipped.
            try:
                restore_dataset_ownership(dataset_root)
            except BaseException as exc:
                # Keep cleaning up and, in particular, never let an ownership
                # bookkeeping failure hide an already-recorded robot shutdown
                # failure below.
                _logger.exception("dataset ownership restore failed")
                cleanup_failures.append(("dataset ownership restore", exc))

        # Restore the default handler so Ctrl+C can still kill any leaked
        # non-daemon thread keeping the interpreter alive.
        try:
            signal.signal(signal.SIGINT, signal.SIG_DFL)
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
                    f"additional {label} cleanup failure: {type(failure).__name__}: {failure}"
                )
                if label == "robot disconnect" or isinstance(
                    failure, HardwareCleanupError
                ):
                    mark_hardware_cleanup_uncertain(session_error, failure)
        elif robot_failure is not None:
            error = HardwareCleanupError(
                "robot disconnect failed; hardware ownership is uncertain"
            )
            for label, failure in cleanup_failures:
                if failure is robot_failure:
                    continue
                error.add_note(
                    f"additional {label} cleanup failure: {type(failure).__name__}: {failure}"
                )
            raise error from robot_failure
        elif cleanup_failures:
            selected_index = next(
                (
                    index
                    for index, (_label, failure) in enumerate(cleanup_failures)
                    if isinstance(failure, HardwareCleanupError)
                ),
                0,
            )
            first_label, first_failure = cleanup_failures[selected_index]
            for index, (label, failure) in enumerate(cleanup_failures):
                if index == selected_index:
                    continue
                first_failure.add_note(
                    f"additional {label} cleanup failure: {type(failure).__name__}: {failure}"
                )
            _logger.error("%s cleanup failed", first_label)
            raise first_failure
