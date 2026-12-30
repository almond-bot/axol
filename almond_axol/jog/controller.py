"""The page's command source: holds, plans and gripper jogs, without a loop.

A :class:`JogController` keeps everything a control-panel page asks for and
turns it into commands when its owner ticks it. It owns no robot, no backend
and no loop; two owners drive it:

- :class:`~almond_axol.jog.session.JogSession`, a standalone loop that
  streams the controller's commands to a :class:`~almond_axol.jog.session.JogBackend`.
- :class:`~almond_axol.teleop.page.TeleopArbiter`, which merges the page with
  a VR headset inside the Teleop operation.

The page reaches the controller from other threads with:

- **Hold commands** (:meth:`JogController.hold`): the base velocity, lift
  direction and gripper jog twists for the buttons currently held. The page
  sends them continuously while it is connected, zeros included, the way a
  headset streams teleop frames. A release ramps the base, lift and arms
  down like the real controllers; a page that stops sending (closed,
  hidden, disconnected) is a dead command source and everything stops at
  once. Each page is its own source; :meth:`JogController.latch` adds
  others (the headset's sticks).
- **Previews** (:meth:`JogController.preview`): IK to the closest reachable
  tip pose, for the page's live ghost of the arm while a target is dragged.
- **Plans** (:meth:`JogController.plan`): IK to the closest reachable tip pose
  and a trajectory to it. Nothing moves.

Previews and plans take the 3D scene's cells as
:class:`~almond_axol.kinematics.arm_ik.Obstacles` (``obstacles=``, from
:meth:`almond_axol.serve.scene_link.SceneHub.obstacles`), so the arms keep
clear of what the cameras see. Without them they avoid only each other and
the body.
- **Execution** (:meth:`JogController.execute` / :meth:`JogController.cancel`):
  stream a plan's trajectory to the arms. It is refused when the arms have
  moved since planning.
- **Both arms at once** (:mod:`almond_axol.jog.two_arms`): a move per arm,
  each on its own clock, that keep clear of each other.
- **Reaching further** (:meth:`JogController.plan_reach`): when the arm
  can't reach a target from here, a plan that moves the lift and the base
  first (see :mod:`almond_axol.jog.reach`). Its Execute runs a
  :class:`~almond_axol.jog.reach.ReachJob` (:meth:`attach_reach`).
- **Navigation** (:meth:`JogController.set_autopilot`): a
  :class:`BaseAutopilot` (the control panel's map, driving to a goal) steers
  the base while a source is connected and holding nothing. Holding a
  control past :data:`TAKEOVER_DEADZONE` (:attr:`HoldCommand.intends`), every
  source going quiet for :data:`NAV_LINK_GRACE_S`, or the session ending
  stops it: the operator always wins. A resting stick that drifts a little
  doesn't. A shorter gap only pauses the base, and the drive resumes when a
  source is back.

The owner ticks the controller:

- :meth:`effective_hold` picks this tick's held controls (None is a dead
  source).
- :meth:`base_command` turns them into the base and lift command.
- :meth:`step_arms` advances a running plan (resampled by elapsed time, so
  the owner's loop rate need not match the plan's) and any held gripper jog,
  and returns the arm command.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from ..constants import urdf_path
from ..kinematics.arm_ik import OBSTACLE_MARGIN_M, Obstacles, rotation_angle
from ..kinematics.gripper_joints import GripperJoints, gripper_joints
from ..kinematics.timing import limits_for, resample, retime
from .let_go import LetGo, back_out, held, straddled, with_sheets
from .planner import Arm, JogPlan, JogPlanner, Pose, Way, base_box, next_move_id
from .reach import ReachGoal
from .servo import FRAMES, ArmJog, Frame, JogLimits
from .settle import DEFAULT as SETTLE_DEFAULT
from .settle import Settle, SettleConfig, fade
from .stops import stopped
from .two_arms import TwoArmMoves
from .ways import Budget

_logger = logging.getLogger(__name__)


def _model_gripper_joints(kinematics: object) -> GripperJoints | None:
    """The gripper joints of the URDF ``kinematics`` solves for, or None
    (a stand-in without a model, or a URDF that can't be read)."""
    model = getattr(kinematics, "robot_model", None)
    if model is None:
        return None
    try:
        path = urdf_path(
            model,
            gripper=getattr(kinematics, "gripper", "parallel"),
            jelly=getattr(kinematics, "jelly", "v1"),
            wrist_camera=getattr(kinematics, "wrist_camera", "zed_x_one_s"),
        )
        return gripper_joints(path)
    except Exception:  # noqa: BLE001 - the view keeps the fingers still
        _logger.exception("jog: couldn't read the gripper joints")
        return None


# Seconds without a hold command before a source counts as gone. The page
# sends one every 50 ms; this rides out a dropped frame or two.
HOLD_TIMEOUT_S = 0.25
# The same for a source holding nothing, while nothing navigates. A browser
# runs a hidden tab's timers about once a second, so a page left open in the
# background sends its idle hold at 1 Hz: on the 0.25 s timeout it dropped
# out and came back every second, and Jelly saw its command source go silent
# and live again each time. Dropping an idle source stops nothing (it drives
# zeros), so it may stay longer; a held control keeps the short deadman, and
# so does an idle page watching navigation.
IDLE_HOLD_TIMEOUT_S = 2.5
# The most a joint's torque may be off gravity while a gripper works in contact
# (Nm, JogController.allow_contact): past it the arms go limp.
CONTACT_MAX_NM = 24.0
# Seconds without any source before navigation gives up its goal. The base
# stops as soon as every source goes quiet (no command is sent, so Jelly's own
# timeout stops it), so this only decides whether the drive resumes when a
# flaky link (Wi-Fi without antennas, a busy server) comes back.
NAV_LINK_GRACE_S = 5.0
# A held command takes the base back from navigation only past this (a
# normalized base velocity, or a gripper jog times its speed). A resting stick
# that drifts just past the page's deadzone, scaled by the page's speed limit,
# stays under it; a stick pushed a quarter of the way at the page's default
# half speed is over it. The lift buttons always count.
TAKEOVER_DEADZONE = 0.05
# A plan is refused at execute time if any arm joint has moved further than
# this from where the plan starts.
PLAN_START_TOLERANCE_RAD = 0.02
# Arms closer than this to the rest pose skip the return to rest on stop.
PARK_TOLERANCE_RAD = 0.01
# Fingers still round what they let go of come out this much slower than a
# return to rest moves, and a gripper sent at most this far open is closing on
# something again (jog/let_go.py).
BACK_OUT_SPEED = 0.5
CLOSING = 0.05
STILL_AROUND = (
    "The {arm} gripper is still around what it let go of, and the arm can't "
    "back out from here without pushing on it. Hold the arm, turn the motors "
    "off, then move the gripper clear by hand."
)
STILL_HOLDING = (
    "The {arm} gripper holds the wall of a box, and going to rest would drag the "
    "box along. Open the {arm} gripper, then go to rest."
)
# How fast the page opens or closes a gripper: the share of its stroke per
# second. The gripper's own speed limit applies on top.
GRIP_RATE = 1.0

# An arm where the headset's own return to rest left it (its rest pose,
# moved clear of Jelly's deck) is at rest too, when it is within this of
# that pose (rad, any joint) and that pose within PARKED_NEAR_RAD of rest.
PARKED_TOLERANCE_RAD = 0.02
PARKED_NEAR_RAD = 0.5
# A move to rest (or to a joint pose) touches nothing, so it keeps this far
# from the scene (m) when a way that does exists (see _route_to).
ROUTE_MARGIN_M = 0.04
# Reaching a pose another way (JogController.plan_reaching): the fingers
# lean this far toward the shoulder (degrees, each in turn), and the gripper
# turns half a turn only for a move that starts at least this far (m) from
# its target (nearer, the wrist would swing round next to the object).
REACH_LEANS_DEG = (10.0, 20.0, 30.0)
REACH_TURN_MIN_M = 0.15
# The fingers' closing line must be this much across the way to the
# shoulder (the sine of the angle between them) for a lean to help.
REACH_LEAN_ACROSS = 0.2
# How much less each of those is liked than the pose as asked: the joint
# travel (rad) it must save to be taken instead (per 10 degrees of lean).
REACH_TURN_COST = 0.4
REACH_LEAN_COST = 0.4
# The longest a request may search (s, by the clock): for a way to the pose
# (JogController.plan_reaching), then whether the other arm has one, and for
# a lift and base move that helps (plan_reach). On a busy robot a search gets
# less done in it, never longer. All of them for one target take REQUEST_S
# at most: a lift and base move is looked for in what the arm's own search
# left of it, at least LEAST_BUDGET_S. A target out of the arm's reach is
# told in a fraction of a second, so it leaves most.
PLAN_BUDGET_S = 2.0
OTHER_ARM_BUDGET_S = 0.4
REACH_BUDGET_S = 1.2
REQUEST_S = 2.9
# The longest the way to rest (or to a joint pose) is looked for (s), and,
# when there is none, whether raising the lift would open one.
ROUTE_BUDGET_S = 2.5
ROUTE_LIFT_BUDGET_S = 0.6
ROUTE_LIFT_STEP = 0.1
# Requests for about the same target from the same pose, one after another,
# share one search time: a caller that asks again a little differently (a
# pick leaned another way) doesn't start the clock again. What counts as the
# same target (m), how soon after the last (s), and the least a request gets.
SAME_TARGET_M = 0.12
SAME_REQUEST_S = 2.0
LEAST_BUDGET_S = 0.4
# The share of the arm's own search that choosing between poses may take
# (reaches_clear): the rest is the move's.
CHOOSING_SHARE = 0.6
# Number of joints per arm (the gripper is the 8th entry of a motion command).
ARM_DOF = 7

# The shortest leg of a joint path played as given (s, play_joints).
LEG_MIN_S = 0.4
# How far its corners are rounded (rad).
LEG_BLEND_RAD = 0.01
# A preview seeded from the last one is kept only while the arms hold the
# pose it was solved from.
PREVIEW_SEED_TOLERANCE_RAD = 1e-4
SIDES: tuple[Arm, Arm] = ("left", "right")


class JogError(RuntimeError):
    """A jog request that cannot be carried out; the message is for the operator."""


class JogRobot(Protocol):
    """What the controller needs to know about the robot it commands."""

    mode: str
    """``"sim"`` or ``"hardware"``."""
    has_arms: bool
    has_base: bool

    def lift_state(self) -> dict[str, Any] | None: ...
    def base_state(self) -> dict[str, Any] | None: ...
    def base_speed(self) -> tuple[float, float] | None: ...

    # A robot that reports its joints may also have ``measured_arms()``:
    # the ``(8,)`` joints (gripper last) each arm reports now, or None
    # without a fresh reading. With it, a planned move settles on its
    # target (jog/settle.py).


class BaseAutopilot(Protocol):
    """Something that steers the base on its own, such as navigation."""

    def base_command(self, now: float) -> tuple[float, float, float] | None:
        """The normalized ``(vx, vy, wz)`` to send now; None when not driving."""
        ...

    # An autopilot may also drive the lift: ``lift_command(now)`` returns the
    # direction to hold (+1 up, -1 down, 0 still), or None to leave it.

    def take_over(self, message: str) -> None:
        """Stop driving (the operator took over, or the session is going away)."""
        ...


_NO_TWIST = (0.0,) * 6


@dataclass(frozen=True)
class HoldCommand:
    """What one source is holding: base velocity, lift direction, gripper jogs
    and head turns (pan to the left and tilt up, each -1..1).

    ``left`` / ``right`` are each gripper's jog twist, ``(x, y, z, roll,
    pitch, yaw)`` in -1..1, in ``frame`` and scaled by ``speed`` (0..1).
    """

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    lift: int = 0
    left: tuple[float, ...] = _NO_TWIST
    right: tuple[float, ...] = _NO_TWIST
    frame: Frame = "torso"
    speed: float = 1.0
    head: tuple[float, float] = (0.0, 0.0)

    @property
    def base(self) -> tuple[float, float, float, int]:
        """The base and lift command the backend takes."""
        return (self.vx, self.vy, self.wz, self.lift)

    @property
    def engaged(self) -> bool:
        return any(v != 0 for v in (*self.base, *self.left, *self.right, *self.head))

    @property
    def jogging(self) -> bool:
        """Whether a gripper jog is held."""
        return any(v != 0 for v in (*self.left, *self.right))

    @property
    def intends(self) -> bool:
        """Whether someone is really driving: a base command or a gripper
        jog past :data:`TAKEOVER_DEADZONE`, or a lift button. Turning the
        head is looking, not driving."""
        if self.lift != 0:
            return True
        if max(abs(self.vx), abs(self.vy), abs(self.wz)) >= TAKEOVER_DEADZONE:
            return True
        jog = max((abs(v) for v in (*self.left, *self.right)), default=0.0)
        return jog * self.speed >= TAKEOVER_DEADZONE


_IDLE = HoldCommand()


@dataclass
class _Source:
    """One source's latest hold command."""

    command: HoldCommand
    at: float
    engaged_at: float


@dataclass
class _Execution:
    """A move streaming to the arms: a plan of one arm, or both arms to rest."""

    id: int
    arm: str  # "left", "right" or "both"
    trajectory: list[np.ndarray]
    rate: float
    """Sample rate of ``trajectory`` (Hz)."""
    step: int = 0
    """Samples sent so far."""
    elapsed: float = 0.0
    played: float = 0.0
    """Where along it (s) the last command was."""
    cancelled: bool = False
    touch: bool = False
    """Played slower because it may touch something (see execute)."""
    settle: bool = False
    """Settle on its end once it is done (a plan's move to a pose; not a
    move to rest, nor a joint path that repeats by design)."""


def _execution_dict(
    execution: _Execution | None, moves: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    """The running move for the page: the one move, or the arms' own moves
    as one."""
    if execution is not None:
        return {
            "id": execution.id,
            "arm": execution.arm,
            "progress": execution.step / max(1, len(execution.trajectory)),
        }
    if not moves:
        return None
    arm, first = next(iter(moves.items()))
    return {
        "id": first["id"],
        "arm": arm if len(moves) == 1 else "both",
        "progress": min(move["progress"] for move in moves.values()),
    }


def _slowed(trajectory: list[np.ndarray], speed: float) -> list[np.ndarray]:
    """``trajectory`` resampled to play at ``speed`` (below 1: slower) at
    the same rate, along a smooth curve through its samples: every
    velocity is ``speed`` times what it was, with no steps between."""
    if len(trajectory) < 2:
        return list(trajectory)
    return list(resample(np.asarray(trajectory, dtype=np.float64), speed))


def _quaternion(rotation: np.ndarray) -> list[float]:
    """``[x, y, z, w]`` for a rotation matrix."""
    return [float(v) for v in Rotation.from_matrix(rotation).as_quat()]


def _pose_dict(pose: Pose) -> dict[str, list[float]]:
    return {
        "position": [float(v) for v in pose[0]],
        "quaternion": _quaternion(pose[1]),
    }


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _opening(value: Any) -> float:
    """A gripper opening from a request: a number from 0 (closed) to 1 (open)."""
    if not _finite(value):
        raise JogError("A gripper opening is a number from 0 (closed) to 1 (open).")
    return min(max(float(value), 0.0), 1.0)


def _twist(value: Any) -> tuple[float, ...]:
    """A gripper jog twist from a request: six numbers, each clipped to -1..1."""
    if value is None:
        return _NO_TWIST
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        raise JogError("An arm jog needs six values: x, y, z, roll, pitch and yaw.")
    if not all(_finite(v) for v in value):
        raise JogError("Arm jog commands must be finite numbers.")
    return tuple(max(-1.0, min(1.0, float(v))) for v in value)


def _pose_from_request(position: list[float], quaternion: list[float]) -> Pose:
    if len(position) != 3 or len(quaternion) != 4:
        raise JogError("A target needs a 3D position and a quaternion.")
    values = [*position, *quaternion]
    if not all(math.isfinite(v) for v in values):
        raise JogError("The target pose has a non-finite value.")
    quat = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm < 1e-6:
        raise JogError("The target orientation is not a valid rotation.")
    rotation = Rotation.from_quat(quat / norm).as_matrix().astype(np.float32)
    return np.asarray(position, dtype=np.float32), rotation


def _rest_settings() -> tuple[float, float]:
    """The return-to-rest speed and shortest duration teleop uses."""
    from ..teleop.config import VRTeleopConfig

    config = VRTeleopConfig()
    return config.reset_speed, config.reset_min_duration


class JogController(TwoArmMoves):
    """Page holds, plans and gripper jogs for one robot, ticked by its owner.

    It plays one planned move at a time (:meth:`execute`), or one per arm
    (:class:`~almond_axol.jog.two_arms.TwoArmMoves`)."""

    def __init__(
        self,
        robot: JogRobot,
        planner_factory: Callable[[], JogPlanner],
        *,
        rate: float = 125.0,
        arm_speed: float = 0.6,
        min_duration: float = 1.0,
        jog_limits: JogLimits | None = None,
        name: str = "Jog",
        sim_navigation: bool = False,
        settle: SettleConfig | None = SETTLE_DEFAULT,
        settle_log: Callable[[np.ndarray, np.ndarray, list[str]], None] | None = None,
    ) -> None:
        """
        Args:
            robot:           What the commands go to (mode, arms, lift, base).
            planner_factory: Zero-argument callable building the
                             :class:`JogPlanner` (loading the robot model
                             takes a second or more, so it runs on its own
                             thread, see :meth:`start_planner`).
            rate:            Rate (Hz) planned trajectories are sampled at.
            arm_speed:       Average speed (rad/s) of the furthest-moving
                             joint along a planned move.
            min_duration:    Shortest planned move in seconds.
            jog_limits:      Gripper jog speeds and ramps.
            name:            The operation's name, for operator messages.
            sim_navigation:  Allow navigation in sim (a simulated lidar
                             drives the simulated base).
            settle:          How a finished move settles on its target
                             (jog/settle.py), or None not to.
            settle_log:      Called with ``(target, offset, arms)`` after
                             each settle that corrected the arms and
                             reached the target (jog/settle_log.py).
        """
        self._robot = robot
        self._rate = float(rate)
        self._arm_speed = float(arm_speed)
        self._min_duration = float(min_duration)
        self._name = name
        self._sim_navigation = sim_navigation
        self._lock = threading.Lock()
        self._sources: dict[str, _Source] = {}
        self._dead_until = -math.inf
        self._command: np.ndarray | None = None  # (14,) joints being held
        # What a settle adds to the joints sent to the motors (not to the
        # command the planner and the page see), the settle running, the
        # arms waiting for one, and how the last one ended.
        self._settle_config = settle
        self._settle_log = settle_log
        self._offset = np.zeros(2 * ARM_DOF)
        self._settling: Settle | None = None
        self._settle_pending: set[str] = set()
        self._settle_last: dict[str, Any] | None = None
        self._grip = (0.0, 0.0)
        # Openings the page asked each gripper for (0 closed to 1 open); the
        # tick moves the gripper there at GRIP_RATE.
        self._grip_goal: dict[Arm, float] = {}
        # What each gripper let go of and still has between its fingers
        # (jog/let_go.py).
        self._let_go: dict[Arm, LetGo] = {}
        # The same for one that holds something it mustn't carry off.
        self._holding: dict[Arm, LetGo] = {}
        self._plans: dict[int, JogPlan] = {}
        # The last plan made (kept for the robot agent's move log).
        self._last_plan: JogPlan | None = None
        # The last refused search: the arm, where the arms were, the target,
        # when it ended and how long the requests for it have taken.
        self._refused: tuple[str, np.ndarray, np.ndarray, float, float] | None = None
        # The plan reaches_clear last found, for the move that follows: the
        # arm, the pose, where the lift was and when.
        self._ahead: tuple[str, Pose, float | None, float, JogPlan] | None = None
        # The arm-camera scan running or last run (see jog/scan.py).
        self._scan: Any = None
        # Reach plans waiting to run, by plan id, and the reach job running
        # or last run (see jog/reach.py).
        self._reach_goals: dict[int, ReachGoal] = {}
        self._reach: Any = None
        # Other motions Stop also stops (the agent's servo): see on_cancel.
        self._cancel_hooks: list[Callable[[], bool]] = []
        # Counts Stop, so a move still being planned when it is pressed
        # doesn't start afterwards (_check_wanted).
        self._cancels = 0
        # A gripper working in contact (agent/comply.py), by arm: how far its
        # joints' torques may be off gravity (Nm), and until when that holds.
        self._contact: dict[str, tuple[float, float]] = {}
        # A last look at every planned move before it starts: the arm, its
        # trajectory, and why it must not run, or None (the agent's keep-out
        # round a hot or sharp tool an arm holds, agent/held_tool.py).
        self.path_check: Callable[[str, Any], str | None] | None = None
        # The openings a plan's grippers move to when it runs, by plan id.
        self._plan_grips: dict[int, dict[Arm, float]] = {}
        self._execution: _Execution | None = None
        self._last_result: dict[str, Any] | None = None
        self._tips: dict[str, Any] | None = None
        self._planner: JogPlanner | None = None
        # The model's gripper joints, for the page's 3D view (see state()).
        self._gripper_joints: GripperJoints | None = None
        self._planner_error: str | None = None
        self._planner_ready = threading.Event()
        self._planner_started = False
        self._planner_factory = planner_factory
        self._jog_limits = jog_limits or JogLimits()
        self._jogs: dict[Arm, ArmJog] | None = None
        # Per arm: (the arms' pose it was solved from, the last preview's
        # solution), the seed for the next preview and plan of that arm.
        self._preview_seed: dict[Arm, tuple[np.ndarray, np.ndarray]] = {}
        self._autopilot: BaseAutopilot | None = None
        # When every source went quiet while navigating (None while one is there).
        self._nav_gap_since: float | None = None
        # One plan for two arms at once is made at a time: they share where
        # the model's fingers are.
        self._planning = threading.Lock()
        self._init_two_arms()

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def jog_limits(self) -> JogLimits:
        """The gripper jog's speeds and ramps (a full twist is these speeds)."""
        return self._jog_limits

    # -- planner -----------------------------------------------------------

    def start_planner(self) -> None:
        """Build the planner on its own thread (see ``planner_factory``), once."""
        with self._lock:
            if self._planner_started:
                return
            self._planner_started = True
        threading.Thread(
            target=self._build_planner, name="axol-jog-ik", daemon=True
        ).start()

    def wait_planner(self, timeout: float) -> bool:
        """Wait until the planner is built or failed; False on ``timeout``."""
        return self._planner_ready.wait(timeout)

    def _build_planner(self) -> None:
        try:
            planner = self._planner_factory()
            kinematics = getattr(planner, "kinematics", None)
            if kinematics is not None:
                self._jogs = {
                    side: ArmJog(kinematics, side, self._jog_limits) for side in SIDES
                }
                self._gripper_joints = _model_gripper_joints(kinematics)
            self._planner = planner
        except Exception as exc:  # noqa: BLE001 - reported to the page
            _logger.exception("jog: IK solver failed to start")
            self._planner_error = f"The IK solver failed to start: {exc}"
        finally:
            self._planner_ready.set()

    @property
    def planner_ready(self) -> bool:
        """Whether the planner finished starting (built or failed)."""
        return self._planner_ready.is_set()

    @property
    def planner(self) -> JogPlanner | None:
        return self._planner

    @property
    def gripper_joints(self) -> GripperJoints | None:
        """The model's gripper joints, once the planner has started."""
        return self._gripper_joints

    def model_path(self) -> Path | None:
        """The URDF of the model the planner solves for, or None before it
        starts (or for a stand-in planner without a model)."""
        kinematics = getattr(self._planner, "kinematics", None)
        model = getattr(kinematics, "robot_model", None)
        if model is None:
            return None
        if getattr(kinematics, "urdf", None):
            return Path(kinematics.urdf)  # the session's calibrated model
        return urdf_path(
            model,
            gripper=getattr(kinematics, "gripper", "parallel"),
            jelly=getattr(kinematics, "jelly", "v1"),
            wrist_camera=getattr(kinematics, "wrist_camera", "zed_x_one_s"),
        )

    def _require_planner(self, timeout: float = 120.0) -> JogPlanner:
        if not self._planner_ready.wait(timeout):
            raise JogError("The IK solver is still starting. Try again in a moment.")
        if self._planner is None:
            raise JogError(self._planner_error or "The IK solver is not available.")
        return self._planner

    # -- the arms' command ---------------------------------------------------

    def seed_arms(self, left: np.ndarray, right: np.ndarray) -> None:
        """Hold the arms at ``left`` / ``right`` (``(8,)`` each: joints, gripper)."""
        with self._lock:
            self._set_command(left, right)

    def _set_command(self, left: np.ndarray, right: np.ndarray) -> None:
        # Another source's command: it is what the motors get, as is.
        self._offset = np.zeros(2 * ARM_DOF)
        self._settling = None
        self._settle_pending = set()
        self._command = np.concatenate(
            [np.asarray(left[:ARM_DOF]), np.asarray(right[:ARM_DOF])]
        ).astype(np.float32)
        self._grip = (float(left[ARM_DOF]), float(right[ARM_DOF]))

    def follow(self, left: np.ndarray, right: np.ndarray) -> None:
        """Track a command another source is sending while nothing runs here.

        A move that is about to start keeps its own command: the owner hands
        the arms over to it on this tick.
        """
        with self._lock:
            if self._execution is None and not self._lanes:
                self._set_command(left, right)
                self._forget_let_go_locked()

    def yield_arms(self, left: np.ndarray, right: np.ndarray) -> None:
        """Another source took the arms: stop any move or jog, follow its command."""
        with self._lock:
            self._stop_motion_locked()
            self._set_command(left, right)

    def freeze(self) -> None:
        """Stop any move or jog where it is and hold that command."""
        with self._lock:
            self._stop_motion_locked()

    def _stop_motion_locked(self) -> None:
        # The grippers stop where they are, like the arms (and the arm keeps
        # what a settle had added, so it doesn't move).
        self._grip_goal = {}
        self._settling = None
        self._settle_pending = set()
        execution = self._execution
        if execution is not None:
            self._record_locked(execution.id, execution.arm, "stopped")
            self._execution = None
        self._stop_lanes_locked()
        if self._jogs is not None:
            for jog in self._jogs.values():
                jog.stop()

    def arm_command(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The ``(8,)`` command per arm being held, or None before the arms start."""
        with self._lock:
            return self._arm_command_locked()

    def _arm_command_locked(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self._command is None:
            return None
        sent = self._command + self._offset
        left = np.append(sent[:ARM_DOF], self._grip[0]).astype(np.float32)
        right = np.append(sent[ARM_DOF:], self._grip[1]).astype(np.float32)
        return left, right

    def current_q(self) -> np.ndarray:
        with self._lock:
            if self._command is None:
                raise JogError("The arms are still starting.")
            return self._command.copy()

    @property
    def executing(self) -> bool:
        with self._lock:
            return self._execution is not None or bool(self._lanes)

    def wants_arms(self, hold: HoldCommand | None) -> bool:
        """Whether a move runs, a gripper is opening or closing, or a held
        jog would move a gripper this tick."""
        with self._lock:
            if self._execution is not None or self._lanes or self._grip_goal:
                return True
        jogs = self._jogs
        if jogs is not None and any(jog.moving for jog in jogs.values()):
            return True
        return hold is not None and hold.jogging and jogs is not None

    # -- requests from the serve app (any thread) --------------------------

    def hold(
        self,
        vx: float,
        vy: float,
        wz: float,
        lift: int,
        source: str = "page",
        *,
        arms: dict[str, Any] | None = None,
        frame: str = "torso",
        speed: float = 1.0,
        head: Any = None,
    ) -> None:
        """Latch ``source``'s held controls.

        ``vx``, ``vy``, ``wz`` are the normalized base velocity and ``lift``
        the lift direction. ``arms`` maps ``"left"`` / ``"right"`` to that
        gripper's jog twist, ``(x, y, z, roll, pitch, yaw)`` in -1..1, in
        ``frame`` (``"torso"`` or ``"gripper"``), scaled by ``speed`` (0..1).
        ``head`` is ``(pan, tilt)``, each -1..1, positive left and up.

        Each connected page is its own source. Everything follows the source
        that most recently started holding something, so a second page
        sitting idle never cancels the operator's command. An invalid
        command releases the source before it is refused.
        """
        try:
            if not all(_finite(v) for v in (vx, vy, wz)):
                raise JogError("Drive commands must be finite numbers.")
            if lift not in (-1, 0, 1) or isinstance(lift, bool):
                raise JogError("The lift command must be -1, 0 or 1.")
            arms = arms or {}
            if not isinstance(arms, dict) or not set(arms) <= set(SIDES):
                raise JogError("Arm jogs are given per arm: left and right.")
            if frame not in FRAMES:
                raise JogError("Jog in the torso or the gripper frame.")
            if not _finite(speed):
                raise JogError("The jog speed must be a finite number.")
            left, right = _twist(arms.get("left")), _twist(arms.get("right"))
            head = (0.0, 0.0) if head is None else head
            if (
                not isinstance(head, (list, tuple))
                or len(head) != 2
                or not all(_finite(v) for v in head)
            ):
                raise JogError("A head jog needs two finite numbers: pan and tilt.")
        except JogError:
            self.release(source)
            raise

        def clamp(v: float) -> float:
            return max(-1.0, min(1.0, float(v)))

        # No stick deadzone here: the page's drive pad has its own dead
        # centre, and its speed limit must scale the command linearly.
        self.latch(
            source,
            HoldCommand(
                clamp(vx),
                clamp(vy),
                clamp(wz),
                int(lift),
                left,
                right,
                frame,  # type: ignore[arg-type]
                max(0.0, min(1.0, float(speed))),
                (clamp(head[0]), clamp(head[1])),
            ),
        )

    def navigation_blocker(self) -> str | None:
        """Why the base can't navigate now, or None when it can."""
        robot = self._robot
        if robot.mode != "hardware" and not self._sim_navigation:
            return (
                "Navigation drives the real robot. Turn off Sim and start "
                f"{self._name} again."
            )
        if not robot.has_base:
            return "Jelly's wheels aren't connected, so the robot can't drive."
        return None

    def base_speed(self) -> tuple[float, float] | None:
        """The base's speed (m/s) and turn rate (rad/s) at a full command."""
        return self._robot.base_speed()

    def lift_raised(self) -> float | None:
        """The lift's height as a fraction of travel (1 = fully raised).

        None without a lift, or before it is homed.
        """
        lift = self._robot.lift_state()
        return None if lift is None else lift.get("raised")

    def set_autopilot(self, autopilot: BaseAutopilot) -> None:
        """Let ``autopilot`` steer the base (see the module docs).

        Raises :class:`JogError` when the base can't navigate.
        """
        blocker = self.navigation_blocker()
        if blocker is not None:
            raise JogError(blocker)
        with self._lock:
            previous, self._autopilot = self._autopilot, autopilot
        if previous is not None and previous is not autopilot:
            previous.take_over("Stopped: another goal took over.")

    def clear_autopilot(self, autopilot: BaseAutopilot) -> None:
        """Stop listening to ``autopilot``, if it is the one steering."""
        with self._lock:
            if self._autopilot is autopilot:
                self._autopilot = None

    def end_autopilot(self, message: str) -> None:
        """Stop navigation for good (the session is ending)."""
        with self._lock:
            autopilot, self._autopilot = self._autopilot, None
        if autopilot is not None:
            autopilot.take_over(message)

    def base_command(
        self, hold: HoldCommand | None, now: float, *, watched: bool = False
    ) -> tuple[tuple[float, float, float, int] | None, bool]:
        """This tick's base and lift command, and whether navigation set it.

        ``watched``: someone is connected who sends no hold messages right
        now (a headset with its map open streams nothing). It keeps a drive
        to a goal going as an idle source would; it never drives by itself.
        """
        with self._lock:
            autopilot = self._autopilot
        if autopilot is None:
            self._nav_gap_since = None
            return (None if hold is None else hold.base), False
        if hold is None and watched:
            hold = _IDLE
        if hold is None:
            # Stop the wheels now, but keep the goal through a short gap.
            if self._nav_gap_since is None:
                self._nav_gap_since = now
            elif now - self._nav_gap_since > NAV_LINK_GRACE_S:
                self._nav_gap_since = None
                autopilot.take_over(f"Stopped: the page lost its link to {self._name}.")
            return None, False
        self._nav_gap_since = None
        if hold.intends:
            _logger.info(
                "jog: a held control took over navigation: base %s, left %s, "
                "right %s at speed %.2f",
                hold.base,
                hold.left,
                hold.right,
                hold.speed,
            )
            autopilot.take_over("Stopped: you took over the controls.")
            return hold.base, False
        command = autopilot.base_command(now)
        lift_command = getattr(autopilot, "lift_command", None)
        lift = None if lift_command is None else lift_command(now)
        if command is None and lift is None:
            return hold.base, False
        base = command if command is not None else (0.0, 0.0, 0.0)
        return (*base, hold.lift if lift is None else int(lift)), True

    def release(self, source: str = "page") -> None:
        """``source`` let go of every control."""
        self.latch(source, _IDLE)

    def latch(self, source: str, command: HoldCommand) -> None:
        """``source`` is holding ``command`` now (call it continuously)."""
        now = time.monotonic()
        with self._lock:
            previous = self._sources.get(source)
            if not command.engaged:
                engaged_at = -math.inf
            elif previous is not None and previous.command.engaged:
                engaged_at = previous.engaged_at
            else:
                engaged_at = now
            self._sources[source] = _Source(command, now, engaged_at)

    def disconnect(self, source: str = "page") -> None:
        """``source`` went away. If it was driving, everything stops at once."""
        with self._lock:
            gone = self._sources.pop(source, None)
            if gone is not None and gone.command.engaged:
                self._dead_until = time.monotonic() + HOLD_TIMEOUT_S

    def still(self) -> bool:
        """Nothing held, executing or navigating: a pause won't be felt."""
        with self._lock:
            return (
                self._execution is None
                and not self._lanes
                and self._autopilot is None
                and not any(s.command.engaged for s in self._sources.values())
            )

    def effective_hold(self, now: float) -> HoldCommand | None:
        """This tick's held controls; None is a dead command source.

        ``now`` is ``time.monotonic()``. A source that stops sending is
        dropped; if it was holding a control, the base, lift and arms stop at
        once as they do when a headset's link drops, instead of ramping down.
        """
        with self._lock:
            return self._effective_hold_locked(now)

    def _effective_hold_locked(self, now: float) -> HoldCommand | None:
        idle_timeout = (
            HOLD_TIMEOUT_S if self._autopilot is not None else IDLE_HOLD_TIMEOUT_S
        )
        for name, source in list(self._sources.items()):
            timeout = HOLD_TIMEOUT_S if source.command.engaged else idle_timeout
            if now - source.at > timeout:
                del self._sources[name]
                if source.command.engaged:
                    self._dead_until = now + HOLD_TIMEOUT_S
        if now < self._dead_until or not self._sources:
            return None
        engaged = [s for s in self._sources.values() if s.command.engaged]
        if not engaged:
            return _IDLE
        return max(engaged, key=lambda s: s.engaged_at).command

    def plan(
        self,
        arm: Arm,
        position: list[float],
        quaternion: list[float],
        *,
        obstacles: Obstacles | None = None,
    ) -> dict[str, Any]:
        """Plan a move of ``arm``'s tip to a pose. Blocking: run off the event loop."""
        return self.plan_arms({arm: (position, quaternion)}, obstacles=obstacles)

    def plan_reaching(
        self,
        targets: dict[str, tuple[list[float], list[float]]],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
        turn: bool = True,
    ) -> dict[str, Any]:
        """:meth:`plan_arms` for a caller that wants the gripper's tip at a
        point and can take the gripper another way round when the pose as
        asked is out of reach (the robot agent's moves): see ``relax``
        there. Without ``turn`` only the arm's posture may differ, not the
        gripper's pose."""
        return self.plan_arms(
            targets, grips, obstacles=obstacles, relax=True, turn=turn
        )

    def plan_arms(
        self,
        targets: dict[str, tuple[list[float], list[float]]],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
        relax: bool = False,
        turn: bool = True,
    ) -> dict[str, Any]:
        """Plan one move that takes each given arm's tip to its pose, both
        arms together when both are given. Blocking: run off the event loop.

        ``grips`` gives an opening (0 closed to 1 open) for a gripper to move
        to while the plan runs, such as opening before a grasp.

        With ``obstacles`` the move also keeps clear of them. The answer
        says whether it did (``avoided``: some were within reach) and, per
        arm, whether they stopped it short (``blocked``).

        ``relax`` (one arm only): when the pose as asked can't be reached
        by a clear path, the same tip position is tried with the arm in
        another posture and the gripper another way, and the first that
        works is planned instead (:meth:`_ways`, :meth:`JogPlanner.plan_ways`):
        turned half a turn about the way the fingers point (a two-finger
        gripper is the same that way round), or with the fingers leaning
        toward the shoulder about their closing line. The answer then has
        ``relaxed`` (``turned``, ``lean_deg``), and its ``target`` is the
        pose planned. Every clearance check is the same. The search ends
        within :data:`PLAN_BUDGET_S`. A refusal's ``problem`` says what
        stopped it, and ``otherArm`` names the other arm when that one
        reaches the pose. A gripper opening for a pick (it holds nothing)
        that would only get there by swinging out wide is refused too when
        the other arm goes straight in. Without ``turn`` the gripper's pose
        stays as asked and only the arm's posture may differ.
        """
        if not targets:
            raise JogError("Move a target before planning.")
        if any(arm not in ("left", "right") for arm in targets):
            raise JogError("Choose the left or right arm.")
        openings = {arm: _opening(value) for arm, value in (grips or {}).items()}
        if any(arm not in ("left", "right") for arm in openings):
            raise JogError("Choose the left or right gripper.")
        if not self._robot.has_arms:
            raise JogError("The arms are not connected.")
        poses: dict[Arm, Pose] = {
            arm: _pose_from_request(position, quaternion)
            for arm, (position, quaternion) in targets.items()
        }
        planner = self._require_planner()
        q_now = self.current_q()
        relaxed = None
        other_arm = None
        # Clear the fingers at their widest along the move.
        grip = (
            max(self._grip[0], openings.get("left", 0.0)),
            max(self._grip[1], openings.get("right", 0.0)),
        )
        if relax and len(poses) == 1 and hasattr(planner, "plan_ways"):
            arm = next(iter(poses))
            plan, relaxed, other_arm = self._plan_ways(
                planner, arm, poses[arm], q_now, grip, obstacles,
                turn=turn, picking=openings.get(arm, 0.0) > 0.0,
            )  # fmt: skip
        else:
            plan = planner.plan_arms(
                q_now,
                poses,
                speed=self._arm_speed,
                rate=self._rate,
                min_duration=self._min_duration,
                lift_raised=self.lift_raised(),
                seeds={arm: self._seed(arm, q_now) for arm in poses},
                grip=grip,
                obstacles=obstacles,
                # A pose IK misses from where the arm is (a local minimum)
                # may be reached in another posture. The agent's one-arm
                # moves choose among postures themselves (_plan_ways).
                restart=True,
            )
        with self._lock:
            # Only the latest plan can be executed.
            self._plans = {plan.id: plan}
            self._plan_grips = {plan.id: openings} if openings else {}
            self._reach_goals = {}
            self._last_plan = plan
        out = self._plan_dict(plan, planner)
        if relaxed is not None:
            out["relaxed"] = relaxed
        if other_arm is not None:
            out["otherArm"] = other_arm
        return out

    def _plan_ways(
        self,
        planner: JogPlanner,
        arm: Arm,
        pose: Pose,
        q_now: np.ndarray,
        grip: tuple[float, float],
        obstacles: Obstacles | None,
        *,
        turn: bool,
        picking: bool,
        other_too: bool = True,
        seconds: float | None = None,
    ) -> tuple[JogPlan, dict[str, Any] | None, Arm | None]:
        """The plan for ``arm``'s tip at ``pose``, or that pose another way
        (see ``relax`` in :meth:`plan_arms`); how it differs; and, when it is
        refused, the other arm if that one reaches it (asked only with
        ``other_too``). ``seconds``: the search's time, instead of
        :data:`PLAN_BUDGET_S`."""
        kw: dict[str, Any] = {
            "speed": self._arm_speed,
            "rate": self._rate,
            "min_duration": self._min_duration,
            "lift_raised": self.lift_raised(),
            "grip": grip,
            "obstacles": obstacles,
        }
        ahead, self._ahead = self._ahead, None
        if (
            ahead is not None
            and ahead[0] == arm
            and all(np.allclose(a, b, atol=1e-5) for a, b in zip(ahead[1], pose))
            and ahead[2] == kw["lift_raised"]
            and time.monotonic() - ahead[3] <= SAME_REQUEST_S
            and float(np.max(np.abs(ahead[4].q_from - q_now))) < 1e-6
            and not (ahead[4].wide and picking)
            and planner.path_problem(
                ahead[4].trajectory,
                [arm],
                obstacles,
                lift_raised=kw["lift_raised"],
                grip=grip,
            )
            is None
        ):
            # Planned a moment ago, with the fingers fully open, and still
            # clear of the scene as it is now.
            return ahead[4], None, None
        position = np.asarray(pose[0], dtype=np.float64)
        seconds = PLAN_BUDGET_S if seconds is None else min(seconds, PLAN_BUDGET_S)
        budget, before = self._budget_for(arm, q_now, position, seconds)
        ways = self._ways(planner, arm, pose, q_now) if turn else [Way(pose)]
        plan, way = planner.plan_ways(
            q_now, arm, ways, seed=self._seed(arm, q_now), budget=budget, **kw
        )
        if way is not None and not (plan.wide and picking):
            self._refused = None
            if way.note is not None:
                _logger.info(
                    "jog: the %s arm reaches it another way: %s", arm, way.note
                )
            return plan, way.note, None
        if not other_too:
            return plan, None if way is None else way.note, None
        other: Arm = "right" if arm == "left" else "left"
        across, works = planner.plan_ways(
            q_now,
            other,
            self._ways(planner, other, pose, q_now),
            budget=Budget(
                max(OTHER_ARM_BUDGET_S, min(budget.left, 2.0 * OTHER_ARM_BUDGET_S))
            ),
            **kw,
        )
        if across.wide:
            works = None
        if way is not None:
            if works is None:
                return plan, way.note, None
            plan.moves[arm].blocked = True
            plan.problem = f"The {arm} arm only gets there by swinging out wide."
        if works is not None:
            plan.problem = f"{plan.problem} The {other} arm can reach it."
        self._refused = (
            arm,
            np.asarray(q_now).copy(),
            position,
            time.monotonic(),
            before + budget.spent,
        )
        return plan, None, None if works is None else other

    def _budget_for(
        self, arm: str, q_now: np.ndarray, position: np.ndarray, seconds: float
    ) -> tuple[Budget, float]:
        """The time a search for ``arm`` to ``position`` gets, and what the
        same request has taken already (see :data:`SAME_TARGET_M`)."""
        last = self._refused
        if (
            last is not None
            and last[0] == arm
            and time.monotonic() - last[3] <= SAME_REQUEST_S
            and float(np.max(np.abs(last[1] - q_now))) <= PREVIEW_SEED_TOLERANCE_RAD
            and float(np.linalg.norm(last[2] - position)) <= SAME_TARGET_M
        ):
            return Budget(max(LEAST_BUDGET_S, seconds - last[4])), last[4]
        return Budget(seconds), 0.0

    def _budget_left(self, arm: str, q_now: np.ndarray, pose: Pose) -> Budget:
        """The time a lift and base move for ``arm`` to ``pose`` is looked
        for: what the arm's own search for it left of :data:`REQUEST_S`."""
        position = np.asarray(pose[0], dtype=np.float64)
        _budget, before = self._budget_for(arm, q_now, position, 0.0)
        return Budget(min(REACH_BUDGET_S, max(LEAST_BUDGET_S, REQUEST_S - before)))

    def reaches_clear(
        self,
        arm: str,
        poses: list[tuple[list[float], list[float]]],
        *,
        obstacles: Obstacles | None = None,
    ) -> bool:
        """Whether ``arm`` gets to the first of ``poses`` by a clear path,
        its gripper open, and reaches each of the others from there (without
        the scene: the last centimetres to an object). A two-finger gripper
        may be turned half a turn for all of them. Nothing is planned to
        run. Quick when it doesn't: whether the arm reaches them at all is
        asked first. For a caller choosing between ways to pick something;
        its searches share their time with the move's (:meth:`_budget_for`).
        Blocking: run off the event loop."""
        side: Arm = "left" if arm == "left" else "right"
        targets = [_pose_from_request(p, q) for p, q in poses]
        planner = self._require_planner()
        q_now = self.current_q()
        lift = self.lift_raised()
        kin = planner.kinematics
        own = planner.indices(side)
        for target in targets:
            starts = np.vstack(
                [
                    np.asarray(q_now, np.float64)[own],
                    kin.batch.seeds(side, target[0], target[1], 12),
                ]
            )
            ik = kin.batch.solve(starts, side, target[0], target[1])
            if not np.any(
                (ik.position_error <= 2e-3) & (ik.orientation_error <= 0.035)
            ):
                return False
        position = np.asarray(targets[0][0], dtype=np.float64)
        budget, before = self._budget_for(side, q_now, position, PLAN_BUDGET_S)
        left = PLAN_BUDGET_S * CHOOSING_SHARE - before
        if left <= 0.0:
            return False  # no time left for another pose: the move decides
        # The gripper turned half a turn is the same grasp, and often the only
        # way round that leaves the arm room to go down and back up.
        level = [
            w
            for w in self._ways(planner, side, targets[0], q_now)
            if not (w.note or {}).get("lean_deg")
        ]
        plan, way = planner.plan_ways(
            q_now,
            side,
            level or [Way(targets[0])],
            speed=self._arm_speed,
            rate=self._rate,
            min_duration=self._min_duration,
            lift_raised=lift,
            grip=(1.0, 1.0),
            obstacles=obstacles,
            budget=budget.part(left),
        )
        there = plan.moves[side].solution.q
        if way is not None:
            # As the gripper is turned for the first, for the others too.
            turn = np.asarray(targets[0][1]).T @ np.asarray(way.pose[1])
            if all(
                planner.solve(
                    there, side, (p, (np.asarray(r) @ turn).astype(np.float32)),
                    lift, grip=(1.0, 1.0),
                ).reached
                for p, r in targets[1:]
            ):  # fmt: skip
                if np.allclose(turn, np.eye(3), atol=1e-4):
                    self._ahead = (side, targets[0], lift, time.monotonic(), plan)
                return True
        self._refused = (
            side,
            np.asarray(q_now).copy(),
            position,
            time.monotonic(),
            before + budget.spent,
        )
        return False

    def _is_turned(
        self, planner: JogPlanner, arm: Arm, pose: Pose, q_now: np.ndarray
    ) -> bool:
        """Whether ``arm``'s two-finger gripper is now nearer ``pose``
        turned half a turn about the way the fingers point than ``pose``
        as given (by a clear margin: a quarter turn either way is as
        given)."""
        kin = getattr(planner, "kinematics", None)
        if kin is None or getattr(kin, "gripper", None) != "parallel":
            return False
        now = np.asarray(kin.tip(np.asarray(q_now, np.float64), arm)[1], np.float64)
        rotation = np.asarray(pose[1], dtype=np.float64)
        as_given = rotation_angle(now, rotation)
        other = rotation_angle(now, rotation @ np.diag([-1.0, -1.0, 1.0]))
        return other + math.radians(20.0) < as_given

    def _ways(
        self, planner: JogPlanner, arm: Arm, pose: Pose, q_now: np.ndarray
    ) -> list[Way]:
        """Gripper poses with the tip where ``pose`` has it: ``pose`` first,
        then the others a move may take instead.

        - Turned half a turn about the way the fingers point: the same
          grasp for a two-finger gripper. Only for a move that starts
          :data:`REACH_TURN_MIN_M` from its target. A gripper already turned
          the other way round stays that way: its pose comes first, and the
          pose as given would swing the wrist half a turn.
        - The fingers leaning toward the shoulder (:data:`REACH_LEANS_DEG`)
          about their closing line, so both fingertips stay level and the
          wrist comes back toward the arm.
        """
        kin = getattr(planner, "kinematics", None)
        if kin is None or not hasattr(kin, "frames"):
            return [Way(pose)]
        flip = np.diag([-1.0, -1.0, 1.0])
        position = np.asarray(pose[0], dtype=np.float64)
        rotation = np.asarray(pose[1], dtype=np.float64)
        q = np.asarray(q_now, dtype=np.float64)
        tip = kin.tip(q, arm)[0]
        started = self._is_turned(planner, arm, pose, q_now)
        turns = [started]
        if (
            getattr(kin, "gripper", None) == "parallel"
            and float(np.linalg.norm(tip - position)) >= REACH_TURN_MIN_M
        ):
            turns.append(not started)
        shoulder = kin.frames(q[planner.indices(arm)], arm).origins[0]
        toward = np.asarray(shoulder, dtype=np.float64) - position
        toward /= max(float(np.linalg.norm(toward)), 1e-9)
        out: list[Way] = []
        for lean in (0.0, *REACH_LEANS_DEG):
            for turned in turns:
                R = rotation @ flip if turned else rotation
                if lean:
                    # About the closing line (the tip's X), the way that
                    # brings the wrist (the tip's +Z) toward the shoulder.
                    x, z = R[:, 0], R[:, 2]
                    side = float(np.cross(x, z) @ toward)
                    if abs(side) < REACH_LEAN_ACROSS:
                        continue
                    angle = math.copysign(math.radians(lean), side)
                    R = Rotation.from_rotvec(angle * x).as_matrix() @ R
                out.append(
                    Way(
                        (position.astype(np.float32), R.astype(np.float32)),
                        {"turned": turned, "lean_deg": lean}
                        if turned or lean
                        else None,
                        REACH_TURN_COST * (turned != started)
                        + REACH_LEAN_COST * lean / 10.0,
                    )
                )
        return out

    def set_grip(self, arm: str, opening: float) -> dict[str, Any]:
        """Move ``arm``'s gripper to ``opening`` (0 closed to 1 open)."""
        if arm not in ("left", "right"):
            raise JogError("Choose the left or right gripper.")
        if not self._robot.has_arms:
            raise JogError("The arms are not connected.")
        value = _opening(opening)
        measured = self._measured_grips()
        with self._lock:
            self._check_wanted(self._cancels)
            if self._command is None:
                raise JogError("The arms are still starting.")
            self._note_let_go_locked(arm, value, measured)
            self._grip_goal[arm] = value
        return {"arm": arm, "opening": value}

    def preview(
        self,
        arm: Arm,
        position: list[float],
        quaternion: list[float],
        *,
        obstacles: Obstacles | None = None,
    ) -> dict[str, Any]:
        """The closest reachable pose of ``arm``'s tip to a target, for the
        page's live preview. Nothing moves. Blocking (a few milliseconds):
        run off the event loop.

        Each preview starts from the last one's solution while the arms hold
        still, so the previewed arm moves continuously as the target is
        dragged, and a Plan of the same target lands on the same pose.
        With ``obstacles`` the pose keeps clear of them, as a plan's does.
        """
        if arm not in ("left", "right"):
            raise JogError("Choose the left or right arm.")
        if not self._robot.has_arms:
            raise JogError("The arms are not connected.")
        target = _pose_from_request(position, quaternion)
        planner = self._require_planner(timeout=0.0)
        q_now = self.current_q()
        lift = self.lift_raised()
        seed = self._seed(arm, q_now)
        scene = planner.obstacles_for(obstacles, q_now, [target], lift, grip=self._grip)
        solution, free = planner.solve_clear(
            q_now, arm, target, lift, seed=seed, grip=self._grip, obstacles=scene
        )
        blocked = scene is not None and planner.blocked(solution, free)
        with self._lock:
            self._preview_seed[arm] = (q_now.copy(), solution.q.copy())
        own = planner.indices(arm)
        return {
            "arm": arm,
            "target": _pose_dict(target),
            "reached": _pose_dict(solution.tip),
            "reachable": solution.reached,
            "positionError": float(solution.position_error),
            "orientationError": float(solution.orientation_error),
            "joints": [float(solution.q[i]) for i in own],
            "avoided": scene is not None,
            "blocked": bool(blocked),
        }

    def _seed(self, arm: Arm, q_now: np.ndarray) -> np.ndarray | None:
        """The last preview's solution for ``arm``, if the arms haven't moved."""
        with self._lock:
            seed = self._preview_seed.get(arm)
        if seed is None:
            return None
        if float(np.max(np.abs(seed[0] - q_now))) > PREVIEW_SEED_TOLERANCE_RAD:
            return None
        return seed[1]

    def _plan_dict(self, plan: JogPlan, planner: JogPlanner) -> dict[str, Any]:
        """The plan for the page: each arm's result under ``arms``, and the
        first arm's at the top level as well (the only one for a one-arm
        plan), except whether it reaches and how far off it is: those are the
        worse arm's, so a two-arm plan an arm falls short on doesn't read as
        reachable."""
        arms: dict[str, dict[str, Any]] = {}
        for arm, move in plan.moves.items():
            solution = move.solution
            own = planner.indices(arm)
            arms[arm] = {
                "target": _pose_dict(move.target),
                "reached": _pose_dict(solution.tip),
                "reachable": solution.reached,
                "positionError": float(solution.position_error),
                "orientationError": float(solution.orientation_error),
                "joints": [float(solution.q[i]) for i in own],
                "start": [float(plan.q_from[i]) for i in own],
                "path": [[float(v) for v in p] for p in move.path],
                "blocked": bool(move.blocked),
            }
        first = next(iter(arms.values()))
        every = list(arms.values())
        return {
            "id": plan.id,
            "arm": plan.arm,
            **first,
            "reachable": all(a["reachable"] for a in every),
            "positionError": max(a["positionError"] for a in every),
            "orientationError": max(a["orientationError"] for a in every),
            "blocked": any(a["blocked"] for a in every),
            "arms": arms,
            "duration": float(plan.duration),
            "avoided": bool(plan.avoided),
            "problem": plan.problem,
        }

    def execute(self, plan_id: int, *, speed: float = 1.0) -> dict[str, Any]:
        """Start streaming a plan to the arms.

        ``speed`` below 1 plays the plan slower (0.5: twice as long), for a
        move that may touch something (the robot agent's last few
        centimetres to an object).
        """
        speed = min(1.0, max(0.05, float(speed))) if _finite(speed) else 1.0
        cancels = self._cancels
        measured = self._measured_grips()
        with self._lock:
            plan = self._plans.get(plan_id)
        if plan is not None and plan.problem is None:
            self._check_path(plan.arm, plan.trajectory)
        with self._lock:
            self._check_wanted(cancels)
            plan = self._plans.get(plan_id)
            if plan is None:
                raise JogError("That plan is out of date. Plan the move again.")
            if self._execution is not None or self._lanes:
                raise JogError("A move is already running. Stop it first.")
            if self._command is None:
                raise JogError("The arms are still starting.")
            if plan.problem is not None:
                del self._plans[plan_id]
                raise JogError(plan.problem)
            drift = float(np.max(np.abs(self._command - plan.q_from)))
            if drift > PLAN_START_TOLERANCE_RAD:
                del self._plans[plan_id]
                raise JogError(
                    "The arm moved after this plan was made. Plan the move again."
                )
            del self._plans[plan_id]
            trajectory = plan.trajectory
            if speed < 1.0:
                trajectory = _slowed(trajectory, speed)
            self._execution = _Execution(
                plan.id,
                plan.arm,
                trajectory,
                float(plan.rate),
                touch=speed < 1.0,
                settle=True,
            )
            for side, value in self._plan_grips.pop(plan_id, {}).items():
                self._note_let_go_locked(side, value, measured)
                self._grip_goal[side] = value
            self._last_result = None
        return {"id": plan.id, "duration": len(trajectory) / float(plan.rate)}

    def _check_path(self, arm: str, trajectory: Any) -> None:
        """Refuse a move :attr:`path_check` doesn't let start."""
        if self.path_check is None:
            return
        for side in SIDES if arm == "both" else (arm,):
            why = self.path_check(side, trajectory)
            if why:
                raise JogError(why)

    def play_joints(
        self,
        arm: Arm,
        way: Any,
        *,
        speeds: Any,
        touch: bool = False,
        obstacles: Obstacles | None = None,
    ) -> dict[str, Any]:
        """Run ``arm`` along ``way``: legs of joint configurations (``(n, 7)``
        radians each; ``(n, 14)`` with ``arm`` ``"both"``: the left arm's
        joints, then the right's, the two moving as one), straight from each configuration to the next and at
        rest at the end of each leg, the leg at its average speed in
        ``speeds`` (rad/s of the joint that moves most). The same ``way``
        gives the same commands every time, so friction and backlash leave
        the arm in the same place (``agent/repeat.py``).

        Nothing is planned round: a way that doesn't keep clear of the body,
        the other arm or ``obstacles`` is refused, by the checks a plan has to
        pass. ``touch``: the last leg may end on something (see
        :meth:`execute`).
        """
        if arm not in (*SIDES, "both"):
            raise JogError("Choose the left or right arm.")
        if not self._robot.has_arms:
            raise JogError("The arms are not connected.")
        cancels = self._cancels
        planner = self._require_planner()
        kin = planner.kinematics
        arms = list(SIDES) if arm == "both" else [arm]
        own = [i for side in arms for i in planner.indices(side)]
        rows = [np.asarray(leg, dtype=np.float64).reshape(-1, len(own)) for leg in way]
        pace = np.broadcast_to(np.asarray(speeds, dtype=np.float64), (len(rows),))
        if (
            not rows
            or not all(len(r) and np.all(np.isfinite(r)) for r in rows)
            or not np.all(pace > 0.0)
        ):
            raise JogError("A joint path needs seven angles and a speed for each leg.")
        low, high = np.asarray(kin.lower)[own], np.asarray(kin.upper)[own]
        if any(np.any(r < low - 1e-6) or np.any(r > high + 1e-6) for r in rows):
            raise JogError(
                "The arms' joints don't turn that far."
                if arm == "both"
                else f"The {arm} arm's joints don't turn that far."
            )
        q_now = np.asarray(self.current_q(), dtype=np.float64)
        legs, at = [], q_now
        for row, speed in zip(rows, pace, strict=True):
            leg = np.repeat(at[None], len(row) + 1, axis=0)
            leg[1:, own] = row
            at = leg[-1]
            if float(np.max(np.abs(leg - leg[0]))) > 1e-6:
                limits = limits_for(min(float(speed), self._arm_speed), LEG_MIN_S)
                legs.append(
                    retime(leg, rate=self._rate, limits=limits, blend=LEG_BLEND_RAD)
                )
        if not legs:
            return {"id": None, "duration": 0.0}
        trajectory = [q.astype(np.float32) for q in np.concatenate(legs)]
        lift = self.lift_raised()
        kin.set_lift(lift)
        kin.set_gripper(*self._grip)
        if not kin.keeps_floors(q_now, trajectory):
            raise JogError(
                "That way takes the arms too close to the robot's body or each other."
                if arm == "both"
                else f"That way takes the {arm} arm too close to the robot's body or "
                "the other arm."
            )
        why = planner.path_problem(
            trajectory, arms, obstacles, lift_raised=lift, grip=self._grip
        )
        if why is not None:
            raise JogError(why)
        self._check_path(arm, trajectory)
        with self._lock:
            self._check_wanted(cancels)
            if self._execution is not None or self._lanes:
                raise JogError("A move is already running. Stop it first.")
            if (
                self._command is None
                or float(np.max(np.abs(self._command - q_now)))
                > PLAN_START_TOLERANCE_RAD
            ):
                raise JogError("The arms moved while the path was checked. Try again.")
            move = _Execution(
                next_move_id(), arm, trajectory, self._rate, touch=bool(touch)
            )
            self._execution = move
            self._plans = {}
            self._last_result = None
        return {"id": move.id, "duration": len(trajectory) / self._rate}

    def planned_trajectory(self, plan_id: int) -> np.ndarray | None:
        """Plan ``plan_id``'s joint trajectory (an array, one row per step
        at the plan's rate) while it is the last plan made, else None."""
        with self._lock:
            plan = self._last_plan
        if plan is None or plan.id != plan_id:
            return None
        return np.asarray(plan.trajectory, dtype=np.float32)

    def running_move(
        self, arm: str | None = None
    ) -> tuple[int, str, list[np.ndarray], int] | None:
        """The move streaming now: its id, arm (``"left"``, ``"right"`` or
        ``"both"``), trajectory and how many samples have been sent. None
        when none runs or it was just stopped. For watching a move from
        another thread (the trajectory is never changed in place).

        ``arm`` (``"left"`` or ``"right"``): that arm's move, while each has
        its own. Its trajectory says nothing of the other arm then
        (:meth:`current_q` does). Without it, with a move per arm, the left
        arm's if it has one."""
        with self._lock:
            if self._lanes:
                sides = SIDES if arm is None else (arm,)
                lane = next((self._lanes[s] for s in sides if s in self._lanes), None)
                if lane is None or lane.cancelled:
                    return None
                return lane.id, lane.arm, lane.trajectory, lane.index + 1
            execution = self._execution
            if execution is None or execution.cancelled:
                return None
            if arm is not None and execution.arm not in (arm, "both"):
                return None
            return execution.id, execution.arm, execution.trajectory, execution.step

    def move_may_touch(self, arm: str | None = None) -> bool | None:
        """Whether the move streaming now may touch something (played
        slower, see :meth:`execute`); None when no move runs. ``arm``: that
        arm's move, while each has its own. Without it, only when every arm
        that moves may."""
        with self._lock:
            if self._lanes:
                if arm is not None:
                    lane = self._lanes.get(arm)
                    return None if lane is None or lane.cancelled else lane.touch
                return all(lane.touch for lane in self._lanes.values())
            execution = self._execution
            if execution is None or execution.cancelled:
                return None
            return execution.touch

    def go_to_rest(
        self, *, obstacles: Any = None, parked: np.ndarray | None = None
    ) -> dict[str, Any]:
        """Move the arms to the rest pose, clear of the body, each other and
        ``obstacles`` (the 3D scene: the arms go up over it when the straight
        way runs into it). Runs like an executed plan (Stop move halts it).
        Blocking: run off the event loop.

        Only an arm that is away from rest moves. An arm at the rest pose
        stays exactly where it is, and so does one at ``parked`` (``(14,)``:
        where the headset's own return to rest left the arms, which is the
        rest pose moved clear of Jelly's deck).

        ``id`` is None when both arms are already at rest; ``reached`` is
        False when the scene keeps an arm from rest. That arm then goes up
        and hangs above rest when it can, else stays raised where it was.
        ``problem`` says what is in the way and where (``inTheWay``: the
        same as data), and ``lift`` is a height from which it would get to
        rest, when there is one. ``timedOut``: the search ran out of time,
        so asking again may find a way. ``ignored`` are the scene points taken for
        the arms' own trace (:meth:`JogPlanner.without_strays`).
        """
        from .backends import rest_q

        rest = rest_q()
        resting = None
        if parked is not None:
            parked = np.asarray(parked, dtype=np.float64).reshape(-1)
            if (
                parked.shape == rest.shape
                and np.all(np.isfinite(parked))
                and float(np.max(np.abs(parked - rest))) <= PARKED_NEAR_RAD
            ):
                resting = parked
        return self._route_to(rest, obstacles, resting=resting, to_rest=True)

    def go_to_joints(
        self, goal: np.ndarray, *, obstacles: Any = None
    ) -> dict[str, Any]:
        """Move the arms to the joint configuration ``goal`` (``(14,)``
        radians: the left arm's seven joints, then the right's), as
        :meth:`go_to_rest` goes to rest: clear of the body, each other and
        ``obstacles``, at the return-to-rest speed. Only an arm that is
        away from its part of ``goal`` moves. A joint past its limit is
        refused. ``id`` is None when the arms are already there; ``reached``
        is False when something stopped them short.
        """
        goal = np.asarray(goal, dtype=np.float64).reshape(-1)
        if goal.shape != (2 * ARM_DOF,) or not np.all(np.isfinite(goal)):
            raise JogError("A joint move needs seven angles for each arm.")
        if not self._robot.has_arms:
            raise JogError("The arms are not connected.")
        kin = self._require_planner().kinematics
        low, high = np.asarray(kin.lower), np.asarray(kin.upper)
        past = np.flatnonzero((goal < low - 1e-6) | (goal > high + 1e-6))
        if len(past):
            i = int(past[0])
            side = "left" if i < ARM_DOF else "right"
            raise JogError(
                f"Joint {i % ARM_DOF + 1} of the {side} arm goes from "
                f"{np.degrees(low[i]):.0f} to {np.degrees(high[i]):.0f} degrees, "
                f"not to {np.degrees(goal[i]):.0f}."
            )
        return self._route_to(goal, obstacles)

    def _route_to(
        self,
        goal: np.ndarray,
        obstacles: Any,
        *,
        resting: np.ndarray | None = None,
        to_rest: bool = False,
    ) -> dict[str, Any]:
        """Plan and start a move of the arms to the joint configuration
        ``goal`` (see :meth:`go_to_rest`). ``resting``: another pose at
        which an arm counts as there already. ``to_rest``: ``goal`` is the
        rest pose, where the arms' own trace in the scene is left out."""
        if not self._robot.has_arms:
            raise JogError("The arms are not connected.")
        cancels = self._cancels
        planner = self._require_planner()
        with self._lock:
            if self._execution is not None or self._lanes:
                raise JogError("A move is already running. Stop it first.")
        q_now = self.current_q()
        goal = np.asarray(goal, dtype=q_now.dtype).copy()
        # Only an arm that is away from its goal moves: the other holds its
        # joints exactly, whatever the route does.
        arms: list[Arm] = []
        for side in SIDES:
            own = planner.indices(side)
            there = float(np.max(np.abs(q_now[own] - goal[own]))) <= PARK_TOLERANCE_RAD
            if not there and resting is not None:
                there = (
                    float(np.max(np.abs(q_now[own] - resting[own])))
                    <= PARKED_TOLERANCE_RAD
                )
            if there:
                goal[own] = q_now[own]
            else:
                arms.append(side)
        if not arms:
            return {"id": None, "duration": 0.0}
        lift = self.lift_raised()
        planner.kinematics.set_lift(lift)
        planner.kinematics.set_gripper(*self._grip)
        # An arm that hangs near rest has nothing under its hand but the
        # robot itself: it goes straight to its goal.
        from .backends import rest_q

        rest = rest_q()
        rise: list[Arm] = [
            side
            for side in arms
            if float(
                np.max(
                    np.abs(q_now[planner.indices(side)] - rest[planner.indices(side)])
                )
            )
            > PARKED_NEAR_RAD
        ]
        scene, ignored = obstacles, np.zeros((0, 3))
        if to_rest and isinstance(scene, Obstacles):
            scene, ignored = planner.without_strays(scene, goal, arms)
            if len(ignored):
                _logger.info(
                    "jog: %d scene points where the arms hang at rest are the "
                    "arms' own trace: %s cm",
                    len(ignored),
                    np.round(ignored * 100.0).astype(int).tolist(),
                )
        with self._lock:
            left = dict(self._let_go)
            holding = [side for side in arms if side in self._holding]
        if holding:
            raise JogError(STILL_HOLDING.format(arm=holding[0]))
        # Fingers still round what they let go of, or put round without
        # closing, come straight out first: the scene doesn't show it there.
        for side in arms:
            if side not in left and self._straddles(planner, q_now, side, obstacles):
                left[side] = LetGo(
                    *(np.array(v) for v in planner.kinematics.tip(q_now, side))
                )
        left = {
            arm: one
            for arm, one in left.items()
            if not one.clear(planner.kinematics.tip(q_now, arm)[0])
        }
        around = scene if isinstance(scene, Obstacles) else None
        lead = self._back_out(planner, q_now, arms, left, around)
        start = np.asarray(lead[-1], q_now.dtype) if lead else q_now
        if left:
            # Without a scene, it is still there.
            known = around or Obstacles(np.zeros((0, 3)))
            scene = with_sheets(known, list(left.values()))
        budget = Budget(ROUTE_BUDGET_S)
        trajectory, avoided, reached = self._find_route(
            planner, start, goal, arms, rise, scene, lift, budget
        )
        trajectory = [*lead, *trajectory]
        why: dict[str, Any] = {}
        late = budget.over
        if not reached and isinstance(scene, Obstacles):
            why = self._why_short(
                planner, np.asarray(trajectory[-1]), goal, rise, scene, lift
            )
            if late:
                why["timedOut"] = True
        self._check_path(arms[0] if len(arms) == 1 else "both", trajectory)
        with self._lock:
            self._check_wanted(cancels)
            if self._execution is not None or self._lanes:
                raise JogError("A move is already running. Stop it first.")
            if (
                self._command is None
                or float(np.max(np.abs(self._command - q_now)))
                > PLAN_START_TOLERANCE_RAD
            ):
                raise JogError("The arms moved while the path was planned. Try again.")
            move = _Execution(
                next_move_id(),
                arms[0] if len(arms) == 1 else "both",
                trajectory,
                self._rate,
            )
            self._execution = move
            self._plans = {}
            self._last_result = None
        out = {
            "id": move.id,
            "duration": len(trajectory) / self._rate,
            "avoided": avoided,
            "reached": reached,
            **why,
        }
        if len(ignored):
            out["ignored"] = ignored.tolist()
        return out

    def _find_route(
        self,
        planner: JogPlanner,
        q_now: np.ndarray,
        goal: np.ndarray,
        arms: list[Arm],
        rise: list[Arm],
        scene: Any,
        lift: float | None,
        budget: Budget,
    ) -> tuple[list[np.ndarray], bool, bool]:
        """``arms`` from ``q_now`` to ``goal`` clear of ``scene``: the
        trajectory, whether anything was planned around, and whether it gets
        there. One that doesn't ends with the arm raised clear, or hanging
        above its goal, not part of the way out over the table."""
        speed, min_duration = _rest_settings()

        def route(
            start: np.ndarray,
            to: np.ndarray,
            side: list[Arm],
            around: Any,
            settle: float | None = None,
            limit: Budget | None = None,
        ) -> tuple[list[np.ndarray], bool, bool]:
            trajectory, avoided = planner.route_to(
                start,
                to,
                speed=speed,
                rate=self._rate,
                min_duration=min_duration,
                lift_raised=lift,
                grip=self._grip,
                obstacles=around,
                arms=side,
                rise=[a for a in rise if a in side],
                settle_margin=settle,
                budget=limit or budget,
                partial=False,
            )
            short = float(np.max(np.abs(trajectory[-1] - to)))
            return trajectory, avoided, short <= PARK_TOLERANCE_RAD

        if not isinstance(scene, Obstacles):
            return route(q_now, goal, arms, scene)

        # The move touches nothing, so it keeps ROUTE_MARGIN_M from the scene
        # when a way that does exists. Next, that margin until the arms are
        # above their goal and the usual one on the way down to it (the
        # hands at rest hang closer than that to the robot's own deck).
        # Last, the margin it was given all the way.
        given = scene.margin
        wide = scene
        if given < ROUTE_MARGIN_M:
            wide = scene.with_margin(ROUTE_MARGIN_M, scene.target_m)
        tries: list[tuple[Obstacles, float | None]] = [(wide, None)]
        if wide.margin > OBSTACLE_MARGIN_M:
            tries.append((wide, OBSTACLE_MARGIN_M))
        if given < wide.margin:
            tries.append((scene, None))

        def one(start: np.ndarray, arm: Arm) -> tuple[list[np.ndarray], bool, bool]:
            own = planner.indices(arm)
            to = np.asarray(start).copy()
            to[own] = goal[own]
            first = None
            for k, (around, settle) in enumerate(tries):
                limit = budget.part(budget.left / (len(tries) - k))
                found = route(start, to, [arm], around, settle, limit)
                if found[2]:
                    return found
                first = first or found
            assert first is not None
            # Up and back, off the table, when it can't go all the way.
            hang = planner.hanging(np.asarray(first[0][-1]), to, arm, wide)
            if hang is not None:
                back = route(
                    start, hang.astype(to.dtype), [arm], wide, None, Budget(0.5)
                )
                if back[2]:
                    return back[0], True, False
            return first

        if len(arms) == 2:
            # Together when the straight way is clear or goes over, else one
            # after the other, whichever order gets them both there.
            for around, settle in tries:
                limit = budget.part(budget.left / 4.0)
                found = route(q_now, goal, arms, around, settle, limit)
                if found[2]:
                    return found
            best: tuple[list[np.ndarray], bool, bool] | None = None
            done = -1
            for order in (arms, arms[::-1]):
                first = one(q_now, order[0])
                second = one(np.asarray(first[0][-1]), order[1])
                found = (
                    [*first[0], *second[0]],
                    first[1] or second[1],
                    first[2] and second[2],
                )
                if found[2]:
                    return found
                if first[2] + second[2] > done:
                    best, done = found, first[2] + second[2]
            assert best is not None
            return best
        return one(q_now, arms[0])

    def _why_short(
        self,
        planner: JogPlanner,
        q_end: np.ndarray,
        goal: np.ndarray,
        rise: list[Arm],
        scene: Obstacles,
        lift: float | None,
    ) -> dict[str, Any]:
        """For a way that ends at ``q_end``, short of ``goal``: ``problem``
        (what is in the way and where, for the operator), ``inTheWay`` (the
        same as data) and ``lift``, a height from which the arms get there
        when one does (a fraction of travel)."""
        arms: list[Arm] = [
            side
            for side in SIDES
            if float(
                np.max(
                    np.abs(q_end[planner.indices(side)] - goal[planner.indices(side)])
                )
            )
            > PARK_TOLERANCE_RAD
        ]
        out: dict[str, Any] = {}
        fault = planner.in_the_way(q_end, goal, arms, scene)
        who = "arms" if len(arms) == 2 else f"{arms[0]} arm" if arms else "arm"
        if fault is None:
            out["problem"] = f"The {who} found no clear way there."
        else:
            out["problem"] = (
                f"The {who} found no clear way there: something the cameras see at "
                f"{fault.where()} is in the way of the {fault.arm} {fault.part}."
            )
            out["inTheWay"] = {
                "arm": fault.arm,
                "part": fault.part,
                "point": list(fault.point),
                "gap": fault.gap,
            }
        travel_m = float(getattr(planner.kinematics, "lift_travel", 0.0))
        if lift is None or travel_m <= 0.0:
            return out
        budget = Budget(ROUTE_LIFT_BUDGET_S)
        try:
            raised = lift + ROUTE_LIFT_STEP
            while raised < 1.0 + ROUTE_LIFT_STEP - 1e-6 and not budget.over:
                to = min(1.0, raised)
                shift = np.array([0.0, 0.0, (to - lift) * travel_m])
                raised += ROUTE_LIFT_STEP
                if shift[2] < 0.01 or not planner._arms_clear(
                    q_end, scene, lift, to, shift, self._grip
                ):
                    continue
                moved = Obstacles(
                    scene.points - shift,
                    radius=scene.radius,
                    margin=scene.margin,
                    target_m=scene.target_m,
                    solid=scene.solid,
                )
                if self._find_route(
                    planner, q_end, goal, arms, rise, moved, to, budget
                )[2]:
                    out["lift"] = to
                    break
        finally:
            planner.kinematics.set_lift(lift)
        return out

    def park_trajectory(self) -> list[np.ndarray] | None:
        """The path from the held command to rest, or None when there is none.

        None when the planner never came up, the arms never started or are
        already at rest. Ends any running move. Blocking: run off the event
        loop.
        """
        from .backends import rest_q

        planner = self._planner
        with self._lock:
            self._execution = None
            self._stop_lanes_locked()
            command = None if self._command is None else self._command.copy()
        if planner is None or command is None or not self._robot.has_arms:
            return None
        rest = rest_q()
        if float(np.max(np.abs(command - rest))) <= PARK_TOLERANCE_RAD:
            return None
        speed, min_duration = _rest_settings()
        return planner.joint_trajectory(
            command, rest, speed=speed, rate=self._rate, min_duration=min_duration
        )

    def hold_command(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Hold the ``(14,)`` joints ``q`` (gripper unchanged); the arm commands."""
        with self._lock:
            self._command = np.asarray(q, dtype=np.float32).copy()
            out = self._arm_command_locked()
        assert out is not None
        return out

    def cancel(self) -> bool:
        """Stop a running move, of either arm or both (and a running scan,
        and what :meth:`on_cancel` hooks run) where it is. False when nothing
        was running. :meth:`cancel_arm` stops one arm only."""
        stopped_scan = False
        with self._lock:
            self._cancels += 1
        for job in (self._scan, self._reach):
            if job is not None and job.running and not job.stopping:
                job.stop()
                stopped_scan = True
        for hook in list(self._cancel_hooks):
            try:
                stopped_scan = bool(hook()) or stopped_scan
            except Exception:  # noqa: BLE001 - Stop must reach the rest
                _logger.exception("jog: a stop hook failed")
        with self._lock:
            for lane in self._lanes.values():
                lane.cancelled = True
                stopped_scan = True
            if self._execution is None:
                return stopped_scan
            self._execution.cancelled = True
            return True

    def _check_wanted(self, cancels: int) -> None:
        """Refuse to start a move whose preparation began at ``cancels`` when
        Stop was pressed since, or when the work it is part of was stopped
        (:mod:`.stops`). Called with the lock held, as the move starts."""
        if self._cancels != cancels or stopped():
            raise JogError("Stopped.")

    def on_cancel(self, hook: Callable[[], bool]) -> Callable[[], None]:
        """Run ``hook`` when Stop (:meth:`cancel`) is pressed, outside the
        controller's lock; it stops its motion and says whether one ran. For
        motions driven from outside, like the agent's servo. Returns the call
        that removes the hook."""
        self._cancel_hooks.append(hook)

        def remove() -> None:
            try:
                self._cancel_hooks.remove(hook)
            except ValueError:
                pass

        return remove

    def allow_contact(self, arm: str, torque: float | None) -> None:
        """``arm``'s gripper works in contact now: its joints' torques may be
        off gravity by up to ``torque`` (Nm) before the arms go limp. Said
        again every tick (it lapses like a hold); None when it is over."""
        with self._lock:
            if torque is None:
                self._contact.pop(arm, None)
            else:
                self._contact[arm] = (
                    min(float(torque), CONTACT_MAX_NM),
                    time.monotonic() + 2.0 * HOLD_TIMEOUT_S,
                )

    def contact_allowed(self, arm: str) -> float | None:
        """The torque (Nm) :meth:`allow_contact` last said for ``arm``, or
        None when its gripper isn't working in contact."""
        with self._lock:
            found = self._contact.get(arm)
            if found is None or time.monotonic() > found[1]:
                return None
            return found[0]

    def _job_running(self) -> bool:
        return (
            bool(self._lanes)
            or self._execution is not None
            or any(job is not None and job.running for job in (self._scan, self._reach))
        )

    def attach_scan(self, job: Any) -> None:
        """Take ``job`` (a :class:`~almond_axol.jog.scan.ScanJob`, not yet
        started) as the running scan. Refused while a move or job runs."""
        with self._lock:
            self._check_wanted(self._cancels)
            if self._job_running():
                raise JogError("A move is already running. Stop it first.")
            self._scan = job

    def attach_reach(self, job: Any) -> None:
        """Take ``job`` (a :class:`~almond_axol.jog.reach.ReachJob`, not yet
        started) as the running reach. Refused while a move or job runs."""
        with self._lock:
            self._check_wanted(self._cancels)
            if self._job_running():
                raise JogError("A move is already running. Stop it first.")
            self._reach = job

    def take_reach(self, plan_id: int) -> ReachGoal | None:
        """The reach plan ``plan_id`` stands for, or None when it is an
        ordinary plan. Taking it uses it up."""
        with self._lock:
            return self._reach_goals.pop(plan_id, None)

    def base_pose(self) -> tuple[float, float, float] | None:
        """The base's ``(x, y, yaw)`` on the floor (estimated without
        odometry), or None without a base."""
        state = self._robot.base_state()
        if not state:
            return None
        return float(state["x"]), float(state["y"]), float(state["yaw"])

    def reach_blocker(self) -> str | None:
        """Why the lift and base can't move for a reach plan, or None."""
        if self.lift_raised() is None and not self._robot.has_base:
            return "The robot has no lift or base to move."
        return self.navigation_blocker()

    def plan_reach(
        self,
        arm: str,
        position: list[float],
        quaternion: list[float],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
        T_torso_scene: np.ndarray,
    ) -> dict[str, Any] | None:
        """A plan that moves the lift and base so ``arm`` reaches the pose,
        or None when no such move helps. Blocking: run off the event loop.

        The answer is the arm's plan from the moved robot (in its torso
        frame) with ``reach``: the lift height (``lift``, None to leave it,
        and ``liftFrom``), the base move (``base``, m, +x forward, +y left)
        and the torso's rise (``rise``, m). Execute runs it as a
        :class:`~almond_axol.jog.reach.ReachJob`.
        """
        if arm not in ("left", "right"):
            raise JogError("Choose the left or right arm.")
        if self.reach_blocker() is not None or not self._robot.has_arms:
            return None
        planner = self._require_planner()
        pose = _pose_from_request(position, quaternion)
        openings = {a: _opening(v) for a, v in (grips or {}).items()}
        q_now = self.current_q()
        lift_now = self.lift_raised()
        reach = planner.reach(
            q_now,
            arm,
            pose,
            speed=self._arm_speed,
            rate=self._rate,
            min_duration=self._min_duration,
            lift_raised=lift_now,
            lift_travel=float(getattr(planner.kinematics, "lift_travel", 0.0)),
            base=bool(self._robot.has_base),
            grip=(
                max(self._grip[0], openings.get("left", 0.0)),
                max(self._grip[1], openings.get("right", 0.0)),
            ),
            obstacles=obstacles,
            base_box=(
                base_box(planner.kinematics, lift_now) if self._robot.has_base else None
            ),
            budget=self._budget_left(arm, q_now, pose),
        )
        if reach is None:
            return None
        T_torso_target = np.eye(4)
        T_torso_target[:3, :3] = pose[1]
        T_torso_target[:3, 3] = pose[0]
        goal = ReachGoal(
            arm=arm,  # type: ignore[arg-type]
            lift_raised=reach.lift_raised,
            base=reach.base,
            T_scene_target=np.linalg.inv(np.asarray(T_torso_scene, np.float64))
            @ T_torso_target,
            grips=openings or None,
        )
        with self._lock:
            # Only the latest plan can be executed.
            self._plans = {}
            self._plan_grips = {}
            self._reach_goals = {reach.plan.id: goal}
            self._last_plan = reach.plan
        out = self._plan_dict(reach.plan, planner)
        out["reach"] = {
            "lift": reach.lift_raised,
            "liftFrom": lift_now,
            "base": [reach.base[0], reach.base[1]],
            "rise": float(reach.shift[2]),
        }
        return out

    def last_execution(self) -> dict[str, Any] | None:
        """How the last move ended (``{"id", "arm", "status"}``), or None
        while one runs or before the first."""
        with self._lock:
            return None if self._last_result is None else dict(self._last_result)

    def state(self) -> dict[str, Any]:
        """Snapshot for the page."""
        with self._lock:
            command = None if self._command is None else self._command.copy()
            execution = self._execution
            hold = self._effective_hold_locked(time.monotonic())
            tips = self._tips
            last = self._last_result
            settling = self._settling is not None or bool(self._settle_pending)
            settle_last = None if self._settle_last is None else dict(self._settle_last)
            moves = {
                side: {
                    "id": lane.id,
                    "progress": 1.0 if lane.end <= 0.0 else lane.t / lane.end,
                    "waiting": lane.phase == "held",
                }
                for side, lane in self._lanes.items()
            }
        jogs = self._jogs
        robot = self._robot
        # Optional on a robot: most have no motorized head.
        head_state = getattr(robot, "head_state", None)
        arms = None
        if command is not None:
            arms = {
                "left": [float(v) for v in command[:ARM_DOF]],
                "right": [float(v) for v in command[ARM_DOF:]],
            }
        return {
            "mode": robot.mode,
            "ready": self._planner_ready.is_set() and self._planner is not None,
            "solverError": self._planner_error,
            "hasArms": robot.has_arms,
            "arms": arms,
            "grip": list(self._grip),
            # URDF joint values for the openings (fingers, or the parcel
            # gripper's plate), so the 3D view shows each gripper as it is.
            "gripJoints": (
                {}
                if self._gripper_joints is None
                else self._gripper_joints.values(*self._grip)
            ),
            "tips": tips,
            "lift": robot.lift_state(),
            "base": robot.base_state(),
            "head": None if head_state is None else head_state(),
            "hold": {
                "active": hold is not None,
                "drive": list((hold or _IDLE).base[:3]),
                "lift": (hold or _IDLE).lift,
                "head": list((hold or _IDLE).head),
                "arms": {
                    "left": list((hold or _IDLE).left),
                    "right": list((hold or _IDLE).right),
                },
            },
            "armJog": None
            if jogs is None
            else {
                side: {"moving": jog.moving, "limited": jog.limited}
                for side, jog in jogs.items()
            },
            "execution": _execution_dict(execution, moves),
            # Each arm's own move, while they have one each.
            "moves": moves,
            "lastExecution": last,
            # Settling on the last move's target: running (or waiting for
            # the arm to stop), and how the last settle ended.
            "settle": {"active": settling, "last": settle_last},
            "scan": None if self._scan is None else self._scan.status(),
            "reach": None if self._reach is None else self._reach.status(),
        }

    # -- ticks (the owner's loop) --------------------------------------------

    def step_arms(
        self, hold: HoldCommand | None, dt: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Advance a running move or held jogs by ``dt`` seconds.

        Returns the ``(8,)`` command per arm (gripper included), or None
        without arms or before they start. A running move is read by
        elapsed time, between its two samples either side of it, so the
        command moves by what ``dt`` asks whatever the ticks do: an early
        or late tick never sends a sample twice or skips one. It advances
        at most two samples per call, so a late tick never jumps the arm.
        """
        if not self._robot.has_arms:
            return None
        settling = self._settling is not None or bool(self._settle_pending)
        measured = self._measured_arms() if settling else None
        with self._lock:
            execution = self._execution
            if execution is not None:
                trajectory = execution.trajectory
                if execution.cancelled or execution.step >= len(trajectory):
                    self._record_locked(
                        execution.id,
                        execution.arm,
                        "stopped" if execution.cancelled else "done",
                    )
                    self._execution = None
                    if not execution.cancelled and execution.settle:
                        self._settle_after_locked(execution.arm, execution.touch)
                else:
                    at = execution.elapsed * execution.rate
                    index = min(len(trajectory) - 1, int(at + 1e-6))
                    command = trajectory[index].copy()
                    if index + 1 < len(trajectory):
                        ahead = min(max(at - index, 0.0), 1.0)
                        command += (trajectory[index + 1] - command) * ahead
                    self._command = command.astype(np.float32)
                    execution.step = index + 1
                    execution.played = execution.elapsed
                    execution.elapsed += min(max(dt, 0.0), 2.0 / execution.rate)
            elif self._lanes:
                self._step_lanes_locked(dt)
            self._forget_let_go_locked()
            self._step_grips_locked(dt)
            executing = self._execution is not None or bool(self._lanes)
            jogging = self._jogs is not None and any(
                jog.moving for jog in self._jogs.values()
            )
            if executing or jogging:
                # The arm moves on: what a settle added fades out.
                self._settling = None
                if jogging:
                    self._settle_pending = set()
                cfg = self._settle_config or SETTLE_DEFAULT
                self._offset = fade(self._offset, dt, cfg)
            else:
                self._step_settle_locked(measured)
            command = None if self._command is None else self._command.copy()
        if command is None:
            return None
        self._jog_arms(command, None if executing else hold, executing, dt)
        return self.arm_command()

    # -- settling on the target (jog/settle.py) -------------------------------

    def _measured_arms(self) -> np.ndarray | None:
        """The ``(14,)`` arm joints the robot reports now, or None."""
        read = getattr(self._robot, "measured_arms", None)
        if read is None:
            return None
        try:
            got = read()
        except Exception:  # noqa: BLE001 - no reading: no settle
            return None
        if got is None:
            return None
        left, right = got
        q = np.concatenate(
            [
                np.asarray(left, np.float64)[:ARM_DOF],
                np.asarray(right, np.float64)[:ARM_DOF],
            ]
        )
        return q if q.shape == (2 * ARM_DOF,) and np.all(np.isfinite(q)) else None

    # -- what a gripper let go of (jog/let_go.py) -------------------------------

    def _measured_grips(self) -> tuple[float, float] | None:
        """How far open the robot reports each gripper (0 to 1), or None."""
        read = getattr(self._robot, "measured_arms", None)
        if read is None:
            return None
        try:
            got = read()
            left, right = (float(np.asarray(side)[ARM_DOF]) for side in got)
        except Exception:  # noqa: BLE001 - no reading, or no gripper
            return None
        return (left, right) if math.isfinite(left + right) else None

    def note_around(self, arm: Arm, *, holding: bool = False, way: Any = ()) -> None:
        """``arm``'s open jaws are round something where the arm is now, or are
        about to be: a move to rest backs them out first. ``holding``: they
        closed on something that mustn't be carried off, so a move to rest is
        refused until they open. ``way``: the checked way out from here, as
        both arms' joints, if there is one (:attr:`LetGo.way`). Forgotten once
        the fingers are out."""
        if arm not in SIDES:
            raise JogError("Choose the left or right gripper.")
        with self._lock:
            if self._planner is None or self._command is None:
                return
            position, rotation = self._planner.kinematics.tip(self._command, arm)
            here = LetGo(
                np.array(position),
                np.array(rotation),
                tuple(np.array(row, np.float64) for row in way),
            )
            self._holding.pop(arm, None)
            self._let_go.pop(arm, None)
            (self._holding if holding else self._let_go)[arm] = here

    def _straddles(
        self, planner: JogPlanner, q: np.ndarray, arm: Arm, scene: Any
    ) -> bool:
        """Whether ``arm``'s jaws stand open round something ``scene`` saw
        there before the arm came."""
        i = SIDES.index(arm)
        joints = self._gripper_joints
        stroke = None if joints is None else joints.max_width(arm)
        if not stroke or not isinstance(scene, Obstacles) or self._grip[i] <= CLOSING:
            return False
        measured = self._measured_grips()
        if held(None if measured is None else measured[i], self._grip[i]):
            return False  # it holds that, and takes it along
        return straddled(*planner.kinematics.tip(q, arm), self._grip[i] * stroke, scene)

    def _note_let_go_locked(
        self, arm: Arm, opening: float, measured: tuple[float, float] | None
    ) -> None:
        """``arm``'s gripper is about to go to ``opening``: when that lets go
        of something, keep where."""
        i = SIDES.index(arm)
        if opening <= CLOSING:
            self._let_go.pop(arm, None)  # closing on it again
            return
        was = self._holding.pop(arm, None)
        if opening <= self._grip[i]:
            return
        now = None if measured is None else measured[i]
        planner = self._planner
        if planner is None or self._command is None or not held(now, self._grip[i]):
            return
        position, rotation = planner.kinematics.tip(self._command, arm)
        self._let_go[arm] = LetGo(
            np.array(position), np.array(rotation), () if was is None else was.way
        )

    def _forget_let_go_locked(self) -> None:
        """Drop what a gripper let go of once its fingers are out."""
        if self._planner is None or self._command is None:
            return
        for around in (self._let_go, self._holding):
            for arm, left in list(around.items()):
                if left.clear(self._planner.kinematics.tip(self._command, arm)[0]):
                    del around[arm]

    def _back_out(
        self,
        planner: JogPlanner,
        q_now: np.ndarray,
        arms: list[Arm],
        left: dict[Arm, LetGo],
        scene: Obstacles | None,
    ) -> list[np.ndarray]:
        """The start of a move away: the fingers of each of ``arms`` out from
        round what it let go of. Refused when an arm can't."""
        speed, min_duration = _rest_settings()
        trajectory: list[np.ndarray] = []
        at = np.asarray(q_now, np.float64)
        for arm in arms:
            if arm not in left:
                continue
            clear_of = None
            if scene is not None:
                clear_of = planner.obstacles_for(scene, at, [])
            points = left[arm].way_from(at, planner.indices(arm))
            if points is None:
                points = back_out(planner.kinematics, at, arm, left[arm], clear_of)
            if points is None:
                raise JogError(STILL_AROUND.format(arm=arm))
            if points:
                trajectory += planner.through(
                    at,
                    points,
                    speed=BACK_OUT_SPEED * speed,
                    rate=self._rate,
                    min_duration=min_duration,
                )
                at = np.asarray(trajectory[-1], np.float64)
        return trajectory

    def _settle_after_locked(self, arm: str, touch: bool) -> None:
        """A move of ``arm`` (``"left"``, ``"right"`` or ``"both"``) ended
        on its target: settle it there once nothing else moves. Not after a
        move that may touch something, nor for an arm working in contact:
        there the error is a push, not lag."""
        if self._settle_config is None or touch:
            return
        if getattr(self._robot, "measured_arms", None) is None:
            return
        now = time.monotonic()
        for side in SIDES if arm == "both" else (arm,):
            contact = self._contact.get(side)
            if contact is not None and now <= contact[1]:
                continue
            self._settle_pending.add(side)

    def _step_settle_locked(self, measured: np.ndarray | None) -> None:
        if self._command is None or self._settle_config is None:
            return
        now = self._tick_clock()
        if self._settling is None:
            if not self._settle_pending:
                return
            arms = sorted(self._settle_pending, key=SIDES.index)
            self._settle_pending = set()
            self._settling = Settle.of_arms(
                arms, self._command, now, self._settle_config
            )
        settle = self._settling
        self._offset, ended = settle.step(now, measured, self._offset)
        if ended is not None:
            self._settling = None
            self._settle_last = {
                "status": ended,
                "rounds": settle.rounds,
                "errorDeg": None
                if settle.error_rad is None
                else round(math.degrees(settle.error_rad), 3),
                "offsetDeg": round(
                    math.degrees(float(np.max(np.abs(self._offset)))), 3
                ),
            }
            if ended != "settled":
                _logger.info("jog: settle ended: %s", self._settle_last)
            elif settle.rounds > 0 and self._settle_log is not None:
                arms = [
                    side
                    for side, joints in zip(
                        SIDES, (range(ARM_DOF), range(ARM_DOF, 2 * ARM_DOF))
                    )
                    if set(joints) <= set(settle.joints.tolist())
                ]
                try:
                    self._settle_log(settle.target, self._offset.copy(), arms)
                except Exception:  # noqa: BLE001 - a log must never stop a move
                    _logger.debug("jog: settle log failed", exc_info=True)

    def _step_grips_locked(self, dt: float) -> None:
        """Move each gripper with a goal toward it, at most GRIP_RATE per second."""
        if not self._grip_goal or self._command is None:
            return
        step = GRIP_RATE * min(max(dt, 0.0), 0.1)
        grip = list(self._grip)
        for arm, goal in list(self._grip_goal.items()):
            i = 0 if arm == "left" else 1
            gap = goal - grip[i]
            if abs(gap) <= step:
                grip[i] = goal
                del self._grip_goal[arm]
            else:
                grip[i] += math.copysign(step, gap)
        self._grip = (grip[0], grip[1])

    def _jog_arms(
        self,
        command: np.ndarray,
        hold: HoldCommand | None,
        executing: bool,
        dt: float,
    ) -> None:
        """Advance held gripper jogs by one tick.

        A planned move owns the arms: it stops any jog at once, as does a
        dead command source (``hold`` None).
        """
        jogs = self._jogs
        planner = self._planner
        if jogs is None or planner is None:
            return
        if executing:
            for jog in jogs.values():
                jog.stop()
            return
        jogged = False
        for side, jog in jogs.items():
            twist = None if hold is None else getattr(hold, side)
            if twist is not None and not any(twist) and not jog.moving:
                continue
            if not jogged and twist is not None:
                planner.kinematics.set_lift(self.lift_raised())
                planner.kinematics.set_gripper(*self._grip)
            q = jog.step(
                command,
                None if twist is None else np.asarray(twist),
                dt,
                frame=hold.frame if hold is not None else "torso",
                speed=hold.speed if hold is not None else 0.0,
            )
            if q is not None:
                command = q
                jogged = True
        if jogged:
            with self._lock:
                # A plan that started meanwhile wins the arms.
                if self._execution is None and not self._lanes:
                    self._command = command.copy()

    def refresh_tips(self) -> None:
        """Update the gripper tips the page shows (cheap, skips when busy)."""
        planner = self._planner
        if planner is None:
            return
        with self._lock:
            command = None if self._command is None else self._command.copy()
        if command is None:
            return
        poses = planner.tips(command, blocking=False)
        if poses is None:
            return
        left, right = poses
        tips = {"left": _pose_dict(left), "right": _pose_dict(right)}
        with self._lock:
            self._tips = tips
