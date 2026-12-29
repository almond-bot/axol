"""
rom.enable

Range of motion test for the Axol robot. Sweeps every joint through its full
range, except wrist_2 and wrist_3, which stop ROM_LIMIT_MARGIN (5°) short of
each limit so those motors are never driven hard into the ends of travel.

Enables the motors, eases to home, then prompts to close each gripper onto the
item and loops the sweep for ``--duration`` minutes (default 60; 0 runs until
Ctrl-C). The item's mass (``--payload-kg``,
default 2 kg per gripper) is added to the gravity model as each gripper closes
on it, so the arms carry the load on feedforward instead of sagging behind
their targets on the position spring. When the soak finishes (or on Ctrl-C)
the robot returns home but keeps holding the item with the motors left enabled
— run ``almond_axol.diagnostics.rom.disable`` afterwards to open the grippers
and retrieve the item.

Each gripper holds the item with a light force (``GRIPPER_TORQUE_LIMIT``) so
its motor does not overheat over a long soak. The test watches each gripper's
torque while it holds. If a gripper lets go, the test stops, returns home with
the motors still enabled, and exits with an error. The gripper type comes from
the robot's settings, the same as for ``rom.disable``.

The arms are driven through the Rust realtime core (``Axol``), the same
control path as teleop: the core owns the CAN buses, renders the streamed
targets at 240 Hz, and runs the host damping against fresh feedback. A soak
therefore exercises exactly the controller the robot ships with.

Select a subset of joints and/or a single arm:
  --joints    Comma-separated joints to sweep (e.g. wrist_1,wrist_2,wrist_3).
              Every motor found on the bus is brought up and held — the
              realtime core enables all of them — but only these joints move;
              every other joint holds home. Default: all.
  --no-left / --no-right
              Skip an arm entirely. Only the remaining arm is opened, enabled,
              and swept. Cannot skip both.

Before bring-up each bus is probed (read-only status reads) for which motors
answer. Every selected joint must be there; a selected joint that is missing
fails the run by name. An *unselected* joint that does not answer is treated
as physically absent — a bench setup with only a wrist assembly on the bus
can run ``--joints wrist_2,wrist_3,gripper`` — and is left out of bring-up
(it is never enabled, and it holds nothing). The skipped joints are printed
at startup; make sure they really are not attached, because a present but
unpowered motor is indistinguishable from an absent one and would swing free
while its neighbours sweep. A full-robot run (no ``--joints``) still requires
every motor.

A partial arm is, by construction, not mounted on the robot (a wrist kit
clamped to a bench), so it is driven as plain PD: the soft hand-guidable
gains (``stiffness 0``) with every model-based feedforward off — no gravity
(the model assumes the robot's mounting orientation), no friction, inertia
or host-damping terms (all tuned against the full arm's dynamics). The
production gains on a rigidly clamped wrist assembly vibrate heavily; the
point of a bench sweep is only to prove the joint actuates through its
range, which the soft PD does without exciting anything. See
:func:`bench_config`.

The grasp-an-item clamp (hold with force, then soak while holding) runs on
every Axol arm whose gripper answers on the bus, whatever ``--joints``
selects: the operator places the item, the gripper closes on it, and the
``--payload-kg`` mass goes into the gravity model while the selected joints
sweep. A bench run (partial arm, gravity off) still grips the item but leaves
its mass out of the model. An arm with no gripper on the bus skips the step.
Mantis grippers never grasp: they sweep open and closed.

``--web-prompts`` makes each hands-on gripper step emit a ``[prompt] ...``
marker on stdout and then block on stdin, so the web dashboard can turn the
step into a Continue button (it writes a line to the process when the operator
clicks). Without it the steps use ordinary ``input()`` tty prompts. Joint
positions and torques are captured to a CSV under
``~/.almond/diagnostics/captures`` for the diagnostics dashboard;
``--no-capture`` disables that.

The test also checks the cameras, unless ``--no-camera-check`` is given: it
restarts the camera service, streams every connected camera for the whole run
(:mod:`almond_axol.diagnostics.zed.stream_check`), and prints a camera report
when the test ends, however it ends. A GMSL cable pinched or pulled at a wrist
stops the stream only at some poses, so the report tags each stop with the
sweep that was running. The first camera stop fails the test: the soak stops,
the report prints, the arms return home and the process exits with an error.
A run whose camera check failed always exits with an error, also when the
operator stopped it, so the dashboard's run history never shows it as passed.

After the first cycle the test compares the torque each shoulder_1, shoulder_2
and elbow reported with the arm's weight
(:mod:`almond_axol.diagnostics.rom.torque_check`). When one is off, the test
stops, has the operator release the items, disables the motors, corrects that
motor's current sample resistor setting and exits with an error that asks for
another run. It also checks that no shoulder motor pushes unevenly
(:mod:`almond_axol.diagnostics.rom.push_check`), and stops the same way with an
error that names the correction to run (``--ignore-push-check`` only reports
it). A bench run (gravity off) and Mantis skip both checks.

Run via the CLI or directly:
    axol diag.arm-cycle
    uv run -m almond_axol.diagnostics.rom.enable
    uv run -m almond_axol.diagnostics.rom.enable --no-right
    uv run -m almond_axol.diagnostics.rom.enable --joints wrist_1,wrist_2,wrist_3
"""

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from ...constants import (
    ARM_JOINTS,
    CAN_LEFT,
    CAN_MANTIS_LEFT,
    CAN_MANTIS_RIGHT,
    CAN_RIGHT,
    GRIPPER_TIP_OFFSET,
    Joint,
)
from ...motor import CanBus, Motor, MotorError
from ...robot.axol import (
    ELBOW_LEFT_LIMITS,
    ELBOW_RIGHT_LIMITS,
    SHOULDER_1_LEFT_LIMITS,
    SHOULDER_2_LEFT_LIMITS,
    SHOULDER_2_RIGHT_LIMITS,
)
from ...robot.axol import LIMITS as _AXOL_LIMITS
from ...robot.config import ArmConfig, AxolConfig, FrictionParams
from ...robot.gravity import MAX_PAYLOAD_KG, GravityCompensator
from ...rt import Axol, Mantis
from ...settings import resolve_gripper
from ..telemetry_log import TelemetryCsvLogger
from .push_check import PushSampler, UnevenPush, print_push_readings
from .torque_check import (
    TorqueCheckFailed,
    TorqueSampler,
    correct_motors,
    print_readings,
)

if TYPE_CHECKING:
    from ..zed.stream_check import CameraStreamCheck

CONTROL_RATE_HZ = 100.0  # Hz

# Marker prefix a --web-prompts step prints before blocking on stdin. The web
# dashboard watches the log for this and turns it into a Continue button.
PROMPT_MARKER = "[prompt]"

# Sweep speed. 1.0 rad/s excites the shoulders' ~3 Hz structural mode: the
# smoothstep acceleration of a 90° sweep at that speed has significant energy
# at the resonance, producing a visible ~1.3 Nm RMS wobble during motion and
# an arrival ring at every waypoint. Hardware A/B (mirrored shoulder_1 sweep,
# s=1.0) measured 0.6 rad/s cutting the in-motion residual ~35% and halving
# the arrival ring; host damping is already at its stability ceiling, so a
# gentler trajectory is the only remaining lever.
AXOL_SPEED = 0.6  # rad/s
AXOL_PRE_POSE_SPEED = 0.3  # rad/s
# Return-to-home speed, matching teleop's VRTeleopConfig.reset_speed so the
# end-of-soak homing feels identical to a teleop return-to-rest.
AXOL_HOME_SPEED = 0.1 * 2 * math.pi  # rad/s
AXOL_WAYPOINT_PAUSE = 1.0  # seconds
DEFAULT_DURATION_MIN = 60.0  # minutes; 0 runs until Ctrl-C
CYCLE_PAUSE = 2.0  # seconds

# wrist_2 and wrist_3 stop this far inside each joint limit. Commanding their
# exact limit parks the joint against its end of travel for the whole waypoint
# pause, which over a two-hour soak overtorques those motors. Every other joint
# still sweeps to its full limit.
ROM_LIMIT_MARGIN = math.radians(5)  # rad
ROM_INSET_JOINTS = frozenset({Joint.WRIST_2, Joint.WRIST_3})


def _inset(limits: tuple[float, float]) -> tuple[float, float]:  # rad
    """Pull a (low, high) joint range in by ROM_LIMIT_MARGIN on both sides."""
    low, high = limits
    return low + ROM_LIMIT_MARGIN, high - ROM_LIMIT_MARGIN


LIMITS: dict[Joint, tuple[float, float]] = {
    joint: _inset(limits) if joint in ROM_INSET_JOINTS else limits
    for joint, limits in _AXOL_LIMITS.items()
}

WRIST_TEST_ELBOW_ANGLE = math.pi / 2  # rad
SHOULDER_PRE_POSE_ANGLE = -25 * math.pi / 180  # rad

# The gripper is pure position control (like teleop): we command a normalized
# [0, 1] target and the POSITION_FORCE controller tracks it, capping force at
# ArmConfig.gripper.torque_limit. A closed grasp (target 0) therefore simply
# holds at this torque — so GRIPPER_TORQUE_LIMIT *is* the grasp force. The
# default config cap (0.5 Nm) is raised to this value for the test (see
# run_axol).
#
# A jaw clamped on an item never reaches its closed target, so the motor sits
# at this cap for the whole two-hour soak. The DM-J4310 is rated 3.5 Nm
# continuous, and the cap reads back about 1.9x higher than commanded: at 2.0
# Nm both grippers reported ~3.8 Nm and cut out (over-temperature) after 11
# and 14 minutes (2026-11-17). 1.2 Nm reads back ~2.3 Nm, about a third of
# the heat.
GRIPPER_TORQUE_LIMIT = 1.2  # Nm — POSITION_FORCE grasp force (output cap)
GRIPPER_SPEED = 1.0  # normalized [0, 1] per second — open/close speed

# Mass of the item each gripper holds during the soak, added to the gravity
# model at the fingertips once the gripper closes on it. Unmodelled, the
# soak's 2 kg weights left ~17 Nm on shoulder_2's position spring at the T pose
# (a ~4.8° sag behind the sweep), and that loaded spring rang the joint at
# ~25 Hz; modelled, the sag fell to ~1° and the ring by ~30% (2026-10-15).
DEFAULT_PAYLOAD_KG = 2.0  # kg per gripper

JOINT_INDEX: dict[Joint, int] = {j: i for i, j in enumerate(Joint)}
NUM_JOINTS = len(list(Joint))

FULL_JOINT_SET: frozenset[Joint] = frozenset(Joint)

T = TypeVar("T")


class CoreLimp(RuntimeError):
    """The realtime core dropped the arms to gravity comp mid-run."""


# Gripper let-go watch (grasp runs). The realtime core does not
# report a gripper motor's fault flags while armed, so a gripper that cuts out
# (over-temperature, overload) is seen only as its torque collapsing while
# the command is still "closed". Without this watch the soak kept sweeping
# for 15 minutes with a limp gripper and the item loose.
GRIP_WATCH_MIN_HOLD = 0.5  # Nm — a hold under this is not watched
GRIP_WATCH_DROP_FRACTION = 0.25  # of the hold torque — below this counts as let go
GRIP_WATCH_SECONDS = 2.0  # s — how long the torque must stay low
GRIP_WATCH_PERIOD = 0.1  # s — poll period of the watch
GRIP_HOLD_SAMPLE_SECONDS = 1.0  # s — how long the hold torque is sampled


class CameraStopped(RuntimeError):
    """A camera stopped streaming during the soak (see the camera check)."""


CAMERA_WATCH_PERIOD = 0.2  # s — poll period of the camera watch


class GripLost(RuntimeError):
    """A clamped gripper stopped holding during the soak."""

    def __init__(self, side: str, hold_nm: float, now_nm: float) -> None:
        self.side = side
        self.hold_nm = hold_nm
        self.now_nm = now_nm
        super().__init__(
            f"{side.capitalize()} gripper let go: its torque fell from "
            f"{hold_nm:.1f} Nm to {now_nm:.1f} Nm. The gripper motor most "
            "likely overheated."
        )


class GripWatch:
    """Spot a clamped gripper whose torque collapses mid-soak.

    ``hold_nm`` maps each side to the torque magnitude (Nm) its gripper held
    right after closing. A side holding under ``GRIP_WATCH_MIN_HOLD`` is
    not watched: a jaw that closed on nothing and rests at its target has
    no torque to lose. A watched side is lost once its torque magnitude
    stays under ``GRIP_WATCH_DROP_FRACTION`` of the hold for
    ``GRIP_WATCH_SECONDS``.
    """

    def __init__(self, hold_nm: dict[str, float]) -> None:
        self.hold_nm = {
            side: hold for side, hold in hold_nm.items() if hold >= GRIP_WATCH_MIN_HOLD
        }
        self._low_since: dict[str, float] = {}

    @property
    def watching(self) -> bool:
        return bool(self.hold_nm)

    def update(self, side: str, torque_nm: float, now: float) -> None:
        """Feed one torque reading (Nm) at ``now`` (s); raise if the grip is lost.

        Raises:
            GripLost: The side's torque has stayed low for ``GRIP_WATCH_SECONDS``.
        """
        hold = self.hold_nm.get(side)
        if hold is None or not math.isfinite(torque_nm):
            return
        if abs(torque_nm) >= GRIP_WATCH_DROP_FRACTION * hold:
            self._low_since.pop(side, None)
            return
        since = self._low_since.setdefault(side, now)
        if now - since >= GRIP_WATCH_SECONDS:
            raise GripLost(side, hold, abs(torque_nm))


async def _gripper_torques(robot: Axol | Mantis) -> dict[str, float]:
    """Each present arm's gripper torque (Nm), from the telemetry caches."""
    gripper_i = JOINT_INDEX[Joint.GRIPPER]
    left, right = await robot.get_torques()
    out: dict[str, float] = {}
    if left is not None:
        out["left"] = float(left[gripper_i])
    if right is not None:
        out["right"] = float(right[gripper_i])
    return out


async def measure_grip_hold(
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
    sides: Iterable[str],
    seconds: float = GRIP_HOLD_SAMPLE_SECONDS,
) -> dict[str, float]:
    """Hold the pose for ``seconds`` and return each side's median grip torque (Nm)."""
    wanted = set(sides)
    samples: dict[str, list[float]] = {side: [] for side in wanted}
    dt = 1.0 / CONTROL_RATE_HZ
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        await _stream(robot, left_q, right_q)
        for side, torque in (await _gripper_torques(robot)).items():
            if side in wanted and math.isfinite(torque):
                samples[side].append(abs(torque))
        await asyncio.sleep(dt)
    return {
        side: float(np.median(values)) for side, values in samples.items() if values
    }


async def watch_grips(robot: Axol | Mantis, watch: GripWatch) -> None:
    """Poll the gripper torques until a grip is lost (raises :class:`GripLost`)."""
    while True:
        now = time.monotonic()
        for side, torque in (await _gripper_torques(robot)).items():
            watch.update(side, torque, now)
        await asyncio.sleep(GRIP_WATCH_PERIOD)


async def watch_cameras(cameras: "CameraStreamCheck") -> None:
    """Poll the camera check until it fails (raises :class:`CameraStopped`)."""
    while True:
        failure = cameras.failure
        if failure is not None:
            raise CameraStopped(failure)
        await asyncio.sleep(CAMERA_WATCH_PERIOD)


async def watch_all(watches: list[Awaitable[None]]) -> None:
    """Run several watches; the first error cancels the rest and is raised."""
    tasks = [asyncio.ensure_future(w) for w in watches]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def run_watched(soak: Awaitable[T], watch: Awaitable[None] | None) -> T:
    """Run ``soak`` while ``watch`` runs beside it; a watch error stops the soak.

    The soak is cancelled and awaited before the watch's error is raised, so
    the caller can move the arms without the soak still streaming targets.
    With no ``watch`` this is ``await soak``.
    """
    if watch is None:
        return await soak
    soak_task = asyncio.ensure_future(soak)
    watch_task = asyncio.ensure_future(watch)
    try:
        await asyncio.wait({soak_task, watch_task}, return_when=asyncio.FIRST_COMPLETED)
        if soak_task.done():
            return soak_task.result()
        soak_task.cancel()
        await asyncio.gather(soak_task, return_exceptions=True)
        watch_task.result()
        raise RuntimeError("grip watch stopped without an error")
    finally:
        for task in (soak_task, watch_task):
            task.cancel()
        await asyncio.gather(soak_task, watch_task, return_exceptions=True)


def check_payload_kg(mass: float) -> float:
    """Refuse a ``--payload-kg`` outside 0 to the gravity model's limit (kg).

    Checked before bring-up, so a typo in the panel's field fails the run
    before any motor is enabled rather than after the grasp.
    """
    if not (math.isfinite(mass) and 0.0 <= mass <= MAX_PAYLOAD_KG):
        raise SystemExit(
            f"--payload-kg must be between 0 and {MAX_PAYLOAD_KG:g} kg, got {mass:g}."
        )
    return mass


def apply_grasp_payload(robot: Axol, side: str, payload_kg: float) -> None:
    """Add the item one gripper just closed on to the gravity model.

    A point mass at the fingertips (``GRIPPER_TIP_OFFSET``), from the next
    control cycle on. ``0`` leaves the model as it is. Not persisted: it ends
    with this process, and the hold ``rom.disable`` inherits is at home, where
    the item hangs under the wrist and loads no joint.
    """
    if payload_kg <= 0.0:
        return
    robot.set_payload(side, payload_kg, GRIPPER_TIP_OFFSET)
    print(
        f"{side.capitalize()} gripper: {payload_kg:g} kg item added to the gravity model."
    )


def parse_joints(spec: str | None) -> set[Joint]:
    """Parse a comma-separated joint spec into a set of joints to sweep.

    ``None`` or empty selects every joint. Names match the joint enum values
    (e.g. ``shoulder_1``, ``elbow``, ``gripper``).
    """
    if not spec:
        return set(Joint)
    by_value = {j.value: j for j in Joint}
    selected: set[Joint] = set()
    for raw in spec.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name not in by_value:
            valid = ", ".join(by_value)
            raise SystemExit(f"Unknown joint '{name}'. Valid joints: {valid}")
        selected.add(by_value[name])
    return selected or set(Joint)


# Per-motor deadline for the pre-flight presence probe. A live motor answers a
# status read within a few milliseconds; the Damiao driver's own retries span
# ~1 s, so this bounds an absent motor to about the same.
PROBE_TIMEOUT = 1.5  # seconds


async def probe_bus_joints(channel: str, joints: Iterable[Joint]) -> set[Joint]:
    """Return the subset of ``joints`` whose motor answers on ``channel``.

    Read-only: one status read per motor (the same request the dashboard's
    idle survey uses), so it is safe on a robot in any state — including
    one still holding from a previous session. The bus is opened and
    closed around the reads so the realtime core can take the interface
    over afterwards.
    """
    bus = CanBus(channel)
    await bus.start()
    try:
        motors = {joint: Motor(bus, joint) for joint in joints}

        async def answers(joint: Joint, motor: Motor) -> Joint | None:
            try:
                await asyncio.wait_for(motor.get_error_code(), PROBE_TIMEOUT)
            except (MotorError, asyncio.TimeoutError, OSError):
                return None
            return joint

        found = await asyncio.gather(*(answers(j, m) for j, m in motors.items()))
    finally:
        await bus.close()
    return {joint for joint in found if joint is not None}


def resolve_bus_joints(
    selected: set[Joint],
    on_bus: set[Joint],
    candidates: set[Joint],
    side: str,
) -> set[Joint]:
    """Decide which of one arm's motors a run brings up, given the probe.

    ``candidates`` are the joints the arm could carry (all eight, or seven
    on the gripperless SKU); ``on_bus`` is the subset that answered. Every
    selected joint must have answered. Unselected joints that did not answer
    are dropped from the arm (a partial bench arm), and every joint that
    did answer is kept so an attached-but-unselected joint is still brought
    up and held at home rather than left unpowered. A full-robot selection
    therefore requires the whole arm.

    Raises:
        SystemExit: Naming the selected joints missing from the bus.
    """
    missing = [j for j in Joint if j in selected & candidates and j not in on_bus]
    if missing:
        names = ", ".join(j.value for j in missing)
        raise SystemExit(
            f"Cannot start: the {side} arm's {names} did not answer on the bus. "
            "Every selected joint must be powered and connected — check power "
            "and CAN wiring, or deselect the joints that are not attached."
        )
    if not on_bus:
        raise SystemExit(f"Cannot start: no motors answered on the {side} arm's bus.")
    return set(on_bus)


# Gains for a partial arm off the robot: the soft end of the stiffness
# slider — the hand-guidable gains (wrist_2 25/1.5, wrist_3 25/0.9, see
# ``_SOFT_GAINS`` in robot/config.py), damping-ratio-consistent with the tuned
# set. The production gains (wrist_2 130/2.25) vibrate heavily on a wrist kit
# clamped to a bench: firmware kd on the Damiao wrists already sits at the
# edge of a unit-dependent buzz on the robot (kd=5 buzzes at 110 Hz), and a
# rigid mount with none of the arm's compliance behind the stator moves that
# edge down. A bench sweep only has to show the joint tracks through its
# range; the soft gains do that without exciting anything.
BENCH_STIFFNESS = 0.0
_NO_FRICTION = FrictionParams(fc=0.0, k=0.0, fv=0.0, fo=0.0)


def bench_config(config: AxolConfig) -> AxolConfig:
    """Plain-PD gains for a partial arm that is not mounted on the robot.

    Every arm joint gets :data:`BENCH_STIFFNESS` (the soft, hand-guidable
    ``kp`` / ``kd``) and loses every model-based feedforward, all of which
    assume the full arm on the robot: gravity (``mass = 0`` — the model
    computes it for the robot's mounting orientation, which a bench kit is
    not in), friction (zeroed; the tanh compensator was fit on the full
    joint chain), inertia (``j_eff = 0``) and host damping (``kd_host = 0``,
    whose pose schedule reads the same inertia model). What remains is the
    core's trapezoid tracker driving the firmware PD — enough to sweep a
    joint through its range and see that it actuates. The gripper is
    unchanged (it is position/force controlled, not impedance).
    """

    def plain_pd(arm: ArmConfig) -> ArmConfig:
        return replace(
            arm,
            **{
                j.value: replace(
                    getattr(arm, j.value),
                    friction=_NO_FRICTION,
                    kd_host=0.0,
                    j_eff=0.0,
                    mass=0.0,
                )
                for j in ARM_JOINTS
            },
        )

    return replace(
        config,
        left=plain_pd(config.left),
        right=plain_pd(config.right),
        left_stiffness=BENCH_STIFFNESS,
        right_stiffness=BENCH_STIFFNESS,
    )


def is_bench_run(
    arm_joints: dict[str, set[Joint] | None], candidates: set[Joint]
) -> bool:
    """Whether any arm in the run is partial — *arm joints* missing from its bus.

    A partial arm cannot be on the robot, so it gets :func:`bench_config`.
    The rule is the bus probe, not the ``--joints`` selection: a joint
    subset swept on a fully populated arm is still the robot, and its held
    joints need the production gains and gravity feedforward.

    Only the seven arm joints count. The gripper says nothing about the
    mounting — a mounted arm whose gripper is unpowered, missing, or simply
    not fitted must keep the production gains: soft PD with no gravity
    feedforward would let its held shoulders sag.
    """
    arm_candidates = candidates & set(ARM_JOINTS)
    return any(
        joints is not None and (joints & set(ARM_JOINTS)) != arm_candidates
        for joints in arm_joints.values()
    )


def home_pose() -> np.ndarray:
    return np.zeros(NUM_JOINTS, dtype=np.float32)


async def _stream(
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
) -> None:
    """Ship one target pair to the core, refusing to keep "sweeping" limp arms.

    Once the core has gone limp (loss-of-trust fault: a silent motor)
    ``Axol.motion_control`` streams gravity comp instead of tracking, so the
    arms would hang weightless while this script kept announcing sweeps. Stop
    the run instead; the operator hand-guides the arms to rest.
    """
    limp = robot.limp
    if limp is not None:
        raise CoreLimp(limp)
    await robot.motion_control(left=left_q, right=right_q)


async def hold_pose(
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
    seconds: float,
) -> None:
    """Hold a pose for ``seconds`` while keeping the command stream alive.

    The core's watchdog would hold the last target on its own (tracker
    converged, damping live), but streaming through the pause keeps every
    hold identical to the moving segments — same cadence, same gravity
    refresh — and surfaces a limp core immediately rather than at the next
    sweep.
    """
    dt = 1.0 / CONTROL_RATE_HZ
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        await _stream(robot, left_q, right_q)
        await asyncio.sleep(dt)


async def _stream_hold_forever(
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
) -> None:
    """Stream a static hold until cancelled (see :func:`hold_pose`)."""
    dt = 1.0 / CONTROL_RATE_HZ
    while True:
        await _stream(robot, left_q, right_q)
        await asyncio.sleep(dt)


async def move_grippers(
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
    left_grip: float,  # normalized [0, 1] — 0 closed, 1 open
    right_grip: float,  # normalized [0, 1] — 0 closed, 1 open
    speed: float,  # normalized [0, 1] per second
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly drive each gripper to a normalized target, same as teleop.

    The gripper is pure position control: we just command the [0, 1] target and
    let the POSITION_FORCE controller track it, capping force at the gripper's
    ``torque_limit`` (so a closed grasp simply holds at that torque). This
    smoothsteps the command from its current value to the target so the motion
    is gradual; the arm joints are held at ``left_q`` / ``right_q``.
    """
    gripper_index = JOINT_INDEX[Joint.GRIPPER]
    left = left_q.copy()
    right = right_q.copy()
    l0 = float(left[gripper_index])
    r0 = float(right[gripper_index])

    max_delta = max(abs(left_grip - l0), abs(right_grip - r0))
    duration = max(max_delta / speed, 0.1)  # seconds
    dt = 1.0 / CONTROL_RATE_HZ  # seconds
    start_time = time.monotonic()
    while True:
        progress = min((time.monotonic() - start_time) / duration, 1.0)
        smooth = progress * progress * (3.0 - 2.0 * progress)
        left[gripper_index] = l0 + (left_grip - l0) * smooth
        right[gripper_index] = r0 + (right_grip - r0) * smooth
        await _stream(robot, left, right)
        if progress >= 1.0:
            break
        await asyncio.sleep(dt)
    return left, right


async def sweep_to_target(
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
    left_target: np.ndarray,  # rad
    right_target: np.ndarray,  # rad
    speed: float,  # rad/s
    pause: float,  # seconds
) -> tuple[np.ndarray, np.ndarray]:
    await sweep_unchecked(robot, left_q, right_q, left_target, right_target, speed)
    # Keep streaming through the waypoint pause (see hold_pose).
    await hold_pose(robot, left_target, right_target, pause)
    return left_target.copy(), right_target.copy()


async def sweep_unchecked(
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
    left_target: np.ndarray,  # rad
    right_target: np.ndarray,  # rad
    speed: float,  # rad/s
) -> None:
    max_joint_delta = max(
        float(np.max(np.abs(left_target - left_q))),
        float(np.max(np.abs(right_target - right_q))),
    )
    duration = max(max_joint_delta / speed, 0.1)  # seconds
    dt = 1.0 / CONTROL_RATE_HZ  # seconds
    start_time = time.monotonic()
    while True:
        elapsed = time.monotonic() - start_time
        progress = min(elapsed / duration, 1.0)
        smooth = progress * progress * (3.0 - 2.0 * progress)
        await _stream(
            robot,
            (left_q * (1 - smooth) + left_target * smooth).astype(np.float32),
            (right_q * (1 - smooth) + right_target * smooth).astype(np.float32),
        )
        if progress >= 1.0:
            break
        await asyncio.sleep(dt)


def with_joint(
    q: np.ndarray,  # rad
    joint: Joint,
    value: float,  # rad
) -> np.ndarray:
    out = q.copy()
    out[JOINT_INDEX[joint]] = value
    return out


async def sweep_joint_range(
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
    joint: Joint,
    arm: str,
    waypoints: list[float],  # rad
    label: str,
    speed: float,  # rad/s
    pause: float,  # seconds
    home_value: float = 0.0,  # rad
) -> tuple[np.ndarray, np.ndarray]:
    print(f"  {label}  {[round(w, 3) for w in waypoints]} → {round(home_value, 3)}")
    for value in waypoints:
        left_target = (
            with_joint(left_q, joint, value)
            if arm in ("both", "left")
            else left_q.copy()
        )
        right_target = (
            with_joint(right_q, joint, value)
            if arm in ("both", "right")
            else right_q.copy()
        )
        left_q, right_q = await sweep_to_target(
            robot,
            left_q,
            right_q,
            left_target,
            right_target,
            speed,
            pause,
        )
    left_target = (
        with_joint(left_q, joint, home_value)
        if arm in ("both", "left")
        else left_q.copy()
    )
    right_target = (
        with_joint(right_q, joint, home_value)
        if arm in ("both", "right")
        else right_q.copy()
    )
    left_q, right_q = await sweep_to_target(
        robot,
        left_q,
        right_q,
        left_target,
        right_target,
        speed,
        pause,
    )
    return left_q, right_q


async def run_rom_cycle(
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
    speed: float,  # rad/s
    pre_pose_speed: float,  # rad/s
    pause: float,  # seconds
    shoulder3_mirror: bool,
    present: set[Joint] = FULL_JOINT_SET,
    run_left: bool = True,
    run_right: bool = True,
    sweep_gripper: bool = False,
    on_step: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep the selected joints through their ranges on the selected arms.

    Only joints in ``present`` are moved; every other joint stays at its
    current value. ``run_left`` / ``run_right`` gate which arm each mirrored
    sweep drives. Pre-poses that reposition a helper joint (shoulder_1 before
    shoulder_3, elbow before the wrists) are skipped when that joint is not
    selected.

    When ``sweep_gripper`` is set the gripper is cycled through its full
    open↔close range at the end (holding nothing). This is left off for a
    grasp run, where the gripper is instead clamped on the item.

    ``on_step`` is called with a short label (``"WRIST 2 (right)"``) as each
    sweep starts, so the camera check can say what the arms were doing when a
    camera stopped.
    """
    arm_sel = "both" if run_left and run_right else ("left" if run_left else "right")

    def mark(label: str) -> None:
        if on_step is not None:
            on_step(f"{label} ({arm_sel})")

    async def step(
        joint: Joint,
        left_val: float,  # rad
        right_val: float,  # rad
        spd: float = speed,  # rad/s
    ) -> None:
        nonlocal left_q, right_q
        left_target = with_joint(left_q, joint, left_val) if run_left else left_q.copy()
        right_target = (
            with_joint(right_q, joint, right_val) if run_right else right_q.copy()
        )
        left_q, right_q = await sweep_to_target(
            robot,
            left_q,
            right_q,
            left_target,
            right_target,
            spd,
            pause,
        )

    # Shoulder_1 limits are mirrored across arms: the right arm's range is the
    # negation of the left's, so sweep both arms simultaneously in mirror.
    if Joint.SHOULDER_1 in present:
        s1_left_low, s1_left_high = SHOULDER_1_LEFT_LIMITS
        print(
            f"  SHOULDER_1  ({arm_sel}, mirrored)  "
            f"[{round(s1_left_high, 3)}, {round(s1_left_low, 3)}] → 0"
        )
        mark("SHOULDER 1")
        for value in (s1_left_high, s1_left_low, 0.0):
            await step(Joint.SHOULDER_1, value, -value)

    if Joint.SHOULDER_2 in present:
        _, right_high = SHOULDER_2_RIGHT_LIMITS
        left_low, _ = SHOULDER_2_LEFT_LIMITS
        print(
            f"  SHOULDER_2  ({arm_sel})  → [{round(left_low, 3)}, {round(right_high, 3)}] → 0"
        )
        mark("SHOULDER 2")
        await step(Joint.SHOULDER_2, left_low, right_high)
        await step(Joint.SHOULDER_2, 0.0, 0.0)

    if Joint.SHOULDER_3 in present:
        # The forward pre-pose uses shoulder_1; skip it when shoulder_1 is
        # not selected and sweep shoulder_3 in place instead.
        s3_prepose = Joint.SHOULDER_1 in present
        if s3_prepose:
            print(
                f"  SHOULDER_3 pre-pose: arms forward "
                f"{round(math.degrees(SHOULDER_PRE_POSE_ANGLE), 1)}°"
            )
            mark("SHOULDER 3 pre-pose")
            await step(
                Joint.SHOULDER_1,
                -SHOULDER_PRE_POSE_ANGLE,
                SHOULDER_PRE_POSE_ANGLE,
                pre_pose_speed,
            )
        low, high = LIMITS[Joint.SHOULDER_3]
        print(f"  SHOULDER_3  ({arm_sel} fwd)  [{round(low, 3)}, {round(high, 3)}] → 0")
        shoulder3_left_low = low if shoulder3_mirror else -low
        shoulder3_left_high = high if shoulder3_mirror else -high
        mark("SHOULDER 3")
        await step(Joint.SHOULDER_3, shoulder3_left_low, -low)
        await step(Joint.SHOULDER_3, shoulder3_left_high, -high)
        await step(Joint.SHOULDER_3, 0.0, 0.0)
        if s3_prepose:
            await step(Joint.SHOULDER_1, 0.0, 0.0, pre_pose_speed)

    if Joint.ELBOW in present:
        _, elbow_left_high = ELBOW_LEFT_LIMITS
        elbow_right_low, _ = ELBOW_RIGHT_LIMITS
        print(
            f"  ELBOW       ({arm_sel})  "
            f"[{round(elbow_right_low, 3)}, {round(elbow_left_high, 3)}] → 0"
        )
        mark("ELBOW")
        await step(Joint.ELBOW, elbow_left_high, elbow_right_low)
        await step(Joint.ELBOW, 0.0, 0.0)

    # The wrists are swept with the elbows bent to 90° so they clear the body;
    # skip that pre-pose (and its return) when the elbow is not selected.
    wrist_joints = [
        j for j in (Joint.WRIST_1, Joint.WRIST_2, Joint.WRIST_3) if j in present
    ]
    elbow_prepose = Joint.ELBOW in present and bool(wrist_joints)
    if elbow_prepose:
        print("  Pre-pose: elbows at 90°")
        mark("elbows to 90°")
        await step(Joint.ELBOW, +WRIST_TEST_ELBOW_ANGLE, -WRIST_TEST_ELBOW_ANGLE)

    for wrist in wrist_joints:
        low, high = LIMITS[wrist]
        label = f"{wrist.value.replace('_', ' ').upper():<11} ({arm_sel})"
        mark(wrist.value.replace("_", " ").upper())
        left_q, right_q = await sweep_joint_range(
            robot,
            left_q,
            right_q,
            wrist,
            arm_sel,
            [high, low],
            label,
            speed,
            pause,
        )

    if elbow_prepose:
        mark("elbows back")
        await step(Joint.ELBOW, 0.0, 0.0)

    # Gripper full range of motion (normalized 1 = open, 0 = closed). Only when
    # not grasping an item; the position-force controller caps speed and torque,
    # so closing on nothing simply drives gently to the closed stop.
    if sweep_gripper and Joint.GRIPPER in present:
        print(f"  GRIPPER     ({arm_sel})  open ↔ close")
        mark("GRIPPER")
        await step(Joint.GRIPPER, 0.0, 0.0)
        await step(Joint.GRIPPER, 1.0, 1.0)

    return left_q, right_q


async def return_home(robot: Axol | Mantis) -> None:
    """Ease the arms back to home from their current pose, keeping the grippers shut.

    Used to bring the robot to a safe home position while it stays clamped on
    the item. The grippers are left exactly where they are (still grasping) and
    the motors stay enabled; ``rom.disable`` releases the item afterwards.
    """
    gripper_i = JOINT_INDEX[Joint.GRIPPER]
    cur_left, cur_right = await robot.get_positions()
    cur_left = home_pose() if cur_left is None else cur_left
    cur_right = home_pose() if cur_right is None else cur_right
    home_left = home_pose()
    home_right = home_pose()
    home_left[gripper_i] = cur_left[gripper_i]
    home_right[gripper_i] = cur_right[gripper_i]
    print("Returning home (still holding the item) ...")
    await sweep_unchecked(
        robot, cur_left, cur_right, home_left, home_right, speed=AXOL_HOME_SPEED
    )


async def _confirm(
    instruction: str,
    web_prompts: bool,
    robot: Axol | Mantis,
    left_q: np.ndarray,  # rad
    right_q: np.ndarray,  # rad
) -> None:
    """Block until the operator confirms a hands-on step, streaming the hold.

    The operator is touching the robot during these steps (placing the item in
    a gripper), so the current pose keeps streaming while we wait (see
    hold_pose).

    ``--web-prompts``: emit a ``[prompt]`` marker the dashboard turns into a
    Continue button, then block until it writes a line to our stdin. Otherwise
    fall back to an ordinary tty ``input()`` prompt. A closed stdin (EOF, e.g.
    the run is being stopped) unblocks and returns so teardown can proceed.
    """
    hold = asyncio.ensure_future(_stream_hold_forever(robot, left_q, right_q))
    try:
        if web_prompts:
            print(f"{PROMPT_MARKER} {instruction}", flush=True)
            await asyncio.to_thread(sys.stdin.readline)
        else:
            await asyncio.to_thread(input, f"{instruction} Press Enter to continue ...")
    finally:
        hold.cancel()
        try:
            await hold
        except asyncio.CancelledError:
            pass


async def release_items(
    robot: Axol | Mantis, sides: Iterable[str], web_prompts: bool
) -> None:
    """Open each gripper in ``sides`` once the operator is ready to catch."""
    gripper_i = JOINT_INDEX[Joint.GRIPPER]
    left_q = home_pose()
    right_q = home_pose()
    for side in ("right", "left"):
        if side not in sides:
            continue
        await _confirm(
            f"Get ready to catch the item, then open the {side.upper()} gripper.",
            web_prompts,
            robot,
            left_q,
            right_q,
        )
        left_q, right_q = await move_grippers(
            robot,
            left_q,
            right_q,
            1.0 if side == "left" else left_q[gripper_i],
            1.0 if side == "right" else right_q[gripper_i],
            GRIPPER_SPEED,
        )


async def _positions(robot: Axol | Mantis) -> tuple[np.ndarray, np.ndarray]:
    """Measured positions as (left, right); an absent arm reports home."""
    left, right = await robot.get_positions()
    return (
        home_pose() if left is None else left,
        home_pose() if right is None else right,
    )


async def run_axol(
    present: set[Joint] = FULL_JOINT_SET,
    no_left: bool = False,
    no_right: bool = False,
    web_prompts: bool = False,
    capture: bool = True,
    left_channel: str = CAN_LEFT,
    right_channel: str = CAN_RIGHT,
    target: str = "axol",
    payload_kg: float = DEFAULT_PAYLOAD_KG,
    duration_min: float = DEFAULT_DURATION_MIN,
    camera_check: bool = False,
    ignore_push_check: bool = False,
) -> None:
    """Run the ROM soak; with ``camera_check``, stream the cameras throughout.

    The camera report is printed on every way out: the soak finishing, a stop
    (Ctrl-C, or the control panel's SIGINT), a camera stop, and any error. The
    normal, interrupted and camera-stop paths report before returning home, so
    the panel's stop grace period never cuts the report off.

    Raises:
        SystemExit: The camera check failed, however the run ended.
    """
    cameras = None
    if camera_check:
        from ..zed.stream_check import CameraStreamCheck

        cameras = CameraStreamCheck()
    try:
        await _run_axol(
            present=present,
            no_left=no_left,
            no_right=no_right,
            web_prompts=web_prompts,
            capture=capture,
            left_channel=left_channel,
            right_channel=right_channel,
            target=target,
            payload_kg=payload_kg,
            duration_min=duration_min,
            cameras=cameras,
            ignore_push_check=ignore_push_check,
        )
    finally:
        if cameras is not None:
            await asyncio.to_thread(cameras.finish)
    failure = cameras.failure if cameras is not None else None
    if failure is not None:
        raise SystemExit(
            f"Test failed: {failure} Check the camera cables at the wrists, then "
            "run the test again."
        )


async def _run_axol(
    present: set[Joint],
    no_left: bool,
    no_right: bool,
    web_prompts: bool,
    capture: bool,
    left_channel: str,
    right_channel: str,
    target: str,
    payload_kg: float,
    duration_min: float,
    cameras: "CameraStreamCheck | None",
    ignore_push_check: bool,
) -> None:
    run_left = not no_left
    run_right = not no_right

    def note(label: str) -> None:
        if cameras is not None:
            cameras.note_step(label)

    async def report_cameras() -> None:
        if cameras is not None:
            await asyncio.to_thread(cameras.finish)

    print(f"=== ROM TEST — {target.upper()} ===")
    print("Make sure the area is clear.")
    arms_desc = (
        "both arms"
        if run_left and run_right
        else ("left arm" if run_left else "right arm")
    )
    joints_desc = (
        "all joints"
        if present == set(Joint)
        else ", ".join(j.value for j in Joint if j in present)
    )
    print(f"Running {arms_desc}  |  joints: {joints_desc}\n")
    if cameras is not None:
        await asyncio.to_thread(cameras.start)
        note("getting ready")

    # The gripper type comes from the robot's settings, like every other
    # command (rom.disable included): it sets the close direction and stroke
    # the enable-time calibration expects, and a calibration saved under the
    # wrong type is refused by the next command that reads it.
    config = AxolConfig(
        left_stiffness=1.0, right_stiffness=1.0, gripper=resolve_gripper()
    )
    # The sides whose gripper clamps the item for the soak (see the module
    # docstring): every running Axol arm whose gripper is on the bus,
    # whatever ``--joints`` selects. Mantis grippers are handheld and only
    # sweep open/close.
    grasp_sides: list[str] = []
    bench = False
    # Production control path: the Rust core owns the buses and runs the
    # 240 Hz loop; this script only streams targets (see the module docstring).
    robot: Axol | Mantis
    if target == "mantis":
        # Grippers-only core on the Mantis buses; the seven arm joints per
        # side are virtual (they latch the streamed targets), so the sweep
        # helpers run unchanged and only the gripper physically moves.
        robot = Mantis(
            config=config,
            left_channel=None if no_left else left_channel,
            right_channel=None if no_right else right_channel,
        )
    else:
        # Bring up exactly the motors that are on each bus (see the module
        # docstring): every selected joint must answer the probe; an
        # unselected one that does not is a joint this bench arm simply
        # does not have.
        candidates = {j for j in Joint if config.has_gripper or j != Joint.GRIPPER}
        arm_joints: dict[str, set[Joint] | None] = {"left": None, "right": None}
        for side, channel, run in (
            ("left", left_channel, run_left),
            ("right", right_channel, run_right),
        ):
            if not run:
                continue
            on_bus = await probe_bus_joints(channel, candidates)
            arm_joints[side] = resolve_bus_joints(present, on_bus, candidates, side)
            skipped = [j.value for j in Joint if j in candidates and j not in on_bus]
            if skipped:
                print(
                    f"{side.capitalize()} arm: {', '.join(skipped)} not on the bus — "
                    "treating as absent (never enabled). Make sure these joints "
                    "really are not attached."
                )
        # A partial arm is off the robot (a bench kit): the production gains
        # and model feedforwards do not apply there — see bench_config.
        grasp_sides = [
            side
            for side in ("left", "right")
            if arm_joints[side] is not None and Joint.GRIPPER in arm_joints[side]
        ]
        bench = is_bench_run(arm_joints, candidates)
        if bench:
            config = bench_config(config)
            print(
                "Partial arm — bench gains: soft PD "
                f"(stiffness {BENCH_STIFFNESS:g}), no gravity/friction/inertia/"
                "host-damping feedforward."
            )
        # Raised grasp force is only needed to hold the item; a gripper that
        # holds nothing keeps the default (gentle) torque cap.
        for side in grasp_sides:
            getattr(config, side).gripper.torque_limit = GRIPPER_TORQUE_LIMIT
        if grasp_sides:
            print(f"Item: {payload_kg:g} kg per gripper ({', '.join(grasp_sides)}).")
        robot = Axol(
            config=config,
            left_channel=None if no_left else left_channel,
            right_channel=None if no_right else right_channel,
            left_joints=arm_joints["left"],
            right_joints=arm_joints["right"],
        )
    # Built before the motors are enabled: it takes long enough to stall the
    # target stream.
    gravity = None if bench or target == "mantis" else GravityCompensator(config)
    await robot.enable()
    print("Motors enabled (realtime core armed).")

    # The logger samples the motor caches, which the core's telemetry fills.
    logger = TelemetryCsvLogger(robot, "rom") if capture else None
    if logger is not None:
        logger.start()

    # Settle for 2 s at the measured pose (Axol.enable already primed the
    # core with one gravity-compensated hold there).
    settle_left, settle_right = await _positions(robot)
    await hold_pose(robot, settle_left, settle_right, 2.0)

    closed_left_q: np.ndarray | None = None
    closed_right_q: np.ndarray | None = None

    def home_with_grippers_closed() -> tuple[np.ndarray, np.ndarray]:
        assert closed_left_q is not None and closed_right_q is not None
        return closed_left_q.copy(), closed_right_q.copy()

    # Only meaningful on a grasp run, where a gripper is holding an item: on a
    # normal soak completion or Ctrl-C the motors are left enabled so the grasp
    # is kept and ``rom.disable`` can release it later. A run with no gripper
    # holds nothing, so the motors are always disabled in the finally block.
    grasp = bool(grasp_sides)
    # A selected gripper that holds nothing (Mantis) sweeps open and closed.
    sweep_gripper = Joint.GRIPPER in present and not grasp
    # The item's mass only goes into the gravity model on a mounted arm: a
    # bench kit runs with gravity off (see bench_config).
    model_payload = 0.0 if bench else payload_kg
    keep_enabled = False
    grip_lost: GripLost | None = None
    motor_failed: TorqueCheckFailed | UnevenPush | None = None
    push_ignored: UnevenPush | None = None
    released = False

    try:
        gripper_i = JOINT_INDEX[Joint.GRIPPER]

        # Ease the arms from wherever they actually are to home before anything
        # else, with the grippers open (1.0). The first motion_control would
        # otherwise command home as a single stiff (s=1) impedance setpoint and
        # snap the arms there; sweep_unchecked ramps them in with a smoothstep
        # trajectory instead.
        home = home_pose()
        cur_left, cur_right = await _positions(robot)
        ready_left = home.copy()
        ready_right = home.copy()
        ready_left[gripper_i] = 1.0
        ready_right[gripper_i] = 1.0
        print("Easing to home position (grippers open) ...")
        await sweep_unchecked(
            robot, cur_left, cur_right, ready_left, ready_right, speed=AXOL_HOME_SPEED
        )
        left_q, right_q = ready_left, ready_right

        # Grasp the item in every gripper on the bus, whatever joints are
        # selected (see the module docstring).
        if grasp:
            if "right" in grasp_sides:
                await _confirm(
                    "Position the item in the RIGHT gripper, then close it.",
                    web_prompts,
                    robot,
                    left_q,
                    right_q,
                )
                left_q, right_q = await move_grippers(
                    robot, left_q, right_q, left_q[gripper_i], 0.0, GRIPPER_SPEED
                )
                apply_grasp_payload(robot, "right", model_payload)
            if "left" in grasp_sides:
                await _confirm(
                    "Position the item in the LEFT gripper, then close it.",
                    web_prompts,
                    robot,
                    left_q,
                    right_q,
                )
                left_q, right_q = await move_grippers(
                    robot, left_q, right_q, 0.0, right_q[gripper_i], GRIPPER_SPEED
                )
                apply_grasp_payload(robot, "left", model_payload)
            print("Grippers closed.")

        closed_left_q = left_q.copy()
        closed_right_q = right_q.copy()

        print("Starting ROM test in 5 s ...")
        grip_watch: GripWatch | None = None
        if grasp:
            await hold_pose(robot, left_q, right_q, 5.0 - GRIP_HOLD_SAMPLE_SECONDS)
            sides = grasp_sides
            grip_watch = GripWatch(
                await measure_grip_hold(robot, left_q, right_q, sides)
            )
            for side in sides:
                hold = grip_watch.hold_nm.get(side)
                if hold is None:
                    print(
                        f"{side.capitalize()} gripper holds almost no torque, so "
                        "the test can't tell if it lets go."
                    )
        else:
            await hold_pose(robot, left_q, right_q, 5.0)

        async def check_motors(
            sampler: TorqueSampler,
            pushes: PushSampler,
            left_q: np.ndarray,  # rad
            right_q: np.ndarray,  # rad
        ) -> None:
            def judge():
                return sampler.readings(), pushes.readings()

            fit = asyncio.ensure_future(asyncio.to_thread(judge))
            while not fit.done():
                await _stream(robot, left_q, right_q)
                await asyncio.wait({fit}, timeout=1.0 / CONTROL_RATE_HZ)
            readings, push_readings = fit.result()
            print_readings(readings)
            print_push_readings(push_readings)
            if any(not r.ok for r in readings):
                raise TorqueCheckFailed(readings)
            if any(not r.ok for r in push_readings):
                uneven = UnevenPush(push_readings)
                if not ignore_push_check:
                    raise uneven
                nonlocal push_ignored
                push_ignored = uneven
                print(f"{uneven} The push check is ignored, so the test continues.")

        async def read_state() -> tuple[
            tuple[np.ndarray | None, np.ndarray | None],
            tuple[np.ndarray | None, np.ndarray | None],
        ]:
            return await robot.get_positions(), await robot.get_torques()

        async def soak_cycles() -> tuple[np.ndarray, np.ndarray, int]:
            left_q, right_q = home_with_grippers_closed()
            deadline = (
                time.monotonic() + duration_min * 60.0 if duration_min > 0 else math.inf
            )
            cycle = 0

            while time.monotonic() < deadline:
                cycle += 1
                remaining = deadline - time.monotonic()
                left = (
                    f"{remaining / 60:.1f} min remaining"
                    if math.isfinite(remaining)
                    else "runs until stopped"
                )
                print(f"\n--- Cycle {cycle}  ({left}) ---")
                note(f"cycle {cycle}, starting")

                left_q, right_q = home_with_grippers_closed()

                sampler: TorqueSampler | None = None
                sampling: asyncio.Future[None] | None = None
                pushes: PushSampler | None = None
                if cycle == 1 and gravity is not None:
                    sides = [
                        side
                        for side, run in (("left", run_left), ("right", run_right))
                        if run
                    ]
                    for side in sides:
                        if side in grasp_sides and model_payload > 0.0:
                            gravity.set_payload(
                                model_payload,
                                GRIPPER_TIP_OFFSET,
                                is_left=side == "left",
                            )
                    sampler = TorqueSampler(gravity, read_state, sides)
                    sampling = asyncio.ensure_future(sampler.run())
                    pushes = PushSampler(sides, robot.corrected_motors)
                    robot.add_state_listener(pushes)
                try:
                    left_q, right_q = await run_rom_cycle(
                        robot,
                        left_q,
                        right_q,
                        speed=AXOL_SPEED,
                        pre_pose_speed=AXOL_PRE_POSE_SPEED,
                        pause=AXOL_WAYPOINT_PAUSE,
                        shoulder3_mirror=False,
                        present=present,
                        run_left=run_left,
                        run_right=run_right,
                        sweep_gripper=sweep_gripper,
                        on_step=lambda label, c=cycle: note(f"cycle {c}, {label}"),
                    )
                finally:
                    if pushes is not None:
                        robot.remove_state_listener(pushes)
                    if sampling is not None:
                        sampling.cancel()
                        (stopped,) = await asyncio.gather(
                            sampling, return_exceptions=True
                        )
                        if isinstance(stopped, Exception):
                            print(f"The torque check stopped early: {stopped}")

                print(f"\nCycle {cycle} complete.")
                if sampler is not None and pushes is not None:
                    note(f"cycle {cycle}, motor check")
                    await check_motors(sampler, pushes, left_q, right_q)
                if time.monotonic() < deadline:
                    note(f"cycle {cycle}, pause between cycles")
                    print(f"Waiting {CYCLE_PAUSE}s ...")
                    await hold_pose(robot, left_q, right_q, CYCLE_PAUSE)
            return left_q, right_q, cycle

        watches: list[Awaitable[None]] = []
        if grip_watch is not None and grip_watch.watching:
            watches.append(watch_grips(robot, grip_watch))
        if cameras is not None and cameras.running:
            watches.append(watch_cameras(cameras))
        left_q, right_q, cycle = await run_watched(
            soak_cycles(), watch_all(watches) if watches else None
        )

        print(f"\n2-hour soak complete — {cycle} cycle(s) finished.")

        await report_cameras()
        print("Returning to home position ...")
        home_left, home_right = home_with_grippers_closed()
        left_q, right_q = await sweep_to_target(
            robot,
            left_q,
            right_q,
            home_left,
            home_right,
            AXOL_HOME_SPEED,
            AXOL_WAYPOINT_PAUSE,
        )

        # On a grasp run, leave the robot holding the item with the
        # motors enabled; the operator runs rom.disable to open the grippers and
        # retrieve it. Otherwise there is nothing to hold and we disable.
        keep_enabled = grasp

    except (KeyboardInterrupt, asyncio.CancelledError):
        await report_cameras()
        if robot.limp is not None:
            print(f"\nInterrupted — core is limp ({robot.limp}); not moving.")
        else:
            if grasp:
                print("\nInterrupted — returning home, keeping the item gripped ...")
            else:
                print("\nInterrupted — returning home ...")
            await return_home(robot)
            keep_enabled = grasp

    except CoreLimp as exc:
        print(
            f"\nRealtime core went limp ({exc}) — the arms are in gravity comp "
            "and will not track. Hand-guide them to rest; the run is over."
        )

    except CameraStopped:
        # The camera check already printed which camera stopped.
        print("\nA camera stopped streaming. Stopping the test.")
        await report_cameras()
        if robot.limp is None:
            if grasp:
                print("Returning home, keeping the item gripped ...")
            else:
                print("Returning home ...")
            await return_home(robot)
            keep_enabled = grasp

    except GripLost as exc:
        grip_lost = exc
        print(f"\n{exc} Stopping the test.")
        if robot.limp is None:
            await return_home(robot)
            keep_enabled = grasp

    except (TorqueCheckFailed, UnevenPush) as exc:
        motor_failed = exc
        print(f"\n{exc} Stopping the test.")
        await report_cameras()
        if robot.limp is None:
            # Until every item is out, a stop must leave the grippers holding.
            keep_enabled = grasp
            await return_home(robot)
            await release_items(robot, grasp_sides, web_prompts)
            keep_enabled = False
            released = robot.limp is None

    finally:
        if logger is not None:
            await logger.stop()
        if robot.limp is not None:
            # Leaves the arms limp (kp = 0, gravity feedforward) — never a
            # torque-off, and never a hold the operator can't move.
            await robot.disable()
            print("Arms left limp (gravity comp) — hand-guide them to rest.")
        elif keep_enabled:
            await robot.disconnect()
            print(
                "\nMotors left enabled — robot is holding the item.\n"
                "Run `uv run -m almond_axol.diagnostics.rom.disable` to open the "
                "grippers and retrieve it."
            )
        else:
            await robot.disable()
            print("Motors disabled.")

    if push_ignored is not None:
        print(f"\nThe push check was ignored: {push_ignored} {push_ignored.advice()}")

    if isinstance(motor_failed, UnevenPush):
        raise SystemExit(f"Test failed: {motor_failed} {motor_failed.advice()}")

    if motor_failed is not None:
        corrected = False
        if released:
            print("\nCorrecting the motor settings ...")
            corrected = await correct_motors(
                motor_failed.readings,
                {
                    side: channel
                    for side, channel, run in (
                        ("left", left_channel, run_left),
                        ("right", right_channel, run_right),
                    )
                    if run
                },
                payload_kg,
            )
        raise SystemExit(
            f"Test failed: {motor_failed} "
            + (
                "The settings are corrected. Turn Axol off and on, then run this "
                "test again to confirm."
                if corrected
                else "Don't use the arms until this test passes. See the torque "
                "check above for what to do next."
            )
        )

    if grip_lost is not None:
        raise SystemExit(
            f"Test stopped: the {grip_lost.side} gripper let go. Let the gripper "
            "cool, then run diag.arm-cycle-release to release the items."
        )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    valid_joints = [j.value for j in Joint]
    parser.add_argument(
        "--joints",
        default=None,
        help="Comma-separated joints to sweep, such as wrist_1,wrist_2,wrist_3 "
        "(default: all). The other joints hold still. Each selected joint must "
        "answer on the bus, but other joints may be missing. "
        f"One of: {', '.join(valid_joints)}.",
    )
    parser.add_argument("--no-left", action="store_true", help="Skip the left arm.")
    parser.add_argument("--no-right", action="store_true", help="Skip the right arm.")
    parser.add_argument(
        "--target",
        choices=["axol", "mantis"],
        default="axol",
        help="Test the Axol arms or Mantis grippers (default: %(default)s).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_MIN,
        metavar="MINUTES",
        help="How long to run, in minutes. The cycle in progress finishes first. "
        "0 runs until you stop it (default: %(default)g).",
    )
    parser.add_argument(
        "--payload-kg",
        type=float,
        default=DEFAULT_PAYLOAD_KG,
        metavar="KG",
        help="Mass of the item each gripper holds, from 0 "
        f"to {MAX_PAYLOAD_KG:g} kg (default: {DEFAULT_PAYLOAD_KG:g}). Set 0 if "
        "the grippers hold nothing.",
    )
    parser.add_argument(
        "--left-channel",
        default=None,
        metavar="IFACE",
        help="SocketCAN interface for the left arm, for setups without the "
        "selected hardware's default bus.",
    )
    parser.add_argument(
        "--right-channel",
        default=None,
        metavar="IFACE",
        help="SocketCAN interface for the right arm, for setups without the "
        "selected hardware's default bus.",
    )
    parser.add_argument(
        "--web-prompts",
        action="store_true",
        help="Emit '[prompt] ...' markers and block on stdin for hands-on "
        "gripper steps, so the web dashboard can drive them with a Continue "
        "button (set automatically by the dashboard).",
    )
    parser.add_argument(
        "--no-capture",
        action="store_true",
        help="Skip writing the telemetry CSV capture for the dashboard.",
    )
    parser.add_argument(
        "--no-camera-check",
        action="store_true",
        help="Don't stream the cameras during the test. By default the test "
        "restarts the camera service, streams every connected camera while "
        "the arms move, and fails as soon as a camera stops.",
    )
    parser.add_argument(
        "--ignore-push-check",
        action="store_true",
        help="Keep the test running when a shoulder motor pushes unevenly. The "
        "result is still printed, and the arm may vibrate.",
    )


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``diag.arm-cycle`` subcommand."""
    p = subparsers.add_parser(
        "diag.arm-cycle",
        help="Arm cycle: sweep every joint through its range in a loop.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    _add_arguments(p)
    p.set_defaults(func=run_cli)


def run_cli(args: argparse.Namespace) -> None:
    """Run the ROM soak from parsed arguments."""
    if args.no_left and args.no_right:
        raise SystemExit("Cannot skip both arms.")
    if args.duration < 0:
        raise SystemExit("--duration can't be negative.")
    present = parse_joints(args.joints)
    if args.target == "mantis":
        if args.joints and present != {Joint.GRIPPER}:
            raise SystemExit("Mantis ROM supports only --joints gripper.")
        present = {Joint.GRIPPER}
    defaults = (
        (CAN_MANTIS_LEFT, CAN_MANTIS_RIGHT)
        if args.target == "mantis"
        else (CAN_LEFT, CAN_RIGHT)
    )
    asyncio.run(
        run_axol(
            present=present,
            no_left=args.no_left,
            no_right=args.no_right,
            web_prompts=args.web_prompts,
            capture=not args.no_capture,
            left_channel=args.left_channel or defaults[0],
            right_channel=args.right_channel or defaults[1],
            target=args.target,
            payload_kg=check_payload_kg(args.payload_kg),
            duration_min=args.duration,
            camera_check=not args.no_camera_check,
            ignore_push_check=args.ignore_push_check,
        )
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Range of motion test for the Axol robot."
    )
    _add_arguments(parser)
    run_cli(parser.parse_args(argv))


if __name__ == "__main__":
    main()
