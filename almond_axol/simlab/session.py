"""The Teleop session on the simulated robot.

:class:`SimSession` is ``jog.session.JogSession`` with the physics behind it:
the same controller plans, plays and stops the moves, and what the agent's
tools get as their session. It says it is hardware, so every check the robot
runs is on: the measured pose against the scene, the lag behind the command,
and the arms going limp on a collision.

One thread runs the robot's loop and the physics together, and moves the
simulator's clock (:mod:`.clock`) a step at a time. It keeps to the wall clock
while it can, and waits for the cameras when they fall behind, so a busy
computer slows everything alike (:attr:`SimSession.speed`).

:meth:`SimSession.pause` stops time between two calls of a tool: nobody on the
robot's side runs then.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..jog.backends import SimBackend
from ..jog.session import JogSession, _clear_active, _set_active
from ..robot.control import ContactWatchdog
from ..teleop.held_load import HeldLoad, load_regressor
from ..teleop.page import TOUCH_LIMP_FACTOR
from .cameras import CameraRig
from .clock import installed, wall, wall_sleep
from .world import World

_logger = logging.getLogger(__name__)

RATE_HZ = 125.0
CONTACT_NM = 6.0  # VRTeleopConfig.reset_torque_threshold
# The haptics' low-pass of the torque residuals (s), and how closed a gripper
# counts as holding (teleop/core.py).
PUSH_TAU_S = 0.08
HELD_CLOSED = 0.5
HELD_TOL_NM = 1.5
HELD_LEARN_TAU_S = 0.5
HELD_SLOW_RAD_S = 0.2
# Behind the wall clock by more than this, the simulator gives up catching up.
LATE_S = 0.05
# It waits for a camera that hasn't looked for this long ...
CAMERA_LATE_S = 0.60
# ... and while it does, time goes on at this share, so that what waits for a
# moment to pass still gets there.
CREEP = 0.05
# The 3D scene may be this far behind (s): a still picture comes twice a second.
SCENE_LATE_S = 1.2


class PhysicsBackend(SimBackend):
    """The arms in the physics, with Jelly's simulated lift and base."""

    mode = "hardware"

    def __init__(self, world: World) -> None:
        super().__init__("mobile")
        self.world = world
        self.lift.raised = float(world.scene.lift)
        self.base.x, self.base.y, self.base.yaw = (float(v) for v in world.scene.base)
        self.command: tuple[np.ndarray, np.ndarray] | None = None
        self.push: dict[str, np.ndarray] = {}
        self.raw: dict[str, np.ndarray] = {}

    async def arm_positions(self) -> tuple[np.ndarray, np.ndarray]:
        return self.world.measured("left"), self.world.measured("right")

    def measured_grip(self) -> tuple[float | None, float | None]:
        w = self.world
        return float(w.measured("left")[7]), float(w.measured("right")[7])

    def contact_torques(self) -> tuple[np.ndarray | None, np.ndarray | None] | None:
        return (
            (self.push["left"].copy(), self.push["right"].copy()) if self.push else None
        )

    def base_state(self) -> dict[str, Any] | None:
        out = super().base_state()
        assert out is not None
        return {**out, "fault": False}


class _Haptics:
    """Each arm's push as the robot's session reports it: the torque residual
    smoothed, less the weight the gripper holds (``teleop/core.py``)."""

    def __init__(self, world: World) -> None:
        self._world = world
        self._low: dict[str, np.ndarray] = {}
        self._held: dict[str, HeldLoad] = {}
        self._q: dict[str, np.ndarray] = {}

    def smooth(self, side: str, raw: np.ndarray, dt: float) -> None:
        low = self._low.get(side)
        if low is None:
            self._low[side] = raw.copy()
        else:
            low += (1.0 - math.exp(-dt / PUSH_TAU_S)) * (raw - low)

    def push(self, side: str, q: np.ndarray, grip: float, dt: float) -> np.ndarray:
        low = self._low[side].copy()
        if grip >= HELD_CLOSED:
            self._held.pop(side, None)
            self._q.pop(side, None)
            return low
        held = self._held.setdefault(side, HeldLoad(squeeze=False))
        _, rot, jac = self._world.gravity.mount_jacobian(q, is_left=side == "left")
        last = self._q.get(side)
        self._q[side] = q
        slow = last is not None and np.max(np.abs(q - last)) <= HELD_SLOW_RAD_S * dt
        learn = 1.0 - math.exp(-dt / HELD_LEARN_TAU_S) if slow else 0.0
        return low - held.explain(
            load_regressor(jac, rot, squeeze=False), low, tol=HELD_TOL_NM, learn=learn
        )


class SimSession(JogSession):
    """See the module docs."""

    def __init__(
        self,
        world: World,
        planner_factory: Callable[[], Any],
        rig: CameraRig | None = None,
    ) -> None:
        self.world = world
        self.rig = rig
        self.backend = PhysicsBackend(world)
        super().__init__(self.backend, planner_factory, rate=RATE_HZ)
        self._go = threading.Event()
        self._stood = threading.Event()
        clock = installed()
        if clock is None:
            raise RuntimeError("Put the simulator's clock in first (clock.install).")
        self._clock = clock
        self._woke = clock.now()
        self.scene_at: Callable[[], float] | None = None
        """When the oldest picture the 3D scene has was taken (the server
        sets it), to wait for a scene that falls behind."""
        self._thread: threading.Thread | None = None
        self._jobs: list[tuple[Callable[[], Any], threading.Event, list[Any]]] = []
        self._jobs_lock = threading.Lock()
        self._limp: str | None = None
        self._limp_wanted: str | None = None
        self._localized = np.zeros(3)
        self._drift = np.zeros(3)
        self._drift_at = np.zeros(3)
        self._haptics = _Haptics(world)
        self._watch = [ContactWatchdog(CONTACT_NM), ContactWatchdog(CONTACT_NM)]
        self.speed = 1.0
        """Simulated seconds a second of wall clock, lately."""
        self.error: BaseException | None = None

    # -- running -----------------------------------------------------------------------

    def start(self) -> None:
        from ..jog.backends import _rest_pose  # noqa: PLC0415
        from ..servo.contact import register_residuals  # noqa: PLC0415

        left, right = _rest_pose()
        base = self.backend.base
        self.world.place_robot(
            left, right, np.array([base.x, base.y, base.yaw]), self.backend.lift.raised
        )
        self.controller.seed_arms(left, right)
        self.controller.start_planner()
        register_residuals(self._residuals)
        _set_active(self)
        self._go.set()
        self._thread = threading.Thread(target=self._loop, name="simlab", daemon=True)
        self._thread.start()

    def close(self) -> None:
        from ..servo.contact import register_residuals  # noqa: PLC0415

        self._stop.set()
        self._go.set()
        if self._thread is not None:
            self._thread.join(5.0)
        register_residuals(None)
        _clear_active(self)

    def pause(self) -> None:
        self._stood.clear()
        self._go.clear()
        self._stood.wait(2.0)
        if self.rig is not None:
            self.rig.block.running = False

    def resume(self) -> None:
        self._woke = self._clock.now()
        self._go.set()
        if self.rig is not None:
            self.rig.block.running = True

    @property
    def paused(self) -> bool:
        return not self._go.is_set()

    def on_loop(self, work: Callable[[], Any], timeout: float = 20.0) -> Any:
        """Run ``work`` between two steps of the physics."""
        if self.paused or threading.current_thread() is self._thread:
            with self.world.lock:
                return work()
        done, out = threading.Event(), []
        with self._jobs_lock:
            self._jobs.append((work, done, out))
        if not done.wait(timeout):
            raise RuntimeError(f"the simulator's loop doesn't answer ({self.error})")
        ok, value = out[0]
        if not ok:
            raise value
        return value

    def _residuals(self) -> tuple[Any, Any]:
        raw = self.backend.raw
        return raw.get("left"), raw.get("right")

    def _loop(self) -> None:
        dt = 1.0 / RATE_HZ
        owed, tick = wall(), 0
        mark, marked = owed, 0.0
        try:
            while not self._stop.is_set():
                if not self._go.is_set():
                    self._clock.stand()
                    self._stood.set()
                    self._go.wait()
                    owed, mark, marked = wall(), wall(), 0.0
                if self._cameras_late():
                    self._clock.step(self._clock.now() + CREEP * 0.004)
                    self._clock.stand()
                    wall_sleep(0.004)
                    continue
                self._clock.step(self._clock.now() + dt, runs=False)
                self._tick(tick, dt)
                self._clock.step(self._clock.now())
                tick += 1
                marked += dt
                owed += dt
                now = wall()
                if now - mark >= 2.0:
                    self.speed = marked / (now - mark)
                    mark, marked = now, 0.0
                if owed > now:
                    wall_sleep(owed - now)
                elif now - owed > LATE_S:
                    owed = now
        except BaseException as exc:  # noqa: BLE001 - reported by the server
            self.error = exc
            _logger.exception("simlab: the simulator's loop stopped")
        finally:
            self._clock.stand()
            self._stood.set()
            for _work, done, out in self._jobs:
                out.append((False, RuntimeError("the simulator stopped")))
                done.set()

    def _cameras_late(self) -> bool:
        """Whether to wait for the cameras, or for the 3D scene to take in what
        they saw."""
        rig = self.rig
        if rig is None or not rig.block.running:
            return False
        now = self._clock.now()
        if now - max(rig.block.behind, self._woke) > CAMERA_LATE_S:
            return True
        return self.scene_at is not None and self.scene_at() < now - SCENE_LATE_S

    def _pose(self) -> tuple[float, float, float]:
        b = self.backend.base
        return b.x, b.y, b.yaw

    def _tick(self, tick: int, dt: float) -> None:
        from ..scene import feed  # noqa: PLC0415

        controller, backend, world = self.controller, self.backend, self.world
        with self._jobs_lock:
            jobs, self._jobs = self._jobs, []
        for work, done, out in jobs:
            try:
                with world.lock:
                    out.append((True, work()))
            except Exception as exc:  # noqa: BLE001 - raised to the asker
                out.append((False, exc))
            done.set()
        now = time.monotonic()
        if tick % 6 == 0:
            controller.release("page")  # the page is open, and holds nothing
        self._limpness()
        hold = controller.effective_hold(now)
        arms = controller.step_arms(hold, dt)
        base, navigating = controller.base_command(hold, now)
        backend.drive(base, dt, exact=navigating)
        left, right = (None, None) if arms is None else arms
        world.step(left, right, np.array(self._pose()), backend.lift.raised, dt)
        if world.base_blocked is not None:
            # The wheels slip: the base stays where the physics stopped it.
            backend.base.x, backend.base.y, backend.base.yaw = (
                float(v) for v in world.base
            )
            backend.base.command = (0.0, 0.0, 0.0)
            backend.lift.raised, backend.lift.velocity = world.raised, 0.0
        self._feel(tick, dt)
        t = feed.now()
        q = {s: world.measured(s) for s in ("left", "right")}
        feed.publish_joints(t, q["left"], q["right"], backend.lift.raised)
        if tick % 12 == 0:
            feed.publish_base(t, self._localize(), "lidar", 0)
        if tick % 8 == 0:
            controller.refresh_tips()
        if self.rig is not None and tick % 2 == 0:
            self.rig.push(t)

    def _feel(self, tick: int, dt: float) -> None:
        world, backend = self.world, self.backend
        for side in ("left", "right"):
            backend.raw[side] = raw = world.residuals(side)
            self._haptics.smooth(side, raw, dt)
        if tick % 4:
            return
        command = self.controller.arm_command()
        if command is None:
            return
        for i, side in enumerate(("left", "right")):
            q = world.measured(side)[:7]
            backend.push[side] = self._haptics.push(
                side, q, float(command[i][7]), 4 * dt
            )
        self._collision()

    # -- limp, as after a contact on the robot --------------------------------------------

    def contact_threshold(self) -> float:
        return CONTACT_NM

    def move_contact_limits(self) -> tuple[float | None, float | None]:
        """The push past which each arm's move ends with the arms limp."""
        out: list[float | None] = []
        for arm in ("left", "right"):
            touch = self.controller.move_may_touch(arm)
            limit = (
                None
                if touch is None
                else CONTACT_NM * TOUCH_LIMP_FACTOR
                if touch
                else CONTACT_NM
            )
            # As the robot's page: an arm in contact on purpose says how hard.
            allowed = self.controller.contact_allowed(arm)
            if limit is not None and allowed is not None:
                limit = max(limit, allowed)
            out.append(limit)
        return out[0], out[1]

    def _collision(self) -> None:
        push = self.backend.contact_torques()
        if push is None or self._limp is not None:
            return
        now = time.monotonic()
        for i, (limit, values) in enumerate(
            zip(self.move_contact_limits(), push, strict=True)
        ):
            if limit is None:
                self._watch[i] = ContactWatchdog(CONTACT_NM)
                continue
            dog = self._watch[i]
            if dog.threshold != limit:
                dog = self._watch[i] = ContactWatchdog(limit)
            tripped = dog.update((values, None) if i == 0 else (None, values), now)
            if tripped is not None:
                joint, value = tripped
                self._limp_wanted = f"{joint} pushed {value:.1f} Nm"

    def request_limp(self, reason: str) -> None:
        """The arms let go of their command and float, as after a collision on
        the robot. Go to rest takes them up again."""
        self._limp_wanted = reason

    def _limpness(self) -> None:
        wanted, self._limp_wanted = self._limp_wanted, None
        if wanted is not None and self._limp is None:
            _logger.info("simlab: the arms go limp (%s)", wanted)
            self._limp = wanted
            self.controller.cancel()
            self.world.set_limp(True)
        if self._limp is not None:
            q = np.r_[self.world.measured("left")[:7], self.world.measured("right")[:7]]
            self.controller.hold_command(q)

    @property
    def limp(self) -> str | None:
        """Why the arms are limp, or None."""
        return self._limp

    def take_up(self) -> None:
        """Hold the arms where they are, after they were limp."""

        def work() -> None:
            self._limp = None
            self.world.set_limp(False)

        self.on_loop(work)

    def go_to_rest(self, *, obstacles: Any = None) -> dict[str, Any]:
        if self._limp is not None:
            self.take_up()
            time.sleep(4.0 / RATE_HZ)
        return super().go_to_rest(obstacles=obstacles)

    def park_again(self, spread: float) -> dict[str, float]:
        """Drive the base away and back, to stand about ``spread`` metres (and
        a quarter degree) from where it stood, and let the lidar find it."""
        rng = self.world.rng

        def work() -> dict[str, float]:
            base = self.backend.base
            dx, dy = (float(v) for v in rng.normal(0.0, spread, 2))
            turn = float(rng.normal(0.0, math.radians(0.25)))
            base.x, base.y = base.x + dx, base.y + dy
            base.yaw = math.remainder(base.yaw + turn, 2 * math.pi)
            base.command = (0.0, 0.0, 0.0)
            self.world.move_base(np.array(self._pose()))
            # It drove a way, so the localization's error is a new one.
            self._drift = rng.normal(0.0, [0.005, 0.005, math.radians(0.2)])
            self._drift_at = np.array(self._pose())
            return {
                "x_mm": round(1000 * dx, 1),
                "y_mm": round(1000 * dy, 1),
                "turned_deg": round(math.degrees(turn), 2),
            }

        return self.on_loop(work)

    # -- the base ------------------------------------------------------------------------------

    def _localize(self) -> np.ndarray:
        """Where the lidar puts the base: a little off, and differently so
        once the base has moved."""
        from ..nav.geometry import planar_matrix  # noqa: PLC0415

        pose = np.array(self._pose())
        moved = float(np.linalg.norm((pose - self._drift_at)[:2])) + 0.3 * abs(
            math.remainder(pose[2] - self._drift_at[2], 2 * math.pi)
        )
        self._drift_at = pose
        if moved > 0:
            keep = math.exp(-moved / 0.5)
            spread = math.sqrt(1.0 - keep * keep)
            self._drift = keep * self._drift + spread * self.world.rng.normal(
                0.0, [0.005, 0.005, math.radians(0.2)]
            )
        self._localized = pose + self._drift
        return planar_matrix(*self._localized)

    def localized(self) -> tuple[float, float, float]:
        x, y, yaw = (float(v) for v in self._localized)
        return x, y, yaw
