"""The real robot's hardware, driven by the agent itself.

The agent turns the robot on and off with its own tools; no operation runs.
:class:`RobotDriver`:

1. takes the robot from the control panel (``robot_hardware`` in
   :mod:`almond_axol.serve.app`): the same checks as the panel's Start
   (a running operation or setup session, the CAN link survey, motor
   faults), then the CAN buses are lent to it
   (:meth:`~almond_axol.serve.runner.OperationRunner.hold_hardware`);
2. runs the jog control loop (:class:`~almond_axol.jog.session.JogSession`)
   on the arms and Jelly, built from the same settings as Teleop: the arms
   hold where they are, planned moves keep clear of the body, the other arm
   and the room obstacles it is given, grippers ramp, and the base and lift
   follow held commands;
3. opens the cameras set to stream in a video relay
   (:class:`RobotCameras`), with the head camera's depth.

Turning it off parks the arms at rest, turns the motors off, closes the
cameras and gives the buses back. A motor power loss turns it off too.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .robot import RobotError, Stopped

_logger = logging.getLogger(__name__)

# Turning on: how long the arms and the planner may take.
START_TIMEOUT_S = 60.0
# Turning off: parking the arms, then the motors and the cameras.
STOP_TIMEOUT_S = 90.0
# How long a capture waits for the cameras to open.
CAMERA_OPEN_TIMEOUT_S = 60.0
# How long a capture waits for a depth map computed after it asked.
DEPTH_WAIT_S = 3.0

OFF = "off"
STARTING = "starting"
ON = "on"
STOPPING = "stopping"

HEAD_CAMERA = "overhead"


def build_session(cfg: Any) -> Any:
    """The jog session that drives this robot's arms and Jelly.

    ``cfg`` is the robot's Teleop config (:meth:`OperationRunner.robot_config
    <almond_axol.serve.runner.OperationRunner.robot_config>`). What it drives
    follows the CAN interfaces attached and the operator's switches, as for
    Teleop (:func:`~almond_axol.cli.teleop.select_hardware`).
    """
    from ..cli.teleop import _page_planner, select_hardware
    from ..jog.backends import HardwareBackend
    from ..jog.servo import JogLimits
    from ..jog.session import JogSession
    from ..settings import resolve_robot_model

    arms, jelly_cfg = select_hardware(cfg)
    if cfg.kinematics.robot_model is None:
        cfg.kinematics.robot_model = resolve_robot_model(
            jelly_enabled=jelly_cfg is not None, mount=cfg.kinematics.mount
        ).value
    if cfg.kinematics.jelly_design is None:
        cfg.kinematics.jelly_design = cfg.jelly.design
    axol = None
    if arms:
        from ..robot import Axol

        axol = Axol(
            config=cfg.axol,
            left_channel=cfg.left_channel,
            right_channel=cfg.right_channel,
        )
    jelly = None
    snap = 0.0
    if jelly_cfg is not None:
        from ..robot.jelly import Jelly

        # Jelly's own axis snap is fixed when it opens; the loop snaps the
        # drive controls itself so computed drives keep exact headings.
        snap = float(jelly_cfg.axis_snap_deg)
        jelly = Jelly(dataclasses.replace(jelly_cfg, axis_snap_deg=0.0))
    page = cfg.page
    page.validate()
    return JogSession(
        HardwareBackend(axol, jelly, snap_deg=snap),
        _page_planner(cfg),
        rate=float(cfg.teleop.frequency),
        arm_speed=page.arm_speed,
        min_duration=page.min_duration,
        jog_limits=JogLimits(
            linear_speed=page.gripper_speed,
            angular_speed=page.gripper_turn_speed,
            joint_speed=page.joint_speed,
        ),
    )


class RobotCameras:
    """The cameras set to stream, open in a video relay while the robot is on.

    The head camera also gives the ZED SDK's depth, with the rectified left
    eye it belongs to. The relay publishes the head camera's live preview,
    which colors the lidar scan on the control panel.
    """

    def __init__(self, cfg: Any) -> None:
        self._cfg = cfg
        self.owner = object()
        self.slots: list[str] = sorted((cfg.cameras or {}).keys())
        self.relay: Any = None
        self.error: str | None = None
        self._depth_specs: dict[str, Any] = {}
        self._readers: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._opened = threading.Event()

    @classmethod
    def open(cls, cfg: Any) -> RobotCameras:
        """Start opening the cameras on a thread; :meth:`wait` for them."""
        cameras = cls(cfg)
        if not cameras.slots:
            cameras.error = (
                "No camera is set to stream. Turn on Stream for the cameras under "
                "Settings, then Cameras."
            )
            cameras._opened.set()
            return cameras
        threading.Thread(
            target=cameras._open, name="agent-cameras", daemon=True
        ).start()
        return cameras

    def _open(self) -> None:
        from ..cli.camera_stream import report_preview, start_preview
        from ..cli.teleop import _start_video_relay, _stereo_serials_for

        head = start_preview(self.owner, self._cfg)
        relay = None
        stereo: set[int] = set()
        try:
            stereo = _stereo_serials_for(self._cfg)
            relay = _start_video_relay(self._cfg, stereo, depth=True)
            if relay is None:
                self.error = (
                    "The cameras did not open. Check them under Settings, then Cameras."
                )
        except Exception as exc:  # noqa: BLE001 - the robot works without cameras
            _logger.exception("agent: the cameras did not open")
            self.error = f"The cameras did not open: {exc}"
        finally:
            if head:
                report_preview(self.owner, self._cfg, relay, stereo)
        with self._lock:
            self.relay = relay
            for spec in getattr(relay, "depth_sources", None) or []:
                self._depth_specs[spec.slot] = spec
        self._opened.set()

    def wait(self, timeout: float = CAMERA_OPEN_TIMEOUT_S, cancel: Any = None) -> None:
        deadline = time.monotonic() + timeout
        while not self._opened.wait(0.1):
            if cancel is not None and cancel.is_set():
                raise Stopped()
            if time.monotonic() > deadline:
                raise RobotError(
                    "The cameras are still opening. Try again in a moment."
                )

    @property
    def opened(self) -> bool:
        return self._opened.is_set()

    def preview(self) -> Any:
        """The head camera's live preview, or None."""
        from ..video import preview as camera_preview

        state = camera_preview.current()
        return state.source if state.status == camera_preview.READY else None

    def depth_error(self, slot: str) -> str | None:
        """Why ``slot`` gives no depth, or None when it does."""
        spec = self._depth_specs.get(slot)
        if spec is None:
            return f"The {slot} camera gives no depth."
        meta = spec.shm_meta or {}
        return meta.get("error")

    def read_depth(
        self, slot: str, cancel: Any = None
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
        """``(depth, rgb, K)``: a depth map computed after this call, with the
        rectified left eye it belongs to and its intrinsics."""
        error = self.depth_error(slot)
        if error:
            raise RobotError(error)
        from ..video.depth_frames import DepthMapReader

        with self._lock:
            reader = self._readers.get(slot)
            if reader is None:
                try:
                    reader = DepthMapReader(self._depth_specs[slot].shm_meta or {})
                except Exception as exc:  # noqa: BLE001 - the relay is still starting
                    raise RobotError(
                        f"The {slot} camera's depth is not ready yet ({exc}). Try again."
                    ) from None
                self._readers[slot] = reader
        asked = time.perf_counter()
        reader.request()
        deadline = time.monotonic() + DEPTH_WAIT_S
        last: Exception | None = None
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                raise Stopped()
            try:
                depth, rgb, cap_ts = reader.read_latest()
            except RuntimeError as exc:
                last = exc
                time.sleep(0.05)
                continue
            K = reader.K
            if K is not None and cap_ts >= asked - 0.05:
                return depth, rgb, K
            time.sleep(0.03)
        raise RobotError(
            f"No depth came from the {slot} camera"
            + (f" ({last})." if last else ".")
            + " Try again."
        )

    def close(self) -> None:
        from ..video import preview as camera_preview

        self._opened.wait(CAMERA_OPEN_TIMEOUT_S)
        with self._lock:
            readers, self._readers = list(self._readers.values()), {}
            relay, self.relay = self.relay, None
        for reader in readers:
            try:
                reader.close()
            except Exception:  # noqa: BLE001
                pass
        camera_preview.clear(self.owner)
        if relay is not None:
            try:
                relay.shutdown()
            except Exception:  # noqa: BLE001 - the relay process ends with us
                _logger.warning("agent: closing the cameras failed", exc_info=True)


class RobotDriver:
    """The robot while the agent has it on. Thread-safe."""

    def __init__(
        self,
        hardware: Any,
        *,
        session_factory: Callable[[Any], Any] = build_session,
        cameras_factory: Callable[[Any], Any] | None = RobotCameras.open,
        realtime: bool = True,
    ) -> None:
        """
        Args:
            hardware:        Lends the robot (``robot_hardware`` in
                             :mod:`almond_axol.serve.app`): ``claim(on_lost)``
                             returns ``(hold, config)``, ``release(hold,
                             cleanup_uncertain=...)`` gives it back.
            session_factory: Builds the jog session from the config.
            cameras_factory: Opens the cameras from the config, or None for
                             no cameras.
            realtime:        Run the control loop pinned and real-time, as
                             Teleop does, when the host allows it.
        """
        self._hardware = hardware
        self._session_factory = session_factory
        self._cameras_factory = cameras_factory
        self._realtime = realtime
        self._lock = threading.Lock()
        self._state = OFF
        self.session: Any = None
        self.cameras: Any = None
        self.config: Any = None
        self.error: str | None = None
        """Why the robot last failed to turn on, or turned off on its own."""
        self._hold: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._done = threading.Event()
        self._done.set()
        self._stopped_by_request = False

    # -- state ------------------------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def on(self) -> bool:
        return self._state == ON

    def busy_reason(self) -> str | None:
        """What keeps the robot from turning on now, or None."""
        busy = getattr(self._hardware, "busy", None)
        return busy() if callable(busy) else None

    # -- on and off -------------------------------------------------------------------

    def start(
        self,
        *,
        cancel: threading.Event | None = None,
        timeout: float = START_TIMEOUT_S,
    ) -> None:
        """Turn the robot on: take it, connect the arms and Jelly, and wait
        until the arms hold and planned moves work. Raises
        :class:`RobotError` with the reason, :class:`Stopped` on ``cancel``."""
        with self._lock:
            if self._state == ON:
                return
            if self._state != OFF:
                raise RobotError(
                    "The robot is still turning "
                    + ("on" if self._state == STARTING else "off")
                    + ". Try again in a moment."
                )
            self._state = STARTING
            self.error = None
        try:
            self._start(cancel, timeout)
        except BaseException as exc:
            if isinstance(exc, RobotError | Stopped):
                if not isinstance(exc, Stopped):
                    self.error = str(exc)
            else:
                self.error = f"The robot did not turn on: {_text(exc)}"
            # Anything already running unwinds and gives the robot back.
            self._stopped_by_request = True
            self._shutdown()
            with self._lock:
                thread = self._thread
                if thread is None or not thread.is_alive():
                    self._state = OFF
            if isinstance(exc, RobotError | Stopped):
                raise
            raise RobotError(self.error) from None
        with self._lock:
            if self._state == STARTING:
                self._state = ON

    def _start(self, cancel: threading.Event | None, timeout: float) -> None:
        try:
            hold, cfg = self._hardware.claim(on_lost=self._power_lost)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the operator
            raise RobotError(_text(exc)) from None
        self._hold, self.config = hold, cfg
        try:
            session = self._session_factory(cfg)
        except Exception as exc:  # noqa: BLE001
            raise RobotError(f"The robot did not turn on: {_text(exc)}") from None
        self.session = session
        self._stop.clear()
        self._done.clear()
        self._stopped_by_request = False
        self._thread = threading.Thread(
            target=self._run, args=(session,), name="agent-robot", daemon=True
        )
        self._thread.start()
        deadline = time.monotonic() + timeout
        while not self._ready(session):
            if self._done.wait(0.1):
                raise RobotError(
                    f"The robot did not turn on: {self.error or 'it stopped.'}"
                )
            if cancel is not None and cancel.is_set():
                raise Stopped("Stopped while the robot was turning on.")
            if time.monotonic() > deadline:
                raise RobotError(
                    "The robot took too long to turn on. Check the arms and Jelly on "
                    "the control panel."
                )
        if self._cameras_factory is not None:
            try:
                self.cameras = self._cameras_factory(cfg)
            except Exception as exc:  # noqa: BLE001 - the robot works without cameras
                _logger.warning("agent: cameras unavailable: %s", exc)

    @staticmethod
    def _ready(session: Any) -> bool:
        try:
            state = session.state()
        except Exception:  # noqa: BLE001 - still starting
            return False
        if state.get("solverError"):
            raise RobotError(f"The arm planner did not start: {state['solverError']}")
        if not state.get("ready"):
            return False
        backend = session.backend
        if backend.connects_arms:
            # The arms are seeded with where they are once connected.
            return bool(state.get("arms"))
        return bool(backend.has_base or backend.has_lift)

    def stop(self, timeout: float = STOP_TIMEOUT_S) -> str | None:
        """Turn the robot off: park the arms, motors off, cameras closed, the
        robot given back. Returns a lockout message, or None."""
        with self._lock:
            if self._state == OFF:
                return None
            if self._state == ON:
                self._state = STOPPING
            self._stopped_by_request = True
        return self._shutdown(timeout)

    def _shutdown(self, timeout: float = STOP_TIMEOUT_S) -> str | None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)
            if thread.is_alive():
                _logger.error("agent: the robot loop did not stop in %.0f s", timeout)
                return "The robot did not turn off in time. Press the E-Stop."
        elif self._hold is not None:
            # Nothing ran: give the robot back here.
            self._finish(uncertain=False)
        return self.error if self._lockout else None

    def _power_lost(self, reason: str) -> None:
        self.error = f"{reason} The robot turned off."
        self._stop.set()

    # -- the control loop's thread ------------------------------------------------------

    _lockout = False

    def _run(self, session: Any) -> None:
        uncertain = False
        try:
            asyncio.run(self._main(session))
        except BaseException as exc:  # noqa: BLE001 - reported, then cleaned up
            from ..robot.base import HardwareCleanupError, is_hardware_cleanup_uncertain

            uncertain = isinstance(exc, HardwareCleanupError) or bool(
                is_hardware_cleanup_uncertain(exc)
            )
            if not self._stopped_by_request or uncertain:
                self.error = self.error or _text(exc)
            _logger.exception("agent: the robot loop ended with an error")
        finally:
            self._finish(uncertain=uncertain)

    async def _main(self, session: Any) -> None:
        from ..utils import affinity

        restore: Any = None
        fifo = False
        if self._realtime:
            try:
                restore = os.sched_getaffinity(0)
                affinity.pin_realtime()
                try:
                    fifo = affinity.prioritize_control_thread()
                except affinity.ControlSchedulingError as exc:
                    _logger.warning(
                        "agent: control loop without real-time priority: %s", exc
                    )
            except (AttributeError, OSError):
                restore = None
        try:
            await session.run(self._stop)
        finally:
            if fifo:
                affinity.release_control_thread()
            if restore is not None:
                try:
                    os.sched_setaffinity(0, restore)
                except OSError:
                    pass

    def _finish(self, *, uncertain: bool) -> None:
        cameras, self.cameras = self.cameras, None
        if cameras is not None:
            try:
                cameras.close()
            except Exception:  # noqa: BLE001
                _logger.warning("agent: closing the cameras failed", exc_info=True)
        hold, self._hold = self._hold, None
        if hold is not None:
            try:
                message = self._hardware.release(hold, cleanup_uncertain=uncertain)
            except Exception as exc:  # noqa: BLE001
                message = f"The robot could not be given back: {_text(exc)}"
            if message:
                self._lockout = True
                self.error = message
            else:
                self._lockout = False
        self.session = None
        with self._lock:
            self._state = OFF
        self._done.set()
        _logger.info("agent: the robot is off")


def _text(exc: BaseException) -> str:
    text = str(exc).strip()
    return text or type(exc).__name__
