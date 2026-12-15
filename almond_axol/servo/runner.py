"""Running a servo for the agent in ``axol serve``.

:class:`ServoRunner` puts the pieces together for one servo: the camera's
frames from the 3D scene (:class:`~.sources.CloudSource`), the tracker
process (:class:`~.worker.TrackerHandle`, started at the first servo and
kept for :data:`IDLE_S` after the last, so the model loads once per burst
of work and its GPU memory comes back when the agent is idle), the Teleop
session's gripper (:class:`~.arm.SessionArm`), contact from the arm's
torques (:mod:`.contact`), and :class:`~.control.Servo`.

Backend: ``AXOL_SERVO_BACKEND`` (``sam3``, ``colour`` or ``off``) when set,
else SAM 3 when the ``sam3`` extra is installed, else ``colour`` in the
simulator, else none (:meth:`ServoRunner.unavailable` says why).
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from .control import (
    ContactSensor,
    Guard,
    Servo,
    ServoConfig,
    ServoResult,
    ServoTarget,
    Until,
)
from .segmenter import BACKENDS, Segmenter, make_segmenter, sam3_installed
from .types import Prompt

_logger = logging.getLogger(__name__)

# The tracker process stops this long after the last servo (s).
IDLE_S = 300.0
# Longest to wait for the tracker to find an object in one frame (s): its
# first frame loads the model.
FIND_TIMEOUT_S = 90.0
BACKEND_ENV = "AXOL_SERVO_BACKEND"

NO_SAM3 = (
    "Visual servoing needs SAM 3, which isn't installed on this robot. "
    "Install Axol with the sam3 extra."
)
NO_CONTACT = (
    "This robot can't feel contact through its arms, so the gripper can't go "
    'in until it touches. Use until "aligned".'
)


def backend_choice(*, sim: bool) -> str | None:
    """The segmenter to use (see the module docs), or None for none."""
    chosen = os.environ.get(BACKEND_ENV, "").strip().lower()
    if chosen == "off":
        return None
    if chosen in BACKENDS:
        return chosen
    if sam3_installed():
        return "sam3"
    return "colour" if sim else None


class ServoRunner:
    """Runs servos for the agent (see the module docs).

    Args:
        scene: The scene hub (``serve/scene_link.SceneHub``).
        factory: Builds the segmenter (tests); default by
            :func:`backend_choice`.
        mode: The tracker's mode (``process`` in serve).
        config: The servo's gains and limits.
    """

    def __init__(
        self,
        scene: Any,
        *,
        factory: Callable[[], Segmenter] | None = None,
        mode: str = "process",
        config: ServoConfig | None = None,
        idle_s: float = IDLE_S,
        source_factory: Callable[[str], Any] | None = None,
        arm_factory: Callable[[Any, str], Any] | None = None,
        contact_factory: Callable[[str], ContactSensor | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.scene = scene
        self.config = config or ServoConfig()
        self._factory = factory
        self._mode = mode
        self._idle_s = idle_s
        self._source_factory = source_factory
        self._arm_factory = arm_factory
        self._contact_factory = contact_factory
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._handle: Any = None
        self._backend: str | None = None
        self._timer: threading.Timer | None = None

    def backend(self, *, sim: bool) -> str | None:
        if self._factory is not None:
            return "custom"
        return backend_choice(sim=sim)

    def unavailable(self, *, sim: bool) -> str | None:
        """Why no servo can run here, or None when one can."""
        return NO_SAM3 if self.backend(sim=sim) is None else None

    def _tracker(self, backend: str) -> Any:
        from .worker import TrackerHandle  # noqa: PLC0415

        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self._handle is not None and self._backend != backend:
                self._handle.close()
                self._handle = None
            if self._handle is None:
                factory = self._factory or functools.partial(make_segmenter, backend)
                self._handle = TrackerHandle(factory, mode=self._mode)
                self._backend = backend
            return self._handle

    def _idle_later(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self._idle_s, self._close_if_idle)
            self._timer.daemon = True
            self._timer.start()

    def _close_if_idle(self) -> None:
        with self._lock:
            handle = self._handle
            if (
                handle is None
                or time.monotonic() - handle.last_used < self._idle_s * 0.9
            ):
                return
            self._handle = None
            self._timer = None
        _logger.info("servo: the tracker was idle, stopping it")
        handle.close()

    def close(self) -> None:
        with self._lock:
            handle, self._handle = self._handle, None
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        if handle is not None:
            handle.close()

    def find(
        self,
        packet: Any,
        prompt: Prompt,
        *,
        sim: bool = False,
        axis: Any = None,
        stopped: Callable[[], bool] = lambda: False,
        timeout_s: float = FIND_TIMEOUT_S,
    ) -> Any:
        """Where ``prompt``'s object is in one frame (``packet``, a
        :class:`~.types.FramePacket`): the tracker's estimate
        (:class:`~.types.TargetEstimate`; ``found`` False when it isn't
        there). Nothing moves. ``axis`` is the way a gripper would come to
        it (torso frame, from the object back toward the wrist; default
        up). Blocks: run it off the event loop. Raises ``RuntimeError`` with
        a sentence when no tracker can run, it fails or takes too long."""
        import numpy as np  # noqa: PLC0415

        backend = self.backend(sim=sim)
        if backend is None:
            raise RuntimeError(NO_SAM3)
        tracker = self._tracker(backend)
        up = np.array([0.0, 0.0, 1.0]) if axis is None else np.asarray(axis, float)
        try:
            tracker.begin(packet, prompt, up)
            end = self._clock() + timeout_s
            while True:
                estimate = tracker.poll()
                if estimate is not None:
                    return estimate
                problem = tracker.error
                if problem:
                    raise RuntimeError(f"The vision model failed: {problem}")
                if stopped():
                    raise RuntimeError("Stopped by the operator.")
                if self._clock() > end:
                    raise RuntimeError(
                        "The vision model took too long to answer. Try again."
                    )
                self._sleep(0.02)
        finally:
            self._idle_later()

    def run(
        self,
        session: Any,
        arm: str,
        camera: str,
        prompt: Prompt,
        target: ServoTarget,
        *,
        until: Until = "aligned",
        sim: bool = False,
        stopped: Callable[[], bool] = lambda: False,
        guards: Sequence[Guard] = (),
        config: ServoConfig | None = None,
    ) -> ServoResult:
        """Run one servo to its end (blocks: run it off the event loop)."""
        from .arm import SessionArm  # noqa: PLC0415
        from .contact import torque_contact  # noqa: PLC0415
        from .sources import CloudSource  # noqa: PLC0415

        backend = self.backend(sim=sim)
        if backend is None:
            return ServoResult("failed", NO_SAM3)
        contact = (
            self._contact_factory(arm)
            if self._contact_factory is not None
            else torque_contact(arm)
        )
        if until == "contact" and contact is None:
            return ServoResult("failed", NO_CONTACT)
        source = (
            self._source_factory(camera)
            if self._source_factory is not None
            else CloudSource(self.scene, camera)
        )
        port = (
            self._arm_factory(session, arm)
            if self._arm_factory is not None
            else SessionArm(session, arm)
        )
        watch = getattr(port, "watch_stop", None)
        if watch is not None:
            watch()

        def halted() -> bool:
            return bool(getattr(port, "cancelled", False)) or stopped()

        tracker = self._tracker(backend)
        servo = Servo(
            port,
            tracker,
            source,
            prompt,
            target,
            until=until,
            config=config or self.config,
            guards=guards,
            contact=contact,
            stopped=halted,
            clock=self._clock,
            sleep=self._sleep,
        )
        try:
            result = servo.run()
        finally:
            close = getattr(port, "close", None)
            if close is not None:
                close()
            self._idle_later()
        _logger.info(
            "servo: %s in %.1f s, %d frames (%d placed), perception %s ms, %s",
            result.outcome,
            result.duration_s,
            result.frames,
            result.found,
            None if result.perception_ms is None else round(result.perception_ms),
            result.message,
        )
        return result
