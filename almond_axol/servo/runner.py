"""Running a servo for the agent in ``axol serve``.

:class:`ServoRunner` puts the pieces together for one servo: the camera's
frames from the 3D scene (:class:`~.sources.CloudSource`), the tracker
process (:class:`~.worker.TrackerHandle`, started at the first servo and
kept for :data:`IDLE_S` after the last, so the model loads once per burst
of work and its GPU memory comes back when the agent is idle), the Teleop
session's gripper (:class:`~.arm.SessionArm`), contact from the arm's
torques (:mod:`.contact`), and :class:`~.control.Servo`.

Backend: ``AXOL_SERVO_BACKEND`` (one of :data:`~.segmenter.BACKENDS` or
``off``) when set, else the Teleop page's **Settings → System → Vision
model** (:data:`MODEL_SETTING`) when the GPU environment or the ``sam3``
extra is installed, else ``colour`` in the simulator, else none
(:meth:`ServoRunner.unavailable` says why).

**Kept warm.** :meth:`ServoRunner.hold` keeps the tracker process running
while the agent works on a task, however long it thinks between two looks,
and :meth:`ServoRunner.release` lets the idle time run again.
:meth:`ServoRunner.warm` starts it without waiting for it.

**When SAM 3 can't load** (no weights or access) SAM 2.1 small runs
instead, and :meth:`ServoRunner.status` says so.

**Slow models.** SAM 3 takes about 240 ms a frame on a Thor, and longer while the
depth cameras share the GPU. :class:`Follow` says how often it answers, so
what moves the arm can keep to it.

**One at a time.** The process works on one frame at a time, so every use
of it takes turns. A background look (``background=True``) gives up when
something else has it.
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
from .segmenter import (
    BACKENDS,
    Segmenter,
    make_segmenter,
    sam3_installed,
)
from .things import Thing, ThingsRequest
from .types import Prompt

_logger = logging.getLogger(__name__)

# The tracker process stops this long after the last servo (s).
IDLE_S = 300.0
# Longest to wait for the tracker to find an object in one frame (s): its
# first frame loads the model.
FIND_TIMEOUT_S = 90.0
# A followed object is let go after this long (s), so one nobody closed
# doesn't keep the model from everything else.
FOLLOW_MAX_S = 60.0
BACKEND_ENV = "AXOL_SERVO_BACKEND"
# The settings key that chooses the model, and the model without it.
MODEL_SETTING = "agent.vision_model"
DEFAULT_MODEL = "sam3"

NO_SAM3 = (
    "Visual servoing needs SAM 3, which isn't installed on this robot. "
    "Install Axol with the sam3 extra."
)
NO_CONTACT = (
    "This robot can't feel contact through its arms, so the gripper can't go "
    'in until it touches. Use until "aligned".'
)


def chosen_model() -> str:
    """The vision model the robot's settings choose."""
    try:
        from ..settings import load_store  # noqa: PLC0415

        value = load_store(strict=False).snapshot()["values"].get(MODEL_SETTING)
    except Exception:  # noqa: BLE001 - a broken settings file keeps the default
        _logger.debug("servo: could not read the vision model setting", exc_info=True)
        return DEFAULT_MODEL
    return value if value in BACKENDS else DEFAULT_MODEL


def backend_choice(*, sim: bool) -> str | None:
    """The segmenter to use (see the module docs), or None for none."""
    chosen = os.environ.get(BACKEND_ENV, "").strip().lower()
    if chosen == "off":
        return None
    if chosen in BACKENDS:
        return chosen
    if sam3_installed():
        return chosen_model()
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
        self._held = False
        # What the last tracker process said of itself, kept after it stops.
        self._info: dict[str, Any] = {}
        # The tracker process is used by one caller at a time.
        self._turn = threading.RLock()

    def backend(self, *, sim: bool) -> str | None:
        if self._factory is not None:
            return "custom"
        return backend_choice(sim=sim)

    def status(self, *, sim: bool = False) -> dict[str, Any]:
        """The vision model for the page and the log: ``model`` (chosen),
        ``running`` (what ran last, None before the first use), ``loaded``
        (whether it is in memory now), ``encoder`` (PyTorch or TensorRT, for
        SAM 3) and a ``note`` when that isn't the chosen one."""
        chosen = self.backend(sim=sim)
        with self._lock:
            info = getattr(self._handle, "info", None)
            if info:
                self._info = dict(info)
            info = self._info if self._backend == chosen else {}
            loaded = bool(getattr(self._handle, "info", None))
        out: dict[str, Any] = {
            "model": chosen,
            "running": info.get("backend"),
            "loaded": loaded and bool(info),
        }
        if info.get("encoder"):
            out["encoder"] = info["encoder"]
        if info.get("instead_of"):
            out["note"] = (
                "SAM 3 couldn't load, so the chat uses SAM 2.1 small. It can't "
                "find an object by words. Check the robot's access to SAM 3 on "
                "Hugging Face."
            )
            out["reason"] = info["instead_of"]
        return out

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
            if self._held:
                self._timer = None
                return
            self._timer = threading.Timer(self._idle_s, self._close_if_idle)
            self._timer.daemon = True
            self._timer.start()

    def _close_if_idle(self) -> None:
        with self._lock:
            handle = self._handle
            if (
                handle is None
                or self._held
                or time.monotonic() - handle.last_used < self._idle_s * 0.9
            ):
                return
            self._info = dict(handle.info or self._info)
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

    # -- keeping it warm --------------------------------------------------------------

    def warm(self, *, sim: bool = False) -> None:
        """Start the tracker process now, so the next look doesn't wait for
        the model. Returns at once; does nothing when no model can run."""
        backend = self.backend(sim=sim)
        if backend is None:
            return
        self._tracker(backend).ensure_started()
        self._idle_later()

    def hold(self) -> None:
        """Keep the tracker process running until :meth:`release`."""
        with self._lock:
            self._held = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def release(self) -> None:
        """Let the tracker process stop again once it is idle."""
        with self._lock:
            self._held = False
            running = self._handle is not None
        if running:
            self._idle_later()

    # -- looking -----------------------------------------------------------------------

    def things(
        self,
        packet: Any,
        request: ThingsRequest,
        *,
        sim: bool = False,
        background: bool = False,
        stopped: Callable[[], bool] = lambda: False,
        timeout_s: float = FIND_TIMEOUT_S,
    ) -> list[Thing] | None:
        """Every thing one frame shows (:func:`~.things.find_things`). With
        ``background`` it returns None instead of waiting while something
        else uses the model, or while the model still loads. Raises
        ``RuntimeError`` with a sentence, as :meth:`find` does."""
        backend = self.backend(sim=sim)
        if backend is None:
            raise RuntimeError(NO_SAM3)
        if not self._turn.acquire(blocking=not background):
            return None
        try:
            tracker = self._tracker(backend)
            if background and tracker.mode != "inline" and tracker.info is None:
                return None
            number = tracker.ask(packet, request)
            end = self._clock() + timeout_s
            while True:
                answer = tracker.answer(number)
                if answer is not None:
                    if "error" in answer:
                        raise RuntimeError(
                            f"The vision model failed: {answer['error']}"
                        )
                    return [Thing.from_dict(t) for t in answer["things"]]
                problem = tracker.error
                if problem:
                    raise RuntimeError(f"The vision model failed: {problem}")
                if stopped():
                    raise RuntimeError("Stopped by the operator.")
                if self._clock() > end:
                    raise RuntimeError(
                        "The vision model took too long to answer. Try again."
                    )
                self._sleep(0.01)
        finally:
            self._turn.release()
            self._idle_later()

    def follow(self, source: Any, packet: Any, prompt: Prompt, axis: Any, *,
               sim: bool = False) -> Follow | None:  # fmt: skip
        """Follow ``prompt``'s object from ``packet``'s frame through every
        new frame of ``source``, on a thread, until :meth:`Follow.close`.
        None when no model can run or something else uses it."""
        backend = self.backend(sim=sim)
        if backend is None or self._mode == "inline":
            return None
        return Follow(self, self._tracker(backend), source, packet, prompt, axis)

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
        self._turn.acquire()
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
            self._turn.release()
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
        contact: ContactSensor | None = None,
    ) -> ServoResult:
        """Run one servo to its end (blocks: run it off the event loop).

        ``contact`` feels the target. Without one, a hard push still stops
        the servo (:func:`~.contact.torque_contact`), but that limit is too
        high to go in on (``until="contact"``)."""
        from .arm import SessionArm  # noqa: PLC0415
        from .contact import torque_contact  # noqa: PLC0415
        from .sources import CloudSource  # noqa: PLC0415

        backend = self.backend(sim=sim)
        if backend is None:
            return ServoResult("failed", NO_SAM3)
        if contact is None and self._contact_factory is not None:
            contact = self._contact_factory(arm)
        if until == "contact" and contact is None:
            return ServoResult("failed", NO_CONTACT)
        if contact is None:
            contact = torque_contact(arm)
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
        self._turn.acquire()
        try:
            result = servo.run()
        finally:
            self._turn.release()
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
        if not result.ok:
            # How far off it was as it went, to tell a stall from a wobble.
            _logger.info(
                "servo: (s, mm off, degrees off, mm moved): %s",
                result.extra.get("trace"),
            )
        return result


class Follow:
    """One object followed on a thread of its own (:meth:`ServoRunner.follow`),
    so a move's guard can read where it is without waiting for the model.
    It holds the tracker process from its first frame to :meth:`close`."""

    def __init__(
        self,
        runner: ServoRunner,
        tracker: Any,
        source: Any,
        packet: Any,
        prompt: Prompt,
        axis: Any,
    ) -> None:
        self._runner = runner
        self._tracker = tracker
        self._source = source
        self._first = (packet, prompt, axis)
        self._latest: Any = None
        self.answers = 0
        """How many frames came back, found or not."""
        self.period: float | None = None
        """How long one takes from the last (s, a running mean)."""
        self._at: float | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="servo-follow", daemon=True
        )
        self._thread.start()

    def latest(self) -> Any:
        """The newest estimate since the last call
        (:class:`~.types.TargetEstimate`), or None."""
        with self._lock:
            estimate, self._latest = self._latest, None
        return estimate

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        with self._runner._turn:  # noqa: SLF001
            if self._stop.is_set():
                return
            packet, prompt, axis = self._first
            try:
                self._tracker.begin(packet, prompt, axis)
                sent = packet.key
                end = time.monotonic() + FOLLOW_MAX_S
                while not self._stop.is_set() and time.monotonic() < end:
                    estimate = self._tracker.poll()
                    if estimate is not None:
                        now = time.monotonic()
                        with self._lock:
                            self._latest = estimate
                            self.answers += 1
                            if self._at is not None:
                                took = now - self._at
                                was = self.period
                                self.period = (
                                    took if was is None else 0.6 * was + 0.4 * took
                                )
                            self._at = now
                    if self._tracker.error:
                        return
                    if not self._tracker.busy:
                        new = self._source.latest()
                        if new is not None and new.key != sent:
                            sent = new.key
                            self._tracker.push(new)
                            continue
                    self._stop.wait(0.01)
            except Exception:  # noqa: BLE001 - the move goes on without it
                _logger.warning("servo: following failed", exc_info=True)
        self._runner._idle_later()  # noqa: SLF001
