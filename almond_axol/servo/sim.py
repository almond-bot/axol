"""The servo in the simulator: a head camera, true masks and contact.

For tests and tools that run the servo without a robot or the 3D scene:

- :class:`SimCamera` renders the simulator's world (:mod:`almond_axol.nav.sim`,
  with :class:`~almond_axol.scene.sim.WorldRenderer`) from a camera fixed to
  the torso, at its own frame rate, and keeps which box each pixel shows.
  Boxes can be moved or hidden between frames. By default a frame that is
  due is rendered inside :meth:`SimCamera.latest`, on the caller's thread
  (deterministic tests drive it with a fake clock). A render takes a large
  part of a second, so a servo that runs in real time streams it instead
  (:meth:`SimCamera.streaming`): frames then render on the camera's own
  thread and :meth:`~SimCamera.latest` only hands out the newest, as the
  robot's :class:`~.sources.CloudSource` does.
- :class:`IdSegmenter` is a segmenter that returns the true mask of the box
  under the prompt (from those ids): perception without a model.
- :class:`SimContact` reports contact when the gripper's fingertips reach
  into a box.

In ``axol serve`` the sim Teleop's head camera goes through the 3D scene like
a real one (:class:`~.sources.CloudSource`), and the servo segments it with
the ``colour`` backend when SAM 3 isn't installed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import time
from collections.abc import Callable, Iterator

import numpy as np

from ..nav.sim import World
from ..scene.sim import WorldRenderer, pinhole
from .types import FramePacket, Pose, Prompt, Segmentation, ServoFrame


class SimCamera:
    """A torso-fixed camera in a sim world (see the module docs).

    ``T_world_torso`` places the robot's torso in the world and
    ``T_torso_cam`` the camera's optical frame on the torso.
    """

    def __init__(
        self,
        world: World,
        T_world_torso: np.ndarray,
        T_torso_cam: np.ndarray,
        *,
        dims: tuple[int, int] = (320, 200),
        hfov_deg: float = 100.0,
        fps: float = 15.0,
        slot: str = "overhead",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.world = world
        self.T_world_torso = np.asarray(T_world_torso, np.float64)
        self.T_torso_cam = np.asarray(T_torso_cam, np.float64)
        self.dims = dims
        self.K = pinhole(dims[0], dims[1], hfov_deg)
        self.fps = fps
        self.slot = slot
        self._clock = clock
        # Replaced whole when a box moves: a frame's depth and its ids come
        # from the one renderer :meth:`render` picked up, whichever thread
        # moves a box meanwhile.
        self._renderer = WorldRenderer(world)
        self._seq = 0
        self._last_t: float | None = None
        self._packet: FramePacket | None = None
        self._ids: dict[int, np.ndarray] = {}
        self._streaming = False
        self.rendered = 0

    # -- the world -------------------------------------------------------------------

    def move_box(self, index: int, dx: float, dy: float, dz: float = 0.0) -> None:
        box = self.world.boxes[index]
        self.world.boxes[index] = dataclasses.replace(
            box, cx=box.cx + dx, cy=box.cy + dy, z0=box.z0 + dz
        )
        self._renderer = WorldRenderer(self.world)

    def hide_box(self, index: int) -> None:
        """Take a box out of view (it drops under the floor)."""
        box = self.world.boxes[index]
        self.world.boxes[index] = dataclasses.replace(box, z0=-10.0)
        self._renderer = WorldRenderer(self.world)

    def box_top(self, index: int) -> np.ndarray:
        """The middle of a box's top, in the torso frame."""
        box = self.world.boxes[index]
        _lo, hi = box.bounds()
        p = np.array([box.cx, box.cy, hi[2], 1.0])
        return (np.linalg.inv(self.T_world_torso) @ p)[:3]

    # -- frames ----------------------------------------------------------------------

    def render(self) -> ServoFrame:
        """A frame now (and the box ids it shows, see :meth:`ids`)."""
        w, h = self.dims
        T_world_cam = self.T_world_torso @ self.T_torso_cam
        depth, rgb, ids = self._renderer.render_boxes(T_world_cam, self.K, w, h)
        self._seq += 1
        self._ids[self._seq] = ids
        for old in [k for k in self._ids if k < self._seq - 8]:
            del self._ids[old]
        self.rendered += 1
        return ServoFrame(
            slot=self.slot,
            seq=self._seq,
            t=self._clock(),
            rgb=rgb,
            depth=depth,
            K=self.K,
            T_torso_cam=self.T_torso_cam.copy(),
        )

    def ids(self, seq: int) -> np.ndarray | None:
        """Which box each pixel of frame ``seq`` shows (-1: none)."""
        return self._ids.get(seq)

    def latest(self) -> FramePacket | None:
        """The newest frame, rendering a new one when one is due (while
        :meth:`streaming`, the newest one the camera's thread rendered)."""
        if not self._streaming:
            self._capture_if_due()
        return self._packet

    def _capture_if_due(self) -> bool:
        now = self._clock()
        if self._last_t is not None and now - self._last_t < 1.0 / self.fps:
            return False
        self._last_t = now
        frame = self.render()
        self._packet = FramePacket(key=(0, frame.seq), frame=frame)
        return True

    @contextlib.contextmanager
    def streaming(self) -> Iterator[SimCamera]:
        """Render on a thread of the camera's own, at ``fps``, while the block
        runs: :meth:`latest` then costs nothing, as a real camera source
        does, so a servo that runs in real time isn't held up by a frame
        (which would stop the arm, through the jog's command timeout). For
        a camera on the real clock."""
        stop = threading.Event()
        period = 1.0 / self.fps

        def run() -> None:
            while not stop.is_set():
                if self._capture_if_due():
                    continue
                assert self._last_t is not None
                stop.wait(max(0.0, self._last_t + period - self._clock()))

        thread = threading.Thread(target=run, name="sim-camera", daemon=True)
        self._streaming = True
        thread.start()
        try:
            yield self
        finally:
            stop.set()
            thread.join(timeout=5.0)
            self._streaming = False

    def pixel_of(self, point_torso: np.ndarray) -> tuple[float, float]:
        """Where a torso-frame point shows in the image."""
        p = np.linalg.inv(self.T_torso_cam) @ np.append(point_torso, 1.0)
        fx, fy, cx, cy = self.K
        return float(fx * p[0] / p[2] + cx), float(fy * p[1] / p[2] + cy)


class IdSegmenter:
    """The true mask of the box under the prompt, from :class:`SimCamera` ids."""

    name = "sim-ids"

    def __init__(self, camera: SimCamera, *, score: float = 1.0) -> None:
        self.camera = camera
        self.score = score
        self.box: int | None = None

    def start(self, frame: ServoFrame, prompt: Prompt) -> Segmentation:
        ids = self.camera.ids(frame.seq)
        if ids is None or prompt.text is not None:
            return Segmentation(None, 0.0)
        if prompt.point is not None:
            x, y = prompt.point
        else:
            assert prompt.box is not None
            x1, y1, x2, y2 = prompt.box
            x, y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        h, w = ids.shape
        k = int(ids[min(h - 1, max(0, round(y))), min(w - 1, max(0, round(x)))])
        if k < 0:
            return Segmentation(None, 0.0)
        self.box = k
        return self.track(frame)

    def track(self, frame: ServoFrame) -> Segmentation:
        ids = self.camera.ids(frame.seq)
        if ids is None or self.box is None:
            return Segmentation(None, 0.0)
        mask = ids == self.box
        return Segmentation(mask if mask.any() else None, self.score)

    def close(self) -> None:
        self.box = None


class SimContact:
    """Contact when the fingertips reach into a box of the world.

    ``tip`` gives the gripper tip's torso-frame pose; the fingertips are
    ``finger_m`` past it along the tip's -Z (the way the fingers point).
    """

    def __init__(
        self,
        camera: SimCamera,
        tip: Callable[[], Pose],
        *,
        finger_m: float = 0.0,
        margin_m: float = 0.002,
    ) -> None:
        self.camera = camera
        self.tip = tip
        self.finger_m = finger_m
        self.margin_m = margin_m

    def __call__(self) -> str | None:
        p, R = self.tip()
        finger = (
            np.asarray(p, np.float64) - np.asarray(R, np.float64)[:, 2] * self.finger_m
        )
        w = self.camera.T_world_torso @ np.append(finger, 1.0)
        for box in self.camera.world.boxes:
            lo, hi = box.bounds()
            if np.all(w[:3] >= lo - self.margin_m) and np.all(
                w[:3] <= hi + self.margin_m
            ):
                return "the object" if box.z0 > 0 else "the table"
        return None
