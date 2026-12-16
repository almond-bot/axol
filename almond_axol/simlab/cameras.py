"""The robot's three cameras, rendered from the physics.

A process for each (:func:`render_loop`, started by :class:`CameraRig`) keeps
rendering the head camera and both wrist cameras from the world's newest
snapshot. Each frame's image and depth go into the same shared memory block
the real cameras write (``video/depth_frames.DepthMapWriter``), so the 3D
scene's worker reads them as it reads a ZED: it cleans them, cuts the robot
out, fits the floor and fuses them.

**Depth as the cameras give it.** Its error grows with the square of the
distance and comes in soft patches, as a stereo camera's does. Nothing is
nearer than 3 cm, a thing hidden from the second lens has no depth, and shiny
things have holes. The head camera puts a desk about 1 cm low. Every camera is
turned a little from its calibration (``WorldConfig``).

Beside each frame the renderer keeps which shape every pixel shows
(:class:`Masks`). Only the simulated vision model (:mod:`.segmenter`) and the
score may read them.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any

import numpy as np

_logger = logging.getLogger(__name__)

# Pictures and frames whose shapes are kept for each camera.
MASKS_KEPT, TIMES_KEPT = 20, 64
# A camera whose picture doesn't change gives this many frames a second.
STILL_FPS = 1.25


@dataclass(frozen=True)
class Camera:
    """One camera as the robot's depth pipeline sees it."""

    slot: str
    model: str
    serial: int
    link: str
    hides: int
    """The renderer group of its own housing."""
    width: int
    height: int
    focal: float
    """Pixels, at ``width``."""
    baseline: float
    noise: float
    """Spread of a plane's depth (m) ..."""
    noise_at: float
    """... at this distance (m)."""
    fps: float
    low: float = 0.0
    """How far behind the surface it puts a desk (m)."""

    @property
    def K(self) -> tuple[float, float, float, float]:
        return (
            self.focal, self.focal, (self.width - 1) / 2.0, (self.height - 1) / 2.0
        )  # fmt: skip


# Focal lengths from the robots' factory files (735 and 944 pixels at 1920).
CAMERAS: dict[str, Camera] = {
    "overhead": Camera(
        "overhead", "ZED X Mini", 51617969, "head_camera_left_optical", 1,
        1280, 800, 490.0, 0.050, 0.0025, 0.9, 2.5, low=0.010,
    ),
    "left_arm": Camera(
        "left_arm", "ZED X Nano", 91225138, "left_wrist_nano_left_optical", 4,
        960, 600, 472.2, 0.018, 0.0005, 0.17, 3.0,
    ),
    "right_arm": Camera(
        "right_arm", "ZED X Nano", 97090500, "right_wrist_nano_left_optical", 5,
        960, 600, 472.2, 0.018, 0.0005, 0.17, 3.0,
    ),
}  # fmt: skip
NEAREST_M = 0.03
# What moves less than this in a picture (pixels) leaves it as it is.
STILL_PX = 0.15
# A desk is about this far from the head camera, and the floor twice that:
# what it has wrong at a desk it hasn't at the floor.
LOW_AT_M, LOW_OVER_M = 0.85, 0.45


class Masks:
    """The last frames' shapes by pixel (geom numbers, -1: none), by camera
    and capture time, in shared memory. The frames of a scene that stands
    still share one picture, so many of them are kept."""

    def __init__(self, name: str | None = None, *, create: bool = False) -> None:
        self.sizes = {s: (c.height, c.width) for s, c in CAMERAS.items()}
        self._offsets: dict[str, int] = {}
        at = 0
        for slot, (h, w) in self.sizes.items():
            self._offsets[slot] = at
            at += TIMES_KEPT * 16 + MASKS_KEPT * h * w * 2
        self._shm = shared_memory.SharedMemory(
            name=name, create=create, size=at, track=create
        )
        self._own = create
        self.name = self._shm.name
        self._frame = dict.fromkeys(self.sizes, -1)
        self._image = dict.fromkeys(self.sizes, -1)
        if create:
            for slot in self.sizes:
                self._index(slot)[:] = -1.0

    def _index(self, slot: str) -> np.ndarray:
        """Each kept frame's time and the number of its picture."""
        return np.ndarray(
            (TIMES_KEPT, 2), np.float64, self._shm.buf, self._offsets[slot]
        )

    def _images(self, slot: str) -> np.ndarray:
        h, w = self.sizes[slot]
        return np.ndarray(
            (MASKS_KEPT, h, w), np.int16, self._shm.buf,
            self._offsets[slot] + TIMES_KEPT * 16,
        )  # fmt: skip

    def put(self, slot: str, t: float, ids: np.ndarray | None) -> None:
        """Keep the shapes of the frame taken at ``t``; None: as the last."""
        index = self._index(slot)
        if ids is not None:
            self._image[slot] += 1
            k = self._image[slot]
            # Frames whose picture this one overwrites are gone.
            index[index[:, 1] <= k - MASKS_KEPT, 0] = -1.0
            self._images(slot)[k % MASKS_KEPT] = ids
        self._frame[slot] = i = (self._frame[slot] + 1) % TIMES_KEPT
        index[i, 0] = -1.0
        index[i, 1] = self._image[slot]
        index[i, 0] = t

    def get(self, slot: str, t: float) -> np.ndarray | None:
        """The shapes in the frame ``slot`` took at ``t``, or None when it is
        too long ago."""
        if slot not in self.sizes:
            return None
        index = self._index(slot)
        i = int(np.argmin(np.abs(index[:, 0] - t)))
        if abs(float(index[i, 0]) - t) > 1e-4:
            return None
        out = self._images(slot)[int(index[i, 1]) % MASKS_KEPT].copy()
        return out if abs(float(index[i, 0]) - t) <= 1e-4 else None

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._shm.close()
            if self._own:
                self._shm.unlink()


class StateBlock:
    """The world's newest snapshot for the renderer: a sequence number before
    and after it, its time, and whether to render at all."""

    # Sequence before and after, time, running, stop, and up to when each
    # camera has looked, in CAMERAS' order.
    HEAD = 5 + len(CAMERAS)

    def __init__(self, size: int, name: str | None = None) -> None:
        self._shm = shared_memory.SharedMemory(
            name=name, create=name is None, size=(size + self.HEAD) * 8,
            track=name is None,
        )  # fmt: skip
        self._own = name is None
        self.name = self._shm.name
        self.size = size
        self._all = np.ndarray((size + self.HEAD,), np.float64, self._shm.buf)
        if self._own:
            self._all[:] = 0.0

    def looked(self, slot: str, t: float) -> None:
        """``slot``'s camera has seen the world as it was at ``t``."""
        self._all[5 + list(CAMERAS).index(slot)] = t

    @property
    def behind(self) -> float:
        """Up to when every camera has looked."""
        return float(self._all[5 : self.HEAD].min())

    def write(self, t: float, values: np.ndarray) -> None:
        a = self._all
        a[0] += 1
        a[2] = t
        a[self.HEAD :] = values
        a[1] = a[0]

    def read(self) -> tuple[float, np.ndarray] | None:
        a = self._all
        for _ in range(20):
            end = a[1]
            if end == 0:
                return None
            t, values = float(a[2]), a[self.HEAD :].copy()
            if a[0] == end:
                return t, values
            time.sleep(0.0002)
        return None

    @property
    def running(self) -> bool:
        return bool(self._all[3])

    @running.setter
    def running(self, on: bool) -> None:
        self._all[3] = 1.0 if on else 0.0

    @property
    def stop(self) -> bool:
        return bool(self._all[4])

    @stop.setter
    def stop(self, on: bool) -> None:
        self._all[4] = 1.0 if on else 0.0

    def close(self) -> None:
        self._all = np.zeros(self.HEAD)
        with contextlib.suppress(Exception):
            self._shm.close()
            if self._own:
                self._shm.unlink()


class Eye:
    """Renders one model through the robot's cameras: image, depth, shapes."""

    def __init__(self, model: Any, data: Any) -> None:
        import mujoco  # noqa: PLC0415

        self.mj, self.model, self.data = mujoco, model, data
        self._renderers: dict[tuple[int, int], Any] = {}

    def _renderer(self, w: int, h: int) -> Any:
        if (w, h) not in self._renderers:
            self._renderers[(w, h)] = self.mj.Renderer(self.model, height=h, width=w)
        return self._renderers[(w, h)]

    def look(
        self, camera: str, w: int, h: int, *, hide: tuple[int, ...] = ()
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(rgb, depth, shapes)`` through the model's ``camera``. Kinematics
        must be up to date (:meth:`update`)."""
        mj = self.mj
        r = self._renderer(w, h)
        option = mj.MjvOption()
        option.geomgroup[:] = 1
        option.geomgroup[3] = 0
        for group in hide:
            option.geomgroup[group] = 0
        r.update_scene(self.data, camera=camera, scene_option=option)
        rgb = r.render().copy()
        # Shapes and depth from one more pass, drawn in plain numbers.
        scene = r.scene
        flags = scene.flags.copy()
        scene.flags[mj.mjtRndFlag.mjRND_SEGMENT] = True
        scene.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = True
        context, rect = r._mjr_context, r._rect  # noqa: SLF001
        mj.mjr_render(rect, scene, context)
        numbers = np.empty((h, w, 3), np.uint8)
        raw = np.empty((h, w), np.float32)
        mj.mjr_readPixels(numbers, raw, rect, context)
        np.copyto(scene.flags, flags)
        seg = numbers[..., 0].astype(np.int32)
        seg += numbers[..., 1].astype(np.int32) << 8
        seg += numbers[..., 2].astype(np.int32) << 16
        table = np.full(scene.ngeom + 2, -1, np.int16)
        for g in scene.geoms[: scene.ngeom]:
            if g.segid >= 0 and g.objtype == mj.mjtObj.mjOBJ_GEOM:
                table[g.segid + 1] = g.objid
            elif g.segid >= 0 and g.objtype == mj.mjtObj.mjOBJ_FLEX:
                table[g.segid + 1] = -2 - g.objid
        shapes = table[np.minimum(seg, scene.ngeom + 1)]
        extent = self.model.stat.extent
        near = float(self.model.vis.map.znear * extent)
        far = float(self.model.vis.map.zfar * extent)
        c = 0.5 * (far + near) / (far - near) - 0.5
        d = far * near / (far - near)
        depth = (d / (raw.astype(np.float64) + c)).astype(np.float32)
        depth[raw <= 0] = 0.0
        return rgb, np.flipud(depth), np.flipud(shapes)

    def update(self) -> None:
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_camlight(self.model, self.data)
        if self.model.nflex:
            self.mj.mj_flex(self.model, self.data)

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()


class Picture:
    """What a camera saw, and whether it would see the same now."""

    def __init__(self, eye: Eye, camera: Camera, *, sharp: bool) -> None:
        self.camera, self.sharp = camera, sharp
        w, h = camera.width, camera.height
        k = 1 if sharp else 2
        rgb, depth, shapes = eye.look(
            f"cam/{camera.slot}", w // k, h // k, hide=(camera.hides,)
        )
        if k > 1:
            import cv2  # noqa: PLC0415

            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            depth = depth.repeat(k, 0).repeat(k, 1)
            shapes = shapes.repeat(k, 0).repeat(k, 1)
        self.images = (rgb, np.ascontiguousarray(depth), np.ascontiguousarray(shapes))
        self._view = self._from(eye)
        self._colours = eye.model.geom_rgba.copy()
        self._flexes = eye.data.flexvert_xpos.copy()

    def _from(self, eye: Eye) -> tuple[np.ndarray, np.ndarray]:
        """Every shape's place and a point off its middle, from the camera."""
        m, d = eye.model, eye.data
        i = eye.mj.mj_name2id(m, eye.mj.mjtObj.mjOBJ_CAMERA, f"cam/{self.camera.slot}")
        R = d.cam_xmat[i].reshape(3, 3)
        at = (d.geom_xpos - d.cam_xpos[i]) @ R
        # A corner of each, to see it turn.
        half = m.geom_aabb[:, 3:] * (1.0, 0.7, 0.4)
        turned = np.einsum("nij,nj->ni", d.geom_xmat.reshape(-1, 3, 3), half) @ R
        return at, turned

    def changed(self, eye: Eye) -> bool:
        """Whether anything in view moved, or came into view."""
        m = eye.model
        at, turned = self._from(eye)
        before_at, before_turned = self._view
        # In pixels: how far it moved over how far away it is.
        away = np.maximum(-at[:, 2], 0.05)
        moved = np.linalg.norm(at - before_at, axis=1)
        moved += np.linalg.norm(turned - before_turned, axis=1)
        moved = moved / away * self.camera.focal > STILL_PX
        moved |= (m.geom_rgba != self._colours).any(axis=1)
        moved &= (m.geom_group != 3) & (m.geom_group != self.camera.hides)
        moved &= m.geom_rgba[:, 3] > 0
        if moved.any():
            r = m.geom_rbound
            wide = self.camera.width / 2.0 / self.camera.focal
            for p in (at, before_at):
                inside = (p[:, 2] < r) & (
                    np.abs(p[:, 0]) < wide * np.abs(p[:, 2]) + 1.5 * r + 0.02
                )
                tall = wide * self.camera.height / self.camera.width
                inside &= np.abs(p[:, 1]) < tall * np.abs(p[:, 2]) + 1.5 * r + 0.02
                if (moved & (inside | (r <= 0))).any():
                    return True
        verts = eye.data.flexvert_xpos
        return bool(verts.size and np.abs(verts - self._flexes).max() > 2e-4)


class DepthNoise:
    """Turns true depth into what a camera gives (see the module docs)."""

    def __init__(self, camera: Camera, shiny: np.ndarray, seed: int) -> None:
        import cv2  # noqa: PLC0415

        self.camera = camera
        self.shiny = shiny
        rng = self._rng = np.random.default_rng([seed, camera.serial])
        h, w = camera.height + 64, camera.width + 64
        soft = rng.normal(size=(h // 12 + 2, w // 12 + 2)).astype(np.float32)
        soft = cv2.resize(soft, (w, h), interpolation=cv2.INTER_CUBIC)
        fine = rng.normal(size=(h, w)).astype(np.float32)
        tile = 0.85 * soft / soft.std() + 0.5 * fine
        self._tile = tile / tile.std()
        self._columns = np.arange(camera.width, dtype=np.float32)
        away = np.arange(3000, dtype=np.float32) / 200.0
        self._low = camera.low * np.exp(-(((away - LOW_AT_M) / LOW_OVER_M) ** 2))
        self._low = self._low.astype(np.float32)
        self._holes = cv2.resize(
            rng.random((h // 6 + 1, w // 6 + 1)).astype(np.float32), (w, h),
            interpolation=cv2.INTER_NEAREST,
        )  # fmt: skip

    def __call__(self, depth: np.ndarray, shapes: np.ndarray) -> np.ndarray:
        cam = self.camera
        h, w = depth.shape
        dy, dx = (int(v) for v in self._rng.integers(0, 64, 2))
        z = depth.astype(np.float32, copy=False)
        out = self._tile[dy : dy + h, dx : dx + w] * z
        out *= z * np.float32(cam.noise / cam.noise_at**2)
        out += z
        if cam.low:
            # The bump round LOW_AT_M, by a table: exp of a whole picture is slow.
            out += self._low[np.minimum((z * 200.0).astype(np.int32), 2999)]
        # Where a surface in front keeps the second lens from seeing, on half
        # the rows.
        half = z[::2]
        across = self._columns[:w] - np.float32(cam.focal * cam.baseline) / np.maximum(
            half, np.float32(0.02)
        )
        nearest = np.minimum.accumulate(across[:, ::-1], axis=1)[:, ::-1]
        hidden = np.zeros(half.shape, bool)
        hidden[:, :-1] = nearest[:, 1:] < across[:, :-1] - 1.5
        bad = np.repeat(hidden, 2, axis=0)[:h]
        bad |= (z < NEAREST_M) | (z > 15.0)
        if self.shiny.any():
            share = self.shiny[np.maximum(shapes, 0)]
            bad |= (self._holes[dy : dy + h, dx : dx + w] < share) & (shapes >= 0)
        out[bad] = 0.0
        return out


def render_loop(
    model_path: str, state: str, masks: str, writers: dict[str, str],
    shiny: np.ndarray, seed: int, parent: int, rates: dict[str, float],
) -> None:  # fmt: skip
    """The renderer process: render whichever camera is due until told to
    stop, or the simulator is gone."""
    with contextlib.suppress(Exception):
        import ctypes  # noqa: PLC0415

        ctypes.CDLL(None).prctl(15, b"simlab-eyes", 0, 0, 0)
    import mujoco  # noqa: PLC0415

    from .world import load_snapshot  # noqa: PLC0415

    model = mujoco.MjModel.from_binary_path(model_path)
    data = mujoco.MjData(model)
    size = model.nq + 7 * model.nmocap + 4 * model.ngeom
    block = StateBlock(size, state)
    kept = Masks(masks)
    out = {slot: _Attached(slot, name) for slot, name in writers.items()}
    noise = {s: DepthNoise(CAMERAS[s], shiny, seed) for s in writers}
    eye = Eye(model, data)
    last = dict.fromkeys(writers, -1.0)
    shown = dict.fromkeys(writers, -1.0)
    drawn: dict[str, Picture] = {}
    try:
        while not block.stop and os.getppid() == parent:
            if not block.running:
                time.sleep(0.02)
                continue
            read = block.read()
            slot = min(last, key=lambda s: last[s])
            if read is None or read[0] < last[slot] + 0.95 / rates[slot]:
                time.sleep(0.002)
                continue
            t, values = read
            cam, before = CAMERAS[slot], drawn.get(slot)
            load_snapshot(model, data, values)
            eye.update()
            still = before is not None and not before.changed(eye)
            last[slot] = t
            if still and before is not None and before.sharp:
                # The same picture, with noise of its own, now and then.
                if t - shown[slot] < 1.0 / STILL_FPS:
                    block.looked(slot, t)
                    continue
            else:
                # While things move it draws a quarter of the pixels, as a
                # moving camera blurs: the 3D scene keeps no more.
                still = False
                before = drawn[slot] = Picture(eye, cam, sharp=before is None or
                                               not before.changed(eye))  # fmt: skip
            assert before is not None
            rgb, depth, shapes = before.images
            shown[slot] = t
            kept.put(slot, t, None if still else shapes)
            out[slot].publish(noise[slot](depth, shapes), rgb, t, cam.K, cam.baseline)
            block.looked(slot, t)
    finally:
        eye.close()
        block.close()
        kept.close()


class _Attached:
    """A ``DepthMapWriter`` on a block another process made: the simulator
    owns the blocks, so they go when it does."""

    def __init__(self, slot: str, name: str) -> None:
        from ..video import depth_frames as frames  # noqa: PLC0415

        cam = CAMERAS[slot]
        writer = frames.DepthMapWriter.__new__(frames.DepthMapWriter)
        writer.slot = slot
        writer.width, writer.height = cam.width, cam.height
        writer._slot_size = frames._sdm_slot_bytes(cam.width, cam.height)  # noqa: SLF001
        writer._shm = shared_memory.SharedMemory(name=name, track=False)  # noqa: SLF001
        writer._seq = 0  # noqa: SLF001
        self._writer = writer

    def publish(self, *args: Any) -> None:
        self._writer.publish(*args)


class CameraRig:
    """The simulator's side of the cameras: their shared memory, the process
    that fills it, and how the 3D scene finds them."""

    def __init__(self, world: Any, *, fps: float | None = None) -> None:
        import tempfile  # noqa: PLC0415

        from ..video.depth_frames import DepthMapWriter  # noqa: PLC0415

        self.world = world
        self._writers = {s: DepthMapWriter(s, c.width, c.height)
                         for s, c in CAMERAS.items()}  # fmt: skip
        self.masks = Masks(create=True)
        self.block = StateBlock(len(world.snapshot()))
        handle, self._model = tempfile.mkstemp(suffix=".mjb", prefix="simlab-")
        os.close(handle)
        world.mj.mj_saveModel(world.model, self._model, None)
        shiny = np.zeros(world.model.ngeom, np.float32)
        for i, k in enumerate(world.geom_thing):
            if k >= 0:
                shiny[i] = world.things[world.thing_names[k]].shiny
        rates = {s: float(fps or c.fps) for s, c in CAMERAS.items()}
        self._processes = [
            mp.get_context("spawn").Process(
                target=render_loop, name=f"simlab-{slot}", daemon=True,
                args=(
                    self._model, self.block.name, self.masks.name,
                    {slot: writer.name}, shiny, int(world.config.seed), os.getpid(),
                    rates,
                ),
            )
            for slot, writer in self._writers.items()
        ]  # fmt: skip
        for process in self._processes:
            process.start()

    def specs(self) -> list[Any]:
        """The depth sources for ``scene.feed.set_depth_sources``."""
        from ..scene.types import DepthSourceSpec  # noqa: PLC0415

        return [
            DepthSourceSpec(
                slot=slot, serial=cam.serial, model_name=cam.model, kind="depth-shm",
                shm_meta={
                    **self._writers[slot].meta, "fps": cam.fps,
                    "urdf": str(self.world.urdf),
                },
                calib_resolution="HD1200",
            )
            for slot, cam in CAMERAS.items()
        ]  # fmt: skip

    @property
    def alive(self) -> bool:
        return all(p.is_alive() for p in self._processes)

    def push(self, t: float) -> None:
        """Give the renderer the world as it is at ``t``."""
        self.block.write(t, self.world.snapshot())

    def close(self) -> None:
        self.block.stop = True
        for process in self._processes:
            process.join(5.0)
            if process.is_alive():
                process.terminate()
                process.join(2.0)
        for writer in self._writers.values():
            writer.close()
        self.masks.close()
        self.block.close()
        with contextlib.suppress(OSError):
            os.unlink(self._model)
