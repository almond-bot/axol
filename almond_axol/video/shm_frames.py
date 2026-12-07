"""Camera and state transport across the relay/recorder boundary.

``collect-data`` needs camera samples and matching robot state in its recorder,
but running camera grab + NVENC encode + aiortc WebRTC in the control process
starves the teleop/IK loops (see :mod:`almond_axol.video.video_proc`). The relay
subprocess therefore owns the cameras and does all the heavy work. The primary
path carries GDP-wrapped H.264 access units and their sensor PTS from ``shmsink``
to :class:`EncodedAuReader`; legacy/fallback paths carry raw NV12 or RGB frames.
A separate bounded snapshot ring carries the control loop's timestamped
joint/action history, so the recorder can choose the state nearest each exposure
without touching the hot control path.

Raw-frame fallback layout (one :class:`SharedMemory` block per camera source):

    [ meta: seq, slot, cap_ts, recv_ts, capacity,
            slot_seq[N], slot_cap_ts[N], slot_recv_ts[N] ]
    [ buffer 0 ][ buffer 1 ] ... [ buffer N-1 ]

The ``N = _RAW_RING_SLOTS`` frame buffers form a ring of the most recent
exposures: the writer fills the slot after the one it last published, then
publishes the new ``slot`` + timestamps under a shared
:class:`multiprocessing.Condition` and notifies. A reader copies out of a slot
*outside* the lock. The per-slot odd/even sequence marks reuse before the writer
touches pixels and is checked again after the copy, so even a reader delayed
across multiple camera frames detects and retries a torn copy. Keeping a short
history (rather than the earlier double buffer) is what lets
:meth:`RawFrameReader.read_nearest` hand a policy the frame of *this* camera
exposed nearest another camera's newest exposure: the camera pipelines run at
different latencies, so "the newest frame of each" is not one synchronized set,
while "the frame nearest the slowest pipeline's newest exposure" is — and it is
already in the ring, so nobody waits for it.

Timestamps are ``time.perf_counter`` seconds. On Linux that is
``CLOCK_MONOTONIC``, which shares an origin across processes, so a ``cap_ts``
stamped in the relay subprocess stays directly comparable to the joint-sample
timestamps taken in the control process — preserving the image/joint alignment
the dataset relies on.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

_logger = logging.getLogger(__name__)

# Frames retained per camera source. At 60 fps this is ~130 ms of history —
# comfortably more than the spread between the stereo and mono pipelines'
# latencies that ``read_nearest`` has to reach back over (one to two frames on
# the Jetson), while an extra 7 RGB frames per source (~1.7 MB each at
# 960x540) is a few tens of MB of shared memory for the whole camera set.
_RAW_RING_SLOTS = 8

# ``read_nearest`` prefers the earlier of two retained frames about equally far
# from the target: the policy anchors on an exposure every camera has already
# reached, so a frame at or before it exists for every camera, while the one
# after it may not yet. Without the bias, a camera that skipped the anchor
# exposure picked either neighbour (a numeric tie at exactly one period each
# way), and two such cameras landing on opposite neighbours put the frame set
# 33 ms apart — 2-5 % of ticks on the bench, each a skipped policy tick.
_NEAREST_LATER_BIAS_S = 0.002

# Meta header: a single structured record at the front of each block. Padded to
# a multiple of 64 bytes so the frame buffers start cache-line aligned.
_META_DTYPE = np.dtype(
    [
        ("seq", "<i8"),
        ("slot", "<i8"),
        ("cap_ts", "<f8"),
        ("recv_ts", "<f8"),
        ("capacity", "<i8"),
        ("slot_seq", "<u8", (_RAW_RING_SLOTS,)),
        ("slot_cap_ts", "<f8", (_RAW_RING_SLOTS,)),
        ("slot_recv_ts", "<f8", (_RAW_RING_SLOTS,)),
    ]
)
_HEADER_BYTES = -(-_META_DTYPE.itemsize // 64) * 64

# Frames are RGB (3 channels): the VIC delivers RGBA, the writer drops alpha so
# only what the dataset stores crosses the boundary.
_CHANNELS = 3

# Snapshot history retains a little over four seconds at the 120 Hz control rate.
# Camera AUs normally arrive only a few frames late, but this leaves generous
# headroom for encoder / recorder startup and short scheduling stalls while
# keeping the block tiny (roughly 130 KiB for the usual 28-value snapshot).
_SNAP_RING_CAPACITY = 512

# Header publication is separate from each slot's seqlock. A writer commits a
# slot first, then advances ``published``; readers use ``generation`` to reject a
# slot that wrapped while they were inspecting it. All fields are naturally
# aligned, fixed-width values so the same layout is valid in both processes.
_SNAP_HEADER_DTYPE = np.dtype(
    [("published", "<u8"), ("capacity", "<u4"), ("width", "<u4")]
)
_SNAP_HEADER_BYTES = 64
_SNAP_SLOT_META_DTYPE = np.dtype([("seq", "<u8"), ("generation", "<u8")])


# The ring is single-writer / single-reader and *lock-free*: the 120 Hz control
# thread must never wait on the recorder. An earlier design shared a SemLock;
# the recorder held it for three bulk copies (~50 us) but, being a CFS thread
# on the loaded background cores, it was regularly descheduled mid-hold. On
# 2026-09-03 that produced ~2,500 skipped control samples per hour and holds of
# 50-113 ms; every hold over 50 ms left a camera exposure without a robot state
# within ``_STATE_ALIGNMENT_WARN_S`` and discarded the episode (6 of 15 that
# day). Now the reader copies the ring optimistically and re-validates the
# slot metadata afterwards; a copy the writer raced is simply retaken.
#
# Retries only happen when a write overlapped the ~50 us copy (about 0.6 % of
# reads at 120 Hz), so this bound is only reached if the reader is being
# preempted over and over; the caller then treats the read as a transient miss.
_SNAP_READ_ATTEMPTS = 16
# The slot the writer is about to reuse (and the few after it, should the
# reader have been descheduled for several control ticks mid-copy) may be
# mid-write or already carry a newer generation. Skip forward over that many
# oldest generations before declaring the copy unusable.
_SNAP_OLDEST_SKIP = 8


def _snapshot_block_size(width: int, capacity: int = _SNAP_RING_CAPACITY) -> int:
    return (
        _SNAP_HEADER_BYTES
        + capacity * _SNAP_SLOT_META_DTYPE.itemsize
        + capacity * width * np.dtype("<f8").itemsize
    )


_GST_READER_STOP_TIMEOUT_S = 2.0


def _set_gst_state_checked(pipeline: Any, gst: Any, state: Any, *, label: str) -> None:
    """Change state and turn GStreamer's non-exception failure into an error."""
    result = pipeline.set_state(state)
    state_change_return = getattr(gst, "StateChangeReturn", None)
    failure = (
        getattr(state_change_return, "FAILURE", None)
        if state_change_return is not None
        else None
    )
    if failure is not None and result == failure:
        raise RuntimeError(f"{label} GStreamer pipeline rejected state {state!s}")


def _disconnect_gst_pull_reader(reader: Any, *, label: str) -> None:
    """Stop one appsink pull owner without losing a live thread/pipeline.

    Setting the pipeline to NULL first is the cancellation mechanism for a
    native ``try-pull-sample`` call. Ownership fields are cleared only after
    both that transition and thread exit are proved; retaining them lets the
    recorder's second cleanup pass retry an uncertain teardown.
    """
    reader._stop.set()
    pipeline = reader._pipeline
    thread = reader._thread
    primary_error: BaseException | None = None

    def remember(error: BaseException) -> None:
        nonlocal primary_error
        if primary_error is None:
            primary_error = error
        else:
            primary_error.add_note(
                f"additional {label} teardown failure: {type(error).__name__}: {error}"
            )

    if pipeline is not None:
        try:
            _set_gst_state_checked(
                pipeline,
                reader._gst,
                reader._gst.State.NULL,
                label=label,
            )
        except BaseException as error:
            remember(error)

    if thread is not None:
        try:
            if thread.is_alive():
                thread.join(timeout=_GST_READER_STOP_TIMEOUT_S)
            thread_alive = thread.is_alive()
        except BaseException as error:
            remember(error)
        else:
            if thread_alive:
                remember(
                    RuntimeError(
                        f"{label} pull thread did not stop within "
                        f"{_GST_READER_STOP_TIMEOUT_S:g}s; reader ownership "
                        "remains uncertain"
                    )
                )
            else:
                reader._thread = None

    if primary_error is None:
        reader._pipeline = None
        reader._sink = None
        return
    raise primary_error


def _block_size(width: int, height: int) -> int:
    return _HEADER_BYTES + _RAW_RING_SLOTS * width * height * _CHANNELS


def rgba_to_rgb(rgba: "NDArray[Any]", out: "NDArray[Any]") -> None:
    """Drop the alpha channel of an ``(H, W, 4)`` frame into ``out`` ``(H, W, 3)``.

    numpy's strided ``out[...] = rgba[:, :, :3]`` takes ~4.3 ms per 960x600
    frame on the Jetson Orin (a generic 3-of-4-byte gather); at four sources
    x 60 fps that is more than one core of the relay's Python, under the GIL
    — the relay fell behind and dropped ~15 % of exposures on 2026-09-14.
    OpenCV's SIMD ``cvtColor`` does the same copy in ~0.4 ms, so use it when
    it is importable and fall back to numpy otherwise.
    """
    try:
        import cv2

        cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB, dst=out)
    except Exception:  # noqa: BLE001 - cv2 missing or refusing this layout
        np.copyto(out, rgba[:, :, :_CHANNELS])


class RawFrameWriter:
    """Relay-subprocess side: publish raw RGB frames into shared memory.

    One per camera source (a mono camera or one eye of a stereo pair). Created
    with :meth:`create`, which allocates the backing block; the auto-generated
    :attr:`name` is sent to the control process so it can attach a
    :class:`RawFrameReader`.
    """

    def __init__(self, shm: Any, width: int, height: int, cond: Any) -> None:
        self._shm = shm
        self.name = shm.name
        self.width = width
        self.height = height
        self._cond = cond
        self._meta = np.ndarray((1,), dtype=_META_DTYPE, buffer=shm.buf)
        self._bufs = _frame_views(shm.buf, width, height)
        self._next_slot = 0
        self._meta["seq"][0] = 0
        self._meta["slot"][0] = 0
        self._meta["capacity"][0] = _RAW_RING_SLOTS
        self._meta["slot_seq"][0, :] = 0
        self._meta["slot_cap_ts"][0, :] = 0.0
        self._meta["slot_recv_ts"][0, :] = 0.0

    @classmethod
    def create(cls, width: int, height: int, cond: Any) -> "RawFrameWriter":
        shm = shared_memory.SharedMemory(create=True, size=_block_size(width, height))
        return cls(shm, width, height, cond)

    def publish(self, rgba: "NDArray[Any]", cap_ts: float, recv_ts: float) -> None:
        """Copy one frame's RGB into the oldest ring slot and commit it.

        ``rgba`` is an ``(H, W, 4)`` view over the GStreamer buffer (valid only
        for this call); the copy into shared memory drops alpha
        (:func:`rgba_to_rgb`).
        """
        slot = self._next_slot
        # Mark this physical slot busy before touching its pixels. Readers copy
        # outside the shared lock; the odd/even slot generation lets them
        # detect reuse that has started but is not published yet.
        with self._cond:
            slot_seq = int(self._meta["slot_seq"][0, slot])
            if slot_seq & 1:
                slot_seq += 1
            self._meta["slot_seq"][0, slot] = slot_seq + 1
        rgba_to_rgb(rgba, self._bufs[slot])
        with self._cond:
            self._meta["slot_cap_ts"][0, slot] = cap_ts
            self._meta["slot_recv_ts"][0, slot] = recv_ts
            self._meta["slot_seq"][0, slot] = slot_seq + 2
            self._meta["slot"][0] = slot
            self._meta["cap_ts"][0] = cap_ts
            self._meta["recv_ts"][0] = recv_ts
            self._meta["seq"][0] += 1
            self._cond.notify_all()
        self._next_slot = (slot + 1) % _RAW_RING_SLOTS

    def close(self) -> None:
        # Drop numpy views into the buffer before releasing it.
        self._meta = None  # type: ignore[assignment]
        self._bufs = None  # type: ignore[assignment]
        try:
            self._shm.close()
            self._shm.unlink()
        except Exception:  # noqa: BLE001 - best-effort teardown
            pass


class RawFrameReader:
    """Control-process side: a camera-shaped view over a writer's frames.

    Implements the slice of the ``ZedCamera`` interface the dataset capture
    thread and ``AxolRobot`` use — ``read_at_or_after`` / ``read_latest`` /
    ``read_latest_with_ts`` plus ``width`` / ``height`` / ``fps`` / ``connect``
    / ``disconnect`` / ``is_connected`` — so it drops straight into
    ``robot.cameras`` with no other changes, and adds the history reads the
    policy observation uses (``latest_capture_ts`` / ``read_nearest``).
    """

    def __init__(self, name: str, width: int, height: int, fps: int, cond: Any) -> None:
        self._shm = shared_memory.SharedMemory(name=name)
        self.width = width
        self.height = height
        self.fps = fps
        self._cond = cond
        self._meta = np.ndarray((1,), dtype=_META_DTYPE, buffer=self._shm.buf)
        self._bufs = _frame_views(self._shm.buf, width, height)

    @property
    def is_connected(self) -> bool:
        return self._shm is not None

    def connect(self, warmup: bool = True) -> None:
        """No-op: the relay subprocess owns and opens the camera."""

    def _copy_slot(self, slot: int) -> "NDArray[Any]":
        return np.array(self._bufs[slot], dtype=np.uint8)

    def read_at_or_after(
        self, target: float, timeout_ms: float = 500
    ) -> tuple["NDArray[Any]", float, float]:
        """Block until a frame with ``cap_ts >= target`` is available; copy it."""
        deadline = time.perf_counter() + timeout_ms / 1000.0
        while True:
            with self._cond:
                while True:
                    seq = int(self._meta["seq"][0])
                    cap = float(self._meta["cap_ts"][0])
                    if seq > 0 and cap >= target:
                        slot = int(self._meta["slot"][0])
                        slot_seq = int(self._meta["slot_seq"][0, slot])
                        if slot_seq & 1:
                            continue
                        recv = float(self._meta["recv_ts"][0])
                        break
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"shared-memory camera timed out waiting for a frame "
                            f"at capture_perf_ts >= {target:.6f} after "
                            f"{timeout_ms:.1f}ms."
                        )
                    self._cond.wait(remaining)
            frame = self._copy_slot(slot)
            # Reacquire for a formal ARM memory barrier before checking whether
            # the writer lapped this out-of-lock copy and reused its slot.
            with self._cond:
                slot_stable = int(self._meta["slot_seq"][0, slot]) == slot_seq
            if slot_stable:
                return frame, cap, recv

    def read_latest_with_ts(self) -> tuple["NDArray[Any]", float, float]:
        while True:
            with self._cond:
                seq = int(self._meta["seq"][0])
                if seq == 0:
                    raise RuntimeError("shared-memory camera has no frames yet.")
                slot = int(self._meta["slot"][0])
                slot_seq = int(self._meta["slot_seq"][0, slot])
                if slot_seq & 1:
                    continue
                cap = float(self._meta["cap_ts"][0])
                recv = float(self._meta["recv_ts"][0])
            frame = self._copy_slot(slot)
            with self._cond:
                slot_stable = int(self._meta["slot_seq"][0, slot]) == slot_seq
            if slot_stable:
                return frame, cap, recv

    def latest_capture_ts(self) -> tuple[float, float] | None:
        """Return ``(cap_ts, recv_ts)`` of the newest published frame, or ``None``.

        Non-blocking and copies no pixels: the policy observation uses it to
        find the exposure every camera has reached before copying anything.
        """
        with self._cond:
            if int(self._meta["seq"][0]) == 0:
                return None
            return float(self._meta["cap_ts"][0]), float(self._meta["recv_ts"][0])

    def read_nearest(
        self, target: float, tolerance_s: float
    ) -> tuple["NDArray[Any]", float, float]:
        """Copy the retained frame exposed nearest ``target``.

        Never waits: the ring holds the last ``_RAW_RING_SLOTS`` exposures and
        the nearest one is returned as-is (a frame after ``target`` has to be
        ``_NEAREST_LATER_BIAS_S`` closer than one before it to win). Raises
        :class:`LookupError` when no retained frame lies within ``tolerance_s``
        of ``target`` (the history does not reach back that far, or the camera
        skipped that exposure) and :class:`RuntimeError` when nothing has been
        published yet.
        """
        while True:
            with self._cond:
                if int(self._meta["seq"][0]) == 0:
                    raise RuntimeError("shared-memory camera has no frames yet.")
                slot_seq = np.array(self._meta["slot_seq"][0], dtype=np.uint64)
                caps = np.array(self._meta["slot_cap_ts"][0], dtype=np.float64)
                recvs = np.array(self._meta["slot_recv_ts"][0], dtype=np.float64)
            # A slot is readable once it has been published (seq > 0) and is
            # not currently being overwritten (even seq).
            readable = (slot_seq > 0) & (slot_seq % 2 == 0)
            if not readable.any():
                # Only the single published frame exists and the writer is
                # reusing its slot right now; it publishes within a frame copy.
                time.sleep(0.0005)
                continue
            distance = np.abs(caps - target)
            ranked = np.where(
                readable,
                distance + np.where(caps > target, _NEAREST_LATER_BIAS_S, 0.0),
                np.inf,
            )
            slot = int(np.argmin(ranked))
            if distance[slot] > tolerance_s:
                raise LookupError(
                    f"no retained shared-memory frame within "
                    f"{tolerance_s * 1e3:.1f}ms of capture_perf_ts {target:.6f} "
                    f"(nearest is {distance[slot] * 1e3:.1f}ms away)"
                )
            frame = self._copy_slot(slot)
            with self._cond:
                slot_stable = int(self._meta["slot_seq"][0, slot]) == int(
                    slot_seq[slot]
                )
            if slot_stable:
                return frame, float(caps[slot]), float(recvs[slot])

    def read_latest(self, max_age_ms: int = 500) -> "NDArray[Any]":
        frame, _cap, recv = self.read_latest_with_ts()
        age_ms = (time.perf_counter() - recv) * 1e3
        if age_ms > max_age_ms:
            raise TimeoutError(
                f"latest shared-memory frame is {age_ms:.0f}ms old (> {max_age_ms})."
            )
        return frame

    def read(self) -> "NDArray[Any]":
        return self.read_at_or_after(0.0, timeout_ms=10000)[0]

    def disconnect(self) -> None:
        self._meta = None  # type: ignore[assignment]
        self._bufs = None  # type: ignore[assignment]
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:  # noqa: BLE001 - best-effort teardown
                pass
            self._shm = None  # type: ignore[assignment]

    # ZedCamera-compatible alias.
    close = disconnect


class GstShmFrameReader:
    """Recorder-side raw-frame source backed by a gst ``shmsrc`` → ``appsink``.

    The relay's raw branch writes NV12 frames to shared memory with gst's native
    (C) ``shmsink`` — no Python pull loop in the relay, so its interpreter is free
    for the latency-critical aiortc send (running the pull loop *in the relay* is
    what halved the send during recording and made the live feed laggy/grainy).
    This reader runs the matching ``shmsrc`` consumer in the **recorder** process,
    where the per-frame Python work lands on the recorder's own GIL and can't
    starve the relay's send. It exposes the same ``read_at_or_after`` /
    ``read_latest`` / ``connect`` / ``close`` slice of the camera interface as
    :class:`RawFrameReader`, so the capture loop and ``AxolRobot`` are unchanged.

    Frames are returned as **packed NV12**: a ``(height * 3 // 2, width)`` uint8
    array (the Y plane's ``height`` rows followed by the interleaved UV plane's
    ``height // 2`` rows). The recorder's NVENC encoder consumes this directly, so
    no colorspace convert or channel copy runs on the recorder's GIL per frame
    (the NV12→RGB conversion is done only on the sampled subset of frames folded
    into image stats). The VIC may emit rows padded to a stride wider than
    ``width``; :meth:`_pull_loop` de-pads to a packed buffer so the encoder's
    ``rawvideoparse format=nv12`` (which assumes ``stride == width``) is always
    fed a correct layout.

    Shared memory carries no buffer PTS, so each frame is stamped
    ``recv_perf - latency_s`` (``latency_s`` a relay-reported pipeline-latency
    scalar) on the shared ``perf_counter`` clock — an approximation of the
    per-frame :meth:`~almond_axol.video.gst_zed._GstPipelineBase._cap_perf_from_pts`
    compensation. A small constant bias only shifts all images uniformly vs the
    joint samples, within the capture loop's frame tolerance.
    """

    def __init__(
        self,
        socket_path: str,
        caps: str,
        width: int,
        height: int,
        fps: int,
        latency_s: float,
    ) -> None:
        from .gst_zed import _require_gst

        self._gst, _ = _require_gst()
        self.width = width
        self.height = height
        self.fps = fps
        self._latency_s = latency_s
        # Packed NV12 rows for one frame: Y (height) + interleaved UV (height/2).
        self._nv12_rows = height * 3 // 2
        self._lock = threading.Lock()
        self._new_frame = threading.Event()
        self._frame: NDArray[Any] | None = None
        self._cap_ts: float | None = None
        self._recv_ts: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sink: Any = None
        self._pipeline = self._gst.parse_launch(
            f"shmsrc socket-path={socket_path} is-live=true do-timestamp=true "
            f"! {caps} ! appsink name=raw emit-signals=false max-buffers=2 "
            "drop=true sync=false"
        )

    @property
    def is_connected(self) -> bool:
        return self._pipeline is not None

    def connect(self, warmup: bool = True) -> None:
        """Start the shmsrc pipeline + pull thread (relay owns the camera)."""
        del warmup
        if self._pipeline is None:
            raise RuntimeError("shmsrc raw-frame reader has already been closed")
        if self._thread is not None:
            raise RuntimeError("shmsrc raw-frame reader is already connected")
        self._stop.clear()
        try:
            self._sink = self._pipeline.get_by_name("raw")
            if self._sink is None:
                raise RuntimeError("shmsrc raw-frame pipeline has no appsink 'raw'")
            _set_gst_state_checked(
                self._pipeline,
                self._gst,
                self._gst.State.PLAYING,
                label="shmsrc raw-frame reader",
            )
            self._thread = threading.Thread(
                target=self._pull_loop, name="recorder-shmsrc", daemon=True
            )
            self._thread.start()
        except BaseException as error:
            try:
                self.disconnect()
            except BaseException as cleanup_error:
                error.add_note(
                    "shmsrc raw-frame reader startup cleanup failed: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
            raise

    def _pull_loop(self) -> None:
        Gst = self._gst
        w = self.width
        rows = self._nv12_rows
        while not self._stop.is_set():
            sample = self._sink.emit("try-pull-sample", Gst.SECOND // 2)
            if sample is None:
                continue  # valve closed (not recording) or starting up — idle
            recv_perf = time.perf_counter()
            buf = sample.get_buffer()
            ok, mapinfo = buf.map(Gst.MapFlags.READ)
            if not ok:
                continue
            try:
                nv12 = self._pack_nv12(
                    np.frombuffer(mapinfo.data, dtype=np.uint8), w, rows
                )
            finally:
                buf.unmap(mapinfo)
            if nv12 is None:
                continue
            with self._lock:
                self._frame = nv12
                self._cap_ts = recv_perf - self._latency_s
                self._recv_ts = recv_perf
            self._new_frame.set()

    @staticmethod
    def _pack_nv12(arr: "NDArray[Any]", w: int, rows: int) -> "NDArray[Any] | None":
        """Copy the mapped buffer into a packed ``(rows, w)`` NV12 array.

        The VIC may pad each row to a stride wider than ``w`` (the buffer is then
        ``stride * rows`` bytes, with both planes sharing the stride). Slice each
        row back to ``w`` so the encoder's packed ``rawvideoparse`` reads correct
        Y/UV planes; when unpadded (``stride == w``) this is a plain copy.
        """
        if arr.size < w * rows:
            return None
        stride = arr.size // rows
        if stride == w:
            return arr[: w * rows].reshape(rows, w).copy()
        return np.ascontiguousarray(arr[: stride * rows].reshape(rows, stride)[:, :w])

    def read_at_or_after(
        self, target: float, timeout_ms: float = 500
    ) -> tuple["NDArray[Any]", float, float]:
        """Block until a frame with ``cap_ts >= target`` is available; return it."""
        deadline = time.perf_counter() + timeout_ms / 1000.0
        while True:
            self._new_frame.clear()
            with self._lock:
                frame, cap, recv = self._frame, self._cap_ts, self._recv_ts
            if (
                frame is not None
                and cap is not None
                and recv is not None
                and cap >= target
            ):
                return frame, cap, recv
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(
                    f"shmsrc camera timed out waiting for a frame at "
                    f"capture_perf_ts >= {target:.6f} after {timeout_ms:.1f}ms."
                )
            self._new_frame.wait(timeout=remaining)

    def read_latest_with_ts(self) -> tuple["NDArray[Any]", float, float]:
        with self._lock:
            frame, cap, recv = self._frame, self._cap_ts, self._recv_ts
        if frame is None or cap is None or recv is None:
            raise RuntimeError("shmsrc camera has not captured any frames yet.")
        return frame, cap, recv

    def read_latest(self, max_age_ms: int = 500) -> "NDArray[Any]":
        frame, _cap, recv = self.read_latest_with_ts()
        age_ms = (time.perf_counter() - recv) * 1e3
        if age_ms > max_age_ms:
            raise TimeoutError(
                f"latest shmsrc frame is {age_ms:.0f}ms old (> {max_age_ms})."
            )
        return frame

    def read(self) -> "NDArray[Any]":
        return self.read_at_or_after(0.0, timeout_ms=10000)[0]

    def disconnect(self) -> None:
        _disconnect_gst_pull_reader(self, label="shmsrc raw-frame reader")

    # camera-compatible alias.
    close = disconnect


def _nal_type(header: int, codec: str) -> int:
    """NAL unit type from the first header byte (H.264: 5 bits, H.265: 6)."""
    return (header >> 1) & 0x3F if codec == "h265" else header & 0x1F


def _au_has_nal_type(
    au: bytes, wanted: range | tuple[int, ...], codec: str = "h264"
) -> bool:
    """Return whether an Annex-B access unit contains a requested NAL type."""
    i, n = 0, len(au)
    while i + 3 < n:
        if au[i] == 0 and au[i + 1] == 0:
            if au[i + 2] == 1:
                if _nal_type(au[i + 3], codec) in wanted:
                    return True
                i += 4
                continue
            if au[i + 2] == 0 and i + 4 < n and au[i + 3] == 1:
                if _nal_type(au[i + 4], codec) in wanted:
                    return True
                i += 5
                continue
        i += 1
    return False


# Coded-picture (VCL) and keyframe NAL types per codec. H.265's keyframes are
# its IRAP pictures (BLA, IDR, CRA): with every dataset frame intra-coded and
# no leading pictures, each one decodes on its own.
_VCL_NAL_TYPES = {"h264": range(1, 6), "h265": range(0, 32)}
_KEY_NAL_TYPES = {"h264": (5,), "h265": range(16, 22)}
ENCODED_CODECS = tuple(_VCL_NAL_TYPES)


def au_has_coded_slice(au: bytes, codec: str = "h264") -> bool:
    """True if the access unit holds a coded picture in ``codec``."""
    return _au_has_nal_type(au, _VCL_NAL_TYPES[codec], codec)


def au_is_keyframe(au: bytes, codec: str = "h264") -> bool:
    """True if the access unit decodes without any earlier picture."""
    return _au_has_nal_type(au, _KEY_NAL_TYPES[codec], codec)


def _au_has_coded_slice(au: bytes) -> bool:
    """True if the Annex-B access unit contains a VCL (coded-picture) NAL.

    Integrity guard for the one-AU-per-row contract: the relay's encoder could
    emit an access unit carrying only non-VCL NALs (access-unit delimiter / SPS /
    PPS / SEI / end-of-sequence) with no coded slice — e.g. a boundary AU when
    the dataset valve closes. Such an AU decodes to *no* picture, so muxing it as
    a dataset frame would occupy a PTS slot without yielding a retrievable frame
    and desync frame-count from row-count. Delivering only AUs with a coded slice
    keeps them aligned; a starved coded stream aborts the episode because a
    predictive AU cannot safely be duplicated. VCL NAL types are 1-5 (non-IDR
    .. IDR).

    Note: this only guards the one-AU-per-row count. The separate per-row
    timestamp precision the dataset needs (frame *k* within LeRobot's tolerance
    of ``k / fps``) is handled by the constant-fps re-stamp in the concat step
    (:func:`~almond_axol.recording.record_proc._concatenate_video_files_rebased`).
    """
    return _au_has_nal_type(au, range(1, 6))


def _au_is_idr(au: bytes) -> bool:
    """True only for an H.264 IDR AU, not merely a non-delta I-picture."""
    return _au_has_nal_type(au, (5,))


class EncodedAuReader:
    """Recorder-side source of the relay's pre-encoded H.264 access units.

    The relay's dataset branch encodes each camera to H.264 on the GPU, wraps the
    access units (including PTS/flags/caps) with ``gdppay``, and writes them to
    shared memory with gst's native (C) ``shmsink`` — no Python and no raw frame
    copy on the relay, and ~1 MB/s across the boundary instead of the ~51 MB/s
    the old raw NV12 path cost. This reader runs the matching ``shmsrc !
    gdpdepay`` consumer in the **recorder** process and hands the AUs to
    :class:`~almond_axol.lerobot.h264_mux_encoder.H264MuxStreamingEncoder`, which
    just muxes them (no re-encode).

    The dataset encoder is all-intra, so every AU is independently decodable.
    This reader still delivers AUs strictly in order via :meth:`read_next_au`;
    the capture loop consumes one per dataset row after it discards any leading
    AUs needed to form a synchronized row-zero cluster. A dedicated pull thread
    drains the (non-leaky) appsink. Before the first episode flush it discards
    validated startup AUs; afterwards it fills an in-process bounded queue.

    Each episode's mp4 starts on an IDR, and every following picture is also an
    IDR. GDP restores the original sensor-exposure PTS after shm;
    ``pts_perf_offset_s`` maps that pipeline running-time onto the system-wide
    ``perf_counter`` clock used by joint/action snapshots. The mp4's own timeline
    remains the constant-fps PTS the muxer assigns, independent of this physical
    capture timestamp.
    """

    def __init__(
        self,
        socket_path: str,
        width: int,
        height: int,
        fps: int,
        name: str | None = None,
        *,
        pts_perf_offset_s: float,
        capture_fps: int | None = None,
        codec: str = "h264",
        keyframe_interval: int | None = None,
    ) -> None:
        from .gst_zed import _DATASET_GOP_FRAMES, _require_gst

        if codec not in ENCODED_CODECS:
            raise ValueError(
                f"encoded dataset codec must be one of {ENCODED_CODECS}, got {codec!r}"
            )
        self.codec = codec
        self._gst, _ = _require_gst()
        self.width = width
        self.height = height
        self.fps = fps
        self.capture_fps = fps if capture_fps is None else int(capture_fps)
        if self.capture_fps < self.fps or self.fps <= 0:
            raise ValueError(
                f"capture fps ({self.capture_fps}) must be at least dataset "
                f"fps ({self.fps})"
            )
        self._name = name or socket_path
        self._pts_perf_offset_s = float(pts_perf_offset_s)
        if not np.isfinite(self._pts_perf_offset_s):
            raise ValueError("PTS/perf_counter offset must be finite")
        self._queue: deque[tuple[bytes, float, float]] = deque()
        # Never let a capture-loop failure turn into unbounded compressed-frame
        # growth while the operator continues moving before ending the take.
        # Overflow is fatal because it loses exposure/row alignment, even though
        # every retained all-intra frame remains independently decodable.
        self._queue_limit = max(60, 2 * fps)
        self._cond = threading.Condition()
        # Episode-start drain handshake. While the relay valve is closed the
        # pull worker discards until appsink has been quiet for one full poll,
        # then atomically arms the next actual IDR. This prevents an unobserved
        # old IDR in the GDP/shm tail from becoming the next episode's row zero.
        self._flush_requested = threading.Event()
        self._flush_complete = threading.Event()
        self._await_keyframe = True
        self._error: str | None = None
        self._permanent_error: str | None = None
        self._minimum_capture_perf = float("-inf")
        self._latest_capture_perf = float("-inf")
        self._episode_cutoff_active = False
        self._first_sample = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sink: Any = None
        # The relay promises an all-intra dataset stream. Verify that contract in
        # the reader too: accepting one predictive picture would make startup
        # realignment unsafe and reintroduce the hidden encoder-GOP phase race.
        # An MCAP take may ask for a longer ``keyframe_interval``: the reader
        # then starts each episode on a keyframe and, after a lost frame, skips
        # to the next one, since the frames between depend on it.
        self._expected_gop = max(
            1,
            int(
                _DATASET_GOP_FRAMES if keyframe_interval is None else keyframe_interval
            ),
        )
        self._gop_warn_at = self._expected_gop + max(2, self._expected_gop // 2)
        self._since_keyframe = 0
        self._delivered = 0
        self._seen_first_au = False
        # Exposures the transport lost or delivered unusable *within the
        # current episode* (an upstream drop marked DISCONT, an AU that could
        # not be mapped, a PTS the sender lost). Under the recorder's fail-open
        # policy these are not fatal: the capture loop sees the resulting PTS
        # gap and repeats the prior IDR into it. Counted here so the recorder's
        # end-of-take quality summary can attribute the hole to the transport.
        self._lost_exposures = 0
        # gdpdepay restores the sender's serialized caps and buffer metadata.
        # Keep a fixed H.264 filter as an integrity check; h264parse re-derives
        # dimensions from the SPS and preserves the exposure PTS.
        # drop=false: never discard an exposure silently; the pull thread keeps
        # the appsink drained so it rarely back-pressures shmsrc.
        caps = (
            f"video/x-{codec},stream-format=byte-stream,alignment=au,"
            f"width={width},height={height},framerate={fps}/1"
        )
        self._pipeline = self._gst.parse_launch(
            f"shmsrc socket-path={socket_path} is-live=true do-timestamp=false "
            f"! gdpdepay ! {caps} ! {codec}parse "
            "! appsink name=au emit-signals=false max-buffers=60 drop=false sync=false"
        )

    @property
    def frames_are_independent(self) -> bool:
        """Whether callers may discard an AU without breaking later frames."""
        return self._expected_gop == 1

    @property
    def lost_exposures(self) -> int:
        """Exposures the transport lost or delivered unusable this episode."""
        with self._cond:
            return self._lost_exposures

    def reset_lost_exposures(self) -> None:
        """Start a new episode's transport-loss count."""
        with self._cond:
            self._lost_exposures = 0

    def _note_lost_exposure(self, what: str) -> None:
        """Count a single unusable/lost exposure and say so; not fatal.

        The exposure's cadence slot is simply empty from the recorder's point
        of view — the same PTS gap a source-side drop leaves — and the capture
        loop conceals it. Only the transport itself failing (pipeline error,
        no/invalid PTS on every AU, a predictive picture on an all-intra
        contract) remains a reader error.
        """
        with self._cond:
            self._lost_exposures += 1
            count = self._lost_exposures
        _logger.warning(
            "encoded-AU reader %s: %s near frame %d; the capture loop will "
            "conceal the missing exposure (%d lost this episode)",
            self._name,
            what,
            self._delivered,
            count,
        )

    @property
    def is_connected(self) -> bool:
        return self._pipeline is not None

    @property
    def pending(self) -> int:
        """Queued (undelivered) access units — a backlog/consumer-lag indicator."""
        with self._cond:
            return len(self._queue)

    def connect(self, warmup: bool = True) -> None:
        """Start shmsrc and verify that GDP delivers at least one coded AU."""
        self._sink = self._pipeline.get_by_name("au")
        self._pipeline.set_state(self._gst.State.PLAYING)
        try:
            self._thread = threading.Thread(
                target=self._pull_loop, name="recorder-au-shmsrc", daemon=True
            )
            self._thread.start()
        except BaseException:
            # A pipeline left PLAYING without its pull owner would hold the
            # shm socket and leak the appsink backlog; roll back before
            # surfacing the failure.
            self.disconnect()
            raise
        deadline = time.perf_counter() + 10.0
        while not self._first_sample.wait(0.05):
            with self._cond:
                error = self._permanent_error or self._error
            if error is not None:
                self.disconnect()
                raise RuntimeError(error)
            if time.perf_counter() >= deadline:
                self.disconnect()
                raise TimeoutError(
                    f"encoded-AU reader {self._name} received no GDP/H.264 "
                    "sample within 10s"
                )
        with self._cond:
            error = self._permanent_error or self._error
        if error is not None:
            self.disconnect()
            raise RuntimeError(error)

    def begin_flush(self) -> None:
        """Begin discarding transport tail while the relay valve is closed."""
        with self._cond:
            self._flush_complete.clear()
            self._flush_requested.set()
            self._queue.clear()
            self._cond.notify_all()

    def finish_flush(self, timeout_s: float = 2.0) -> None:
        """Wait until the pull worker observes a full quiet appsink interval."""
        if not self._flush_complete.wait(timeout_s):
            raise TimeoutError(
                f"encoded-AU reader {self._name} did not drain before episode start"
            )
        with self._cond:
            error = self._permanent_error or self._error
        if error is not None:
            raise RuntimeError(error)

    def flush(self) -> None:
        """Drain old AUs and re-arm keyframe-wait (call at episode start).

        ``_minimum_capture_perf`` is the newest sensor PTS this reader had
        already observed, not the host time at which ``flush`` runs. Exposure
        necessarily predates delivery, so a wall-time cutoff would reject the
        freshly reopened IDR and delay row zero by another frame. Queue clearing,
        strictly newer PTS, and the all-intra requirement together reject the
        previous episode's tail without confusing transport latency for age.
        """
        self.begin_flush()
        self.finish_flush()

    def _complete_flush(self) -> None:
        """Commit a requested flush after appsink has gone quiet."""
        with self._cond:
            if not self._flush_requested.is_set():
                return
            self._queue.clear()
            self._await_keyframe = True
            self._since_keyframe = 0
            self._seen_first_au = False
            self._minimum_capture_perf = self._latest_capture_perf
            self._episode_cutoff_active = True
            # Transport errors are permanent. Episode-local continuity errors
            # may recover after the relay closes immediately before an IDR.
            self._error = self._permanent_error
            self._flush_requested.clear()
            self._flush_complete.set()
            self._cond.notify_all()

    def _fail(self, message: str, *, permanent: bool = False) -> None:
        """Wake consumers with a fatal integrity error; keep draining gst."""
        with self._cond:
            if permanent:
                self._permanent_error = message
            if self._error is None:
                self._error = message
            self._queue.clear()
            self._cond.notify_all()

    def _check_bus_error(self) -> None:
        bus = self._pipeline.get_bus() if self._pipeline is not None else None
        if bus is None:
            return
        msg = bus.pop_filtered(self._gst.MessageType.ERROR | self._gst.MessageType.EOS)
        if msg is None:
            return
        if msg.type == self._gst.MessageType.ERROR:
            err, debug = msg.parse_error()
            detail = f": {debug}" if debug else ""
            reason = f"{err}{detail}"
        else:
            reason = "unexpected end of stream"
        self._fail(
            f"encoded-AU GStreamer pipeline failed on {self._name}: {reason}",
            permanent=True,
        )

    def _pull_loop(self) -> None:
        Gst = self._gst
        while not self._stop.is_set():
            flush_was_requested = self._flush_requested.is_set()
            sample = self._sink.emit("try-pull-sample", Gst.SECOND // 2)
            if sample is None:
                self._check_bus_error()
                # The whole quiet interval must begin after begin_flush(). A
                # request arriving near the end of an already-running empty
                # pull cannot certify that no delayed tail follows it.
                if flush_was_requested and self._flush_requested.is_set():
                    self._complete_flush()
                continue  # valve shut (not recording) or starting up — idle
            recv_perf = time.perf_counter()
            buf = sample.get_buffer()
            discont = buf.has_flags(Gst.BufferFlags.DISCONT)
            ok, mapinfo = buf.map(Gst.MapFlags.READ)
            if not ok:
                if self._episode_cutoff_active and self._seen_first_au:
                    self._note_lost_exposure("an AU could not be mapped")
                    self._resync_on_keyframe()
                continue
            try:
                au = bytes(mapinfo.data)
            finally:
                buf.unmap(mapinfo)
            # Drop non-VCL boundary AUs (no coded picture, e.g. the trailing AU
            # emitted when the valve closes): muxing one would make the video one
            # frame short of the dataset rows. See _au_has_coded_slice.
            if not au_has_coded_slice(au, self.codec):
                continue
            is_idr = au_is_keyframe(au, self.codec)
            if self.frames_are_independent and not is_idr:
                self._fail(
                    f"encoded AU on {self._name} is predictive but the dataset "
                    "encoder is configured all-intra",
                    permanent=True,
                )
                continue
            if buf.pts == Gst.CLOCK_TIME_NONE:
                self._fail(
                    f"encoded AU on {self._name} has no PTS; exact "
                    "image/state alignment is unavailable",
                    permanent=True,
                )
                continue
            # gdppay/gdpdepay normalizes a missing input PTS to zero. Zero is a
            # legitimate value only for the pipeline's very first frame; once
            # flush() establishes an episode boundary, seeing it means the
            # sender lost this AU's timestamp. The AU cannot be placed on the
            # row grid, so it is dropped and counted: the capture loop sees
            # the PTS gap and conceals the exposure instead of silently
            # filing the AU as an old frame (which would break exposure/row
            # accounting) or ending the take over one lost timestamp.
            if buf.pts == 0 and self._episode_cutoff_active:
                if self._seen_first_au:
                    self._note_lost_exposure(
                        "an AU arrived with PTS 0 (timestamp lost)"
                    )
                    self._resync_on_keyframe()
                continue
            capture_perf = buf.pts / 1e9 + self._pts_perf_offset_s
            if not np.isfinite(capture_perf):
                self._fail(
                    f"encoded AU on {self._name} has invalid PTS",
                    permanent=True,
                )
                continue
            # Publish readiness only after the timestamp has passed every
            # transport-integrity check.  connect() polls errors separately;
            # setting this event before _fail() creates a race where a malformed
            # first AU can make startup appear successful.
            self._first_sample.set()
            with self._cond:
                prior_latest = self._latest_capture_perf
                self._latest_capture_perf = max(prior_latest, capture_perf)
                if (
                    self._flush_requested.is_set()
                    or capture_perf <= self._minimum_capture_perf
                    or self._error is not None
                ):
                    continue
                # Before the first episode boundary, the relay's output queue
                # may intentionally shed AUs while shmsink waits for this late
                # reader. GStreamer marks the resumed stream DISCONT, and there
                # may be more than one such buffer. These startup AUs are never
                # recorded: the initial closed-valve flush below establishes a
                # strictly newer PTS cutoff and re-arms the first-IDR gate. Drain
                # them here so their expected discontinuities and volume cannot
                # fail connect() or overflow the bounded episode queue. Transport
                # and timestamp validation above remains fail-closed.
                if not self._episode_cutoff_active:
                    continue
                # A shmsrc DISCONT after the first AU means an upstream buffer was
                # dropped between the relay and here. On the all-intra contract
                # this AU is intact and the exposure(s) before it are simply
                # absent: the capture loop sees the PTS gap and repeats the prior
                # IDR into it. With a longer keyframe interval a predictive AU
                # here would decode against the lost frame, so the reader waits
                # for the next keyframe. Count it so the loss is attributed to the
                # transport rather than the source (the first AU legitimately
                # carries the startup discontinuity).
                if discont and self._seen_first_au and not self._await_keyframe:
                    self._note_lost_exposure(
                        "shmsrc marked a discontinuity (an upstream frame was dropped)"
                    )
                    if not self.frames_are_independent:
                        self._await_keyframe = True
                if self._await_keyframe:
                    if not is_idr:
                        continue  # wait for the episode's first IDR
                    self._await_keyframe = False
                    self._since_keyframe = 0
                elif is_idr:
                    self._since_keyframe = 0
                else:
                    self._since_keyframe += 1
                    if self._since_keyframe == self._gop_warn_at:
                        self._fail_keyframe_gap()
                        continue
                if len(self._queue) >= self._queue_limit:
                    self._error = (
                        f"encoded-AU backlog on {self._name} exceeded "
                        f"{self._queue_limit} frames; capture stopped draining "
                        "the encoded stream"
                    )
                    self._queue.clear()
                    self._cond.notify_all()
                    continue
                self._seen_first_au = True
                self._queue.append((au, capture_perf, recv_perf))
                self._delivered += 1
                self._cond.notify()

    def _resync_on_keyframe(self) -> None:
        """After a lost frame, drop predictive AUs until the next keyframe.

        Only with a keyframe interval longer than 1: on the all-intra contract
        every later AU still decodes on its own.
        """
        if self.frames_are_independent:
            return
        with self._cond:
            self._await_keyframe = True

    def _fail_keyframe_gap(self) -> None:
        """Reject a stream that lost a periodic IDR upstream."""
        self._fail(
            f"encoded-AU keyframe gap on {self._name} near frame "
            f"{self._delivered}: {self._since_keyframe} frames since the last "
            f"keyframe (expected about {self._expected_gop})"
        )

    def read_next_au(self, timeout_ms: float = 500) -> tuple[bytes, float, float]:
        """Pop the next access unit in order; block up to ``timeout_ms``.

        Returns ``(au_bytes, capture_perf_ts, recv_perf_ts)``. The capture time
        is the sender's sensor-exposure PTS mapped onto ``perf_counter``; receive
        time is retained for latency diagnostics. Raises :class:`RuntimeError`
        on a transport failure (pipeline error, predictive picture on the
        all-intra contract, no/invalid PTS, or a backlog the recorder stopped
        draining) and :class:`TimeoutError` if no fresh AU arrives in time. A
        single lost or unusable exposure is counted (:attr:`lost_exposures`)
        and left for the capture loop to conceal, not raised.
        """
        deadline = time.perf_counter() + timeout_ms / 1000.0
        with self._cond:
            while not self._queue:
                if self._error is not None:
                    raise RuntimeError(self._error)
                if self._stop.is_set():
                    raise RuntimeError(f"encoded-AU reader {self._name} is closed")
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError(
                        f"encoded-AU reader timed out after {timeout_ms:.1f}ms."
                    )
                self._cond.wait(remaining)
            return self._queue.popleft()

    def drain_aus(self) -> list[tuple[bytes, float, float]]:
        """Pop every queued access unit, oldest first, without waiting.

        Same tuples and errors as :meth:`read_next_au`, except that an empty
        queue returns ``[]`` instead of timing out.
        """
        with self._cond:
            if not self._queue:
                if self._error is not None:
                    raise RuntimeError(self._error)
                if self._stop.is_set():
                    raise RuntimeError(f"encoded-AU reader {self._name} is closed")
                return []
            out = list(self._queue)
            self._queue.clear()
            return out

    def wait_for_au(self, timeout_s: float) -> None:
        """Block until an access unit is queued, an error occurs, or timeout."""
        with self._cond:
            if not self._queue and self._error is None and not self._stop.is_set():
                self._cond.wait(timeout_s)

    def disconnect(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        _disconnect_gst_pull_reader(self, label="encoded-AU reader")

    # camera-compatible alias.
    close = disconnect


class SnapshotWriter:
    """Control-process side: publish timestamped joint/action snapshots.

    A bounded SPSC ring stores float64 records in the form
    ``[ts, *joint_obs_vals, *action_vals, intervention]`` (fixed key order;
    ``intervention`` is 0.0/1.0). Each slot has its own seqlock and logical
    generation, and the header's ``published`` high-water mark is advanced only
    after a slot is complete. There is no lock: :meth:`write` never blocks on
    the recorder (see :data:`_SNAP_READ_ATTEMPTS`); the reader detects a copy
    it raced against by re-checking the slot metadata and retakes it. The
    512-slot history spans >4 seconds at the 120 Hz control rate.
    """

    def __init__(
        self,
        obs_keys: list[str],
        action_keys: list[str],
        capacity: int = _SNAP_RING_CAPACITY,
    ) -> None:
        self._obs_keys = list(obs_keys)
        self._action_keys = list(action_keys)
        self._width = 2 + len(self._obs_keys) + len(self._action_keys)
        if capacity <= 0:
            raise ValueError("snapshot ring capacity must be positive")
        self._capacity = int(capacity)
        self._shm = shared_memory.SharedMemory(
            create=True, size=_snapshot_block_size(self._width, self._capacity)
        )
        self.name = self._shm.name
        self._header = np.ndarray((1,), dtype=_SNAP_HEADER_DTYPE, buffer=self._shm.buf)
        self._slot_meta = np.ndarray(
            (self._capacity,),
            dtype=_SNAP_SLOT_META_DTYPE,
            buffer=self._shm.buf,
            offset=_SNAP_HEADER_BYTES,
        )
        data_offset = (
            _SNAP_HEADER_BYTES + self._capacity * _SNAP_SLOT_META_DTYPE.itemsize
        )
        self._data = np.ndarray(
            (self._capacity, self._width),
            dtype="<f8",
            buffer=self._shm.buf,
            offset=data_offset,
        )
        self._header["published"][0] = 0
        self._header["capacity"][0] = self._capacity
        self._header["width"][0] = self._width
        self._slot_meta.fill(0)
        self._next_generation = 1

    def write(
        self, joint_obs: dict, action: dict, ts: float, intervention: bool = False
    ) -> bool:
        """Pack and commit one snapshot; never blocks on the reader.

        Always returns ``True`` (kept for call-site compatibility with the
        earlier lock-based writer, which could skip a sample).
        """
        self._write_slot(joint_obs, action, ts, intervention)
        return True

    def write_values(self, ts: float, values: "NDArray[Any] | list[float]") -> None:
        """Commit one record from values already in key order (obs, then action).

        The fast path for a high-rate writer that keeps its values in an
        array: no per-key dictionary lookups.
        """
        generation = self._next_generation
        slot = (generation - 1) % self._capacity
        seq = int(self._slot_meta["seq"][slot])
        if seq & 1:
            seq += 1
        self._slot_meta["seq"][slot] = seq + 1
        d = self._data[slot]
        d[0] = ts
        d[1:-1] = values
        d[-1] = 0.0
        self._slot_meta["generation"][slot] = generation
        self._slot_meta["seq"][slot] = seq + 2
        self._header["published"][0] = generation
        self._next_generation += 1

    def _write_slot(
        self, joint_obs: dict, action: dict, ts: float, intervention: bool
    ) -> None:
        """Pack one record into the next slot and publish it."""
        generation = self._next_generation
        slot = (generation - 1) % self._capacity
        # seq is odd while this slot is being replaced and even once committed.
        # It never resets on ring wrap, preventing an ABA match during a read.
        seq = int(self._slot_meta["seq"][slot])
        if seq & 1:
            # A prior write can only be abandoned by an exception while packing
            # caller data. Keep that generation unreadable, but recover the slot
            # for a later successful write without ever publishing partial data.
            seq += 1
        self._slot_meta["seq"][slot] = seq + 1
        d = self._data[slot]
        d[0] = ts
        i = 1
        for k in self._obs_keys:
            d[i] = joint_obs[k]
            i += 1
        for k in self._action_keys:
            d[i] = action[k]
            i += 1
        d[i] = 1.0 if intervention else 0.0
        self._slot_meta["generation"][slot] = generation
        self._slot_meta["seq"][slot] = seq + 2
        # Publish only after the complete slot is visible. Readers that observed
        # the prior high-water mark can still safely read that older generation.
        self._header["published"][0] = generation
        self._next_generation += 1

    def close(self) -> None:
        self._header = None  # type: ignore[assignment]
        self._slot_meta = None  # type: ignore[assignment]
        self._data = None  # type: ignore[assignment]
        if self._shm is None:
            return
        try:
            self._shm.close()
            self._shm.unlink()
        except Exception:  # noqa: BLE001 - best-effort teardown
            pass
        self._shm = None  # type: ignore[assignment]


class SnapshotReader:
    """Recorder-subprocess side: query timestamped joint/action history.

    Attaches to a :class:`SnapshotWriter`'s block by name and reconstructs the
    ``(joint_obs, action, ts, intervention)`` tuple using the same key order.
    :meth:`read_latest` preserves the original single-slot API, while
    :meth:`read_nearest` selects the committed record nearest a camera capture
    timestamp. Both return ``None`` before the first publication, and also on
    the (transient) failure to obtain a consistent copy of the ring — callers
    retry; see :meth:`_copy_ring`. The reader never takes a lock the writer
    would have to wait on.
    """

    def __init__(
        self,
        name: str,
        obs_keys: list[str],
        action_keys: list[str],
    ) -> None:
        self._obs_keys = list(obs_keys)
        self._action_keys = list(action_keys)
        expected_width = 2 + len(self._obs_keys) + len(self._action_keys)
        self._shm = shared_memory.SharedMemory(name=name)
        self._header = np.ndarray((1,), dtype=_SNAP_HEADER_DTYPE, buffer=self._shm.buf)
        self._capacity = int(self._header["capacity"][0])
        self._width = int(self._header["width"][0])
        if self._capacity <= 0 or self._width != expected_width:
            self._header = None  # type: ignore[assignment]
            self._shm.close()
            self._shm = None  # type: ignore[assignment]
            raise ValueError(
                "snapshot shared-memory layout does not match the supplied keys "
                f"(capacity={self._capacity}, width={self._width}, "
                f"expected_width={expected_width})."
            )
        expected_size = _snapshot_block_size(self._width, self._capacity)
        if self._shm.size < expected_size:
            actual_size = self._shm.size
            self._header = None  # type: ignore[assignment]
            self._shm.close()
            self._shm = None  # type: ignore[assignment]
            raise ValueError(
                "snapshot shared-memory block is smaller than its declared layout "
                f"({actual_size} < {expected_size})."
            )
        self._slot_meta = np.ndarray(
            (self._capacity,),
            dtype=_SNAP_SLOT_META_DTYPE,
            buffer=self._shm.buf,
            offset=_SNAP_HEADER_BYTES,
        )
        data_offset = (
            _SNAP_HEADER_BYTES + self._capacity * _SNAP_SLOT_META_DTYPE.itemsize
        )
        self._data = np.ndarray(
            (self._capacity, self._width),
            dtype="<f8",
            buffer=self._shm.buf,
            offset=data_offset,
        )

    def _copy_ring(self) -> "tuple[int, NDArray[Any], NDArray[Any]] | None":
        """Take a consistent copy of the ring without blocking the writer.

        Optimistic read: snapshot ``published``, bulk-copy the slot metadata,
        bulk-copy the data, then compare the live metadata against the copy.
        The writer bumps a slot's ``seq`` (to odd) before touching its data and
        again (to even) after, so any write that started or finished while the
        data was being copied changes the metadata and fails the comparison —
        the copy is then retaken. A write still in flight across the whole copy
        leaves its slot's ``seq`` odd in the copy, and :meth:`_slot_of` rejects
        that slot. Neither case can make the writer wait: a reader descheduled
        mid-copy costs only itself a retry.

        Every slot at or below the ``published`` we observed was complete
        before the copy began, so the only slots a validated copy can misreport
        are ones the writer has since reused, and those are the *oldest*
        generations (:data:`_SNAP_OLDEST_SKIP`). Returns ``None`` before the
        first publication or when :data:`_SNAP_READ_ATTEMPTS` consecutive
        copies were raced; callers treat that as a transient miss.
        """
        for _ in range(_SNAP_READ_ATTEMPTS):
            published = int(self._header["published"][0])
            if published == 0:
                return None
            meta = self._slot_meta.copy()
            data = self._copy_data()
            if np.array_equal(meta.view(np.uint64), self._slot_meta.view(np.uint64)):
                return published, meta, data
        return None

    def _copy_data(self) -> "NDArray[Any]":
        """Bulk-copy the data plane (split out so tests can race a write in)."""
        return self._data.copy()

    def published(self) -> int:
        """The newest committed generation (0 before the first write)."""
        return int(self._header["published"][0])

    def read_rows_since(self, after: int) -> "tuple[NDArray[Any], int, int]":
        """Every committed record newer than generation ``after``, oldest first.

        Returns ``(rows, newest, lost)``: ``rows`` is ``(n, width)`` with each
        record as written (``[ts, *values, intervention]``), ``newest`` the
        generation to pass as ``after`` next time, and ``lost`` how many
        records the writer overwrote before this reader got to them. A raced
        copy (see :meth:`_copy_ring`) returns no rows and leaves ``after``
        where it was, so the caller simply tries again.

        Only the new records' slots are copied, with the same optimistic
        check as :meth:`_copy_ring`, so frequent polling stays cheap.
        """
        empty = np.empty((0, self._width))
        for _ in range(_SNAP_READ_ATTEMPTS):
            newest = int(self._header["published"][0])
            if newest <= after:
                return empty, max(newest, after), 0
            oldest = max(1, newest - self._capacity + 1)
            start = max(after + 1, oldest)
            generations = np.arange(start, newest + 1, dtype=np.uint64)
            slots = ((generations - 1) % self._capacity).astype(np.int64)
            meta = self._slot_meta[slots].copy()
            data = self._data[slots].copy()
            live = self._slot_meta[slots]
            if not np.array_equal(meta.view(np.uint64), live.view(np.uint64)):
                continue
            ok = ((meta["seq"] & 1) == 0) & (meta["seq"] != 0)
            ok &= meta["generation"] == generations
            lost = int(start - (after + 1)) + int(np.count_nonzero(~ok))
            return data[ok], newest, lost
        return empty, after, 0

    def read_latest(self) -> tuple[dict, dict, float, bool] | None:
        """Return the newest committed snapshot, preserving the original API."""
        ring = self._copy_ring()
        if ring is None:
            return None
        published, meta, data = ring
        snap = self._generation(meta, data, published)
        return None if snap is None else self._unpack(snap)

    def read_nearest(self, target_ts: float) -> tuple[dict, dict, float, bool] | None:
        """Return the committed snapshot closest to ``target_ts``.

        Snapshot timestamps are monotonic ``perf_counter`` values, so a binary
        search over the copied ring finds the bracketing generations in
        O(log capacity).
        """
        ring = self._copy_ring()
        if ring is None:
            return None
        published, meta, data = ring
        return self._nearest_in(meta, data, published, target_ts)

    def _nearest_in(
        self,
        meta: "NDArray[Any]",
        data: "NDArray[Any]",
        newest: int,
        target_ts: float,
    ) -> tuple[dict, dict, float, bool] | None:
        """Find the nearest snapshot in a consistent ring copy."""
        newest_ts = self._generation_ts(meta, data, newest)
        if newest_ts is None:
            return None
        # The writer reuses the oldest slot next. If it was already mid-write
        # when the copy was taken (odd ``seq``), or the copy was taken after
        # ``published`` was read and a few newer generations landed there, the
        # first generation(s) are not this copy's to use: give them up rather
        # than reject the copy.
        oldest = max(1, newest - self._capacity + 1)
        oldest_ts = None
        for _ in range(_SNAP_OLDEST_SKIP):
            if oldest > newest:
                return None
            oldest_ts = self._generation_ts(meta, data, oldest)
            if oldest_ts is not None:
                break
            oldest += 1
        if oldest_ts is None:
            return None
        # Never silently clamp an exposure outside retained state history.
        # A target just newer than ``newest`` can be retried by the caller;
        # one older than ``oldest`` means the recorder fell irrecoverably
        # behind and the episode must not be saved as synchronized.
        if target_ts < oldest_ts or target_ts > newest_ts:
            return None
        lo = oldest
        hi = newest
        first_at_or_after = newest + 1
        while lo <= hi:
            mid = (lo + hi) // 2
            ts = self._generation_ts(meta, data, mid)
            if ts is None:
                return None
            if ts >= target_ts:
                first_at_or_after = mid
                hi = mid - 1
            else:
                lo = mid + 1

        candidates: list[tuple[float, "NDArray[Any]"]] = []
        if first_at_or_after <= newest:
            snap = self._generation(meta, data, first_at_or_after)
            if snap is None:
                return None
            candidates.append((abs(float(snap[0]) - target_ts), snap))
        before = first_at_or_after - 1
        if before >= oldest:
            snap = self._generation(meta, data, before)
            if snap is None:
                return None
            candidates.append((abs(float(snap[0]) - target_ts), snap))
        if not candidates:
            return None
        # On an exact tie, prefer the later sample. This avoids pairing an
        # image with a needlessly older state at a half-tick boundary.
        _distance, nearest = min(
            candidates, key=lambda item: (item[0], -float(item[1][0]))
        )
        return self._unpack(nearest)

    def _slot_of(self, meta: "NDArray[Any]", generation: int) -> int | None:
        """Physical slot holding ``generation`` if it is committed there."""
        slot = (generation - 1) % self._capacity
        seq = int(meta["seq"][slot])
        if seq == 0 or seq & 1 or int(meta["generation"][slot]) != generation:
            return None
        return slot

    def _generation_ts(
        self, meta: "NDArray[Any]", data: "NDArray[Any]", generation: int
    ) -> float | None:
        slot = self._slot_of(meta, generation)
        return None if slot is None else float(data[slot, 0])

    def _generation(
        self, meta: "NDArray[Any]", data: "NDArray[Any]", generation: int
    ) -> "NDArray[Any] | None":
        slot = self._slot_of(meta, generation)
        return None if slot is None else data[slot]

    def _unpack(self, snap: "NDArray[Any]") -> tuple[dict, dict, float, bool]:
        ts = float(snap[0])
        vals = snap[1:]
        no = len(self._obs_keys)
        joint_obs = {k: float(vals[i]) for i, k in enumerate(self._obs_keys)}
        action = {k: float(vals[no + i]) for i, k in enumerate(self._action_keys)}
        intervention = bool(snap[-1] >= 0.5)
        return joint_obs, action, ts, intervention

    def close(self) -> None:
        self._header = None  # type: ignore[assignment]
        self._slot_meta = None  # type: ignore[assignment]
        self._data = None  # type: ignore[assignment]
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:  # noqa: BLE001 - best-effort teardown
                pass
            self._shm = None  # type: ignore[assignment]


def _frame_views(buf: Any, width: int, height: int) -> list["NDArray[Any]"]:
    """``_RAW_RING_SLOTS`` ``(H, W, 3)`` uint8 views over the ring after the header."""
    frame_bytes = width * height * _CHANNELS
    views = []
    for i in range(_RAW_RING_SLOTS):
        offset = _HEADER_BYTES + i * frame_bytes
        views.append(
            np.ndarray(
                (height, width, _CHANNELS),
                dtype=np.uint8,
                buffer=buf,
                offset=offset,
            )
        )
    return views
