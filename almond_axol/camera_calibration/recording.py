"""Board views from a calibration recording (an MCAP file).

A calibration session records like Collect data: every camera at the
production image mode, the head camera's IMU, and the joints, all on one
clock. The recording's ``episode`` metadata lists its **phases** (JSON in
``calibration_phases``):

- ``head``: the board moves in front of the head camera;
- ``table``: the board lies still on the table (``placement`` numbers it)
  while one arm (``arm``) moves its wrist camera around it;
- ``wall``: the same, with the board taped flat on a wall or the front of a
  shelf in front of the robot (a recording made with the wall step).

A ``wall`` placement is a fixed board placement like a ``table`` one
(:data:`PLACED`): only where the wrist cameras look from differs.

This module finds the moments each camera held still relative to the board,
decodes those frames, finds the board, and returns one :class:`Frame` per
usable moment with the joint readings at its exposure time, and where its
camera's IMU says up is (``Frame.up``) when the camera held still. Frames are
never dropped for their error; only the usable-frame rule (markers and
corners) and stillness decide.

The joint readings are the arms' own. A recorder with a camera calibration
file in use adds that file's joint offsets to every position it writes (see
:func:`almond_axol.recording.mcap.mounts.joint_offsets`) and names them in
the recording's ``calibration`` metadata; :func:`added_offsets` reads them
and :func:`read` takes them back out, so a robot calibrated again gets its
whole offsets, not what is left after the earlier file's.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import threading
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .board import Board, BoardConfig, Detection
from .held import HELD
from .optics import Lens

# The phases where the board stays still while an arm moves around it. Each
# placement is numbered across them, so a wall placement never shares a
# number with a table one.
PLACED = ("table", "wall")
# Topics a calibration recording uses (the recorder's defaults).
CAMERAS = {
    "head_left": "/head/left",
    "head_right": "/head/right",
    "left_wrist": "/wrist/left",
    "right_wrist": "/wrist/right",
}
# The motorized head's readings, on a robot that has one.
HEAD_STATES = "/head/joint_states"
# An arm is still when no joint moves faster than this (rad/s), measured
# over _SPEED_SPAN_S so encoder noise doesn't count as motion ...
_STILL_RAD_S = 0.02
_SPEED_SPAN_S = 0.04
# ... for this long around the frame (s).
_STILL_S = 0.25
# A held board moves less than this between frames (px, median corner).
_HELD_PX = 0.6
# Each camera's IMU topic, for the up direction at a still moment.
IMUS = {
    "head_left": "/head/imu",
    "left_wrist": "/wrist/left/imu",
    "right_wrist": "/wrist/right/imu",
}
# Up is the mean acceleration over this long either side of the frame (s),
# when the IMU turned slower than _UP_STILL_RAD_S all that time.
_UP_SPAN_S = 0.15
_UP_STILL_RAD_S = 0.05
_UP_MIN_SAMPLES = 5
# A table view is the frame this long before the arm moves on (s), or the
# middle of a shorter still span: the arm has settled longest by then.
_PICK_BEFORE_END_S = 0.15
# Bytes the SHA-256 reads at a time.
_HASH_BLOCK = 8 << 20


@dataclass
class Phase:
    kind: str  # "head", "table", "wall", "held_left" or "held_right"
    start_ns: int
    end_ns: int
    placement: int = 0
    arm: str = ""


@dataclass
class Frame:
    """One camera's usable view of the board at one moment."""

    camera: str  # a key of CAMERAS
    stamp_ns: int
    detection: Detection
    joints: dict[str, float]
    phase: str
    placement: int = 0
    # Up (unit, against gravity) in the camera's optical frame, from its IMU;
    # None when the camera has none or it wasn't still.
    up: np.ndarray | None = None


@dataclass
class Recording:
    """What the calibration needs from one recording."""

    path: Path
    recording_id: str
    sha256: str
    metadata: dict[str, dict[str, str]]
    phases: list[Phase]
    lenses: dict[str, Lens]
    intrinsics: dict[str, dict[str, Any]]
    frames: dict[str, list[Frame]] = field(default_factory=dict)
    corners: list[dict[str, Any]] = field(default_factory=list)
    stereo: np.ndarray | None = None  # right eye in the left (factory)
    # Joint offsets (rad) the recorder had added to the joint positions, taken
    # back out of every frame's ``joints`` (see added_offsets).
    removed_offsets: dict[str, float] = field(default_factory=dict)


def _sha256(path: Path, stop: threading.Event | None = None) -> str | None:
    """The file's SHA-256 (``None`` if ``stop`` is set before the end)."""
    digest = hashlib.sha256()
    buffer = bytearray(_HASH_BLOCK)
    view = memoryview(buffer)
    with open(path, "rb", buffering=0) as f:
        while stop is None or not stop.is_set():
            n = f.readinto(buffer)
            if not n:
                return digest.hexdigest()
            digest.update(view[:n])
    return None


class _Hash:
    """A file's SHA-256, worked out in a thread while the passes run (file
    reads and hashlib release the GIL)."""

    def __init__(self, path: Path) -> None:
        self._stop = threading.Event()
        self._digest: str | None = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, args=(path,), name="recording-sha256", daemon=True
        )
        self._thread.start()

    def _run(self, path: Path) -> None:
        try:
            self._digest = _sha256(path, self._stop)
        except BaseException as e:  # noqa: BLE001 - raised in result()
            self._error = e

    def result(self) -> str:
        self._thread.join()
        if self._error is not None:
            raise self._error
        if self._digest is None:
            raise RuntimeError("the recording's SHA-256 was cancelled")
        return self._digest

    def cancel(self) -> None:
        self._stop.set()


def _lens(info: Any) -> tuple[Lens, dict[str, Any]]:
    k = list(info.k)
    data = {
        "width": int(info.width),
        "height": int(info.height),
        "model": str(info.distortion_model),
        "fx": float(k[0]),
        "fy": float(k[4]),
        "cx": float(k[2]),
        "cy": float(k[5]),
        "d": [float(v) for v in info.d],
    }
    lens = Lens(
        width=data["width"],
        height=data["height"],
        k=np.array([[k[0], 0.0, k[2]], [0.0, k[4], k[5]], [0.0, 0.0, 1.0]]),
        d=np.asarray(info.d, dtype=np.float64),
        fisheye=data["model"] == "equidistant",
    )
    return lens, data


def added_offsets(metadata: Mapping[str, Mapping[str, str]]) -> dict[str, float]:
    """The joint offsets (rad, by ``/joint_states`` name) the recorder added
    to a recording's joint positions: those of the camera calibration file in
    use when it was made, from its ``calibration`` metadata. Empty when no
    file was in use or it had none."""
    text = metadata.get("calibration", {}).get("joint_offsets_rad")
    if not text:
        return {}
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    if not isinstance(value, dict):
        return {}
    out: dict[str, float] = {}
    for name, offset in value.items():
        try:
            number = float(offset)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number != 0.0:
            out[str(name)] = number
    return out


def phases_json(phases: Iterable[Phase]) -> str:
    return json.dumps(
        [
            {
                "kind": p.kind,
                "start_ns": p.start_ns,
                "end_ns": p.end_ns,
                "placement": p.placement,
                "arm": p.arm,
            }
            for p in phases
        ]
    )


def _still_windows(
    times: np.ndarray, positions: np.ndarray, *, threshold: float = _STILL_RAD_S
) -> list[tuple[int, int]]:
    """``(start_ns, end_ns)`` spans where every column of ``positions`` holds
    still for at least ``_STILL_S``."""
    if len(times) < 3:
        return []
    seconds = (times - times[0]) / 1e9
    # Each sample's speed over the span ending at it.
    back = np.searchsorted(seconds, seconds - _SPEED_SPAN_S)
    back = np.minimum(back, np.arange(len(times)) - 1).clip(0)
    span = np.maximum(seconds - seconds[back], 1e-6)
    speed = np.max(np.abs(positions - positions[back]), axis=1) / span
    still = (speed < threshold)[1:]
    spans: list[tuple[int, int]] = []
    start = None
    for i, s in enumerate(still):
        if s and start is None:
            start = i
        if (not s or i == len(still) - 1) and start is not None:
            end = i if not s else i + 1
            if (times[end] - times[start]) / 1e9 >= _STILL_S:
                spans.append((int(times[start]), int(times[end])))
            start = None
    return spans


def _messages(path: Path, topics: list[str]) -> Iterable[tuple[str, Any, Any]]:
    """``(topic, message, decoder)`` for ``topics`` in log-time order, one at
    a time (the message's data is decoded only when the caller asks)."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    factory = DecoderFactory()
    decoders: dict[int, Any] = {}
    with open(path, "rb") as f:
        reader = make_reader(f)
        for schema, channel, message in reader.iter_messages(
            topics=topics, log_time_order=True
        ):
            decoder = decoders.get(channel.id)
            if decoder is None and schema is not None:
                decoder = factory.decoder_for(channel.message_encoding, schema)
                decoders[channel.id] = decoder
            yield channel.topic, message, decoder


# -- reading only the messages a pass needs --------------------------------

_OP_MESSAGE = 0x05
_OP_MESSAGE_INDEX = 0x07
# A Message record's opcode, length, channel, sequence, log and publish time.
_MESSAGE_HEAD = struct.Struct("<BQHIQQ")
# A MessageIndex record's opcode, length, channel and entries' byte length.
_INDEX_HEAD = struct.Struct("<BQHI")
# An uncompressed Chunk record's bytes before its records: opcode, length,
# start and end time, size, CRC, the empty compression name, records' length.
_CHUNK_HEAD = 1 + 8 + 8 + 8 + 8 + 4 + 4 + 8
# Bytes read with a message's header (most non-video messages fit).
_PEEK = 4096


class _Index:
    """Where each message of some topics lies in an MCAP file, from the
    file's chunk and message indexes, so a pass reads the messages it needs
    instead of the whole file.

    It works on files written like the recorder's (chunked, uncompressed,
    indexed, with statistics); :meth:`open` returns ``None`` for any other
    and the reader reads the file through instead. A topic's messages are
    numbered in the order ``iter_messages(log_time_order=True)`` gives
    them: by log time, then by place in the file.
    """

    def __init__(self, f: Any, summary: Any) -> None:
        self._file = f
        self._fd = f.fileno()
        self._summary = summary
        self._decoders: dict[int, Any] = {}
        self._factory: Any = None
        # Per topic, in order: log time, file offset, channel.
        self._times: dict[str, np.ndarray] = {}
        self._places: dict[str, np.ndarray] = {}
        self._channels: dict[str, np.ndarray] = {}

    @classmethod
    def open(cls, path: Path, topics: Iterable[str]) -> _Index | None:
        if not hasattr(os, "pread"):
            return None
        f = open(path, "rb")  # noqa: SIM115 - closed by close()
        try:
            index = cls(f, None)
            if index._build(set(topics)):
                return index
        except Exception:  # noqa: BLE001 - read the file through instead
            pass
        f.close()
        return None

    def _build(self, topics: set[str]) -> bool:
        from mcap.reader import SeekingReader

        summary = SeekingReader(self._file).get_summary()
        if summary is None or not summary.chunk_indexes or summary.statistics is None:
            return False
        self._summary = summary
        wanted = {cid for cid, ch in summary.channels.items() if ch.topic in topics}
        times: dict[int, list[np.ndarray]] = defaultdict(list)
        places: dict[int, list[np.ndarray]] = defaultdict(list)
        for chunk in summary.chunk_indexes:
            if chunk.compression:
                return False
            offsets = chunk.message_index_offsets
            here = [cid for cid in offsets if cid in wanted]
            if not here:
                continue
            first = min(offsets.values())
            block = os.pread(self._fd, chunk.message_index_length, first)
            if len(block) != chunk.message_index_length:
                return False
            records = chunk.chunk_start_offset + _CHUNK_HEAD
            for cid in here:
                at = offsets[cid] - first
                if at < 0 or at + _INDEX_HEAD.size > len(block):
                    return False
                opcode, _length, channel, size = _INDEX_HEAD.unpack_from(block, at)
                at += _INDEX_HEAD.size
                if (
                    opcode != _OP_MESSAGE_INDEX
                    or channel != cid
                    or size % 16
                    or at + size > len(block)
                ):
                    return False
                entries = np.frombuffer(
                    block, dtype="<u8", count=size // 8, offset=at
                ).reshape(-1, 2)
                times[cid].append(entries[:, 0].astype(np.int64))
                places[cid].append(entries[:, 1].astype(np.int64) + records)
        # Every message must be in a chunk the index lists.
        counts = summary.statistics.channel_message_counts
        by_topic: dict[str, list[int]] = defaultdict(list)
        for cid in wanted:
            found = sum(len(t) for t in times[cid])
            if found != counts.get(cid, 0):
                return False
            by_topic[summary.channels[cid].topic].append(cid)
        for topic, cids in by_topic.items():
            t = np.concatenate(
                [np.zeros(0, np.int64), *(a for c in cids for a in times[c])]
            )
            p = np.concatenate(
                [np.zeros(0, np.int64), *(a for c in cids for a in places[c])]
            )
            c = np.concatenate(
                [np.zeros(0, np.int64)]
                + [np.full(len(a), cid, np.int64) for cid in cids for a in times[cid]]
            )
            order = np.lexsort((p, t))
            self._times[topic] = t[order]
            self._places[topic] = p[order]
            self._channels[topic] = c[order]
        # Check the offsets land on the messages they name.
        for topic in self._times:
            if len(self._times[topic]):
                self._read(topic, 0)
        return True

    def close(self) -> None:
        self._file.close()

    def times(self, topic: str) -> np.ndarray:
        """Log times of the topic's messages, in order."""
        return self._times.get(topic, np.zeros(0, np.int64))

    def first(self, topic: str) -> tuple[int, int] | None:
        """The topic's first message's log time and place in the file."""
        t = self._times.get(topic)
        if t is None or not len(t):
            return None
        return int(t[0]), int(self._places[topic][0])

    def messages(self, topic: str) -> Iterator[tuple[int, bytes, Any]]:
        """``(log time, data, decoder)`` of the topic's messages, in order."""
        for row in range(len(self.times(topic))):
            yield self._read(topic, row)

    def select(
        self, rows: dict[str, Iterable[int]]
    ) -> Iterator[tuple[str, int, bytes, Any]]:
        """``(topic, number, data, decoder)`` of the messages numbered in
        ``rows`` per topic, in log-time order across the topics."""
        picked: list[tuple[int, int, str, int]] = []
        for topic, numbers in rows.items():
            t, p = self.times(topic), self._places.get(topic)
            picked.extend((int(t[n]), int(p[n]), topic, int(n)) for n in set(numbers))
        picked.sort()
        for _t, _p, topic, n in picked:
            _time, data, decoder = self._read(topic, n)
            yield topic, n, data, decoder

    def _read(self, topic: str, row: int) -> tuple[int, bytes, Any]:
        place = int(self._places[topic][row])
        channel = int(self._channels[topic][row])
        log_time = int(self._times[topic][row])
        head = os.pread(self._fd, _MESSAGE_HEAD.size + _PEEK, place)
        if len(head) < _MESSAGE_HEAD.size:
            raise ValueError(f"MCAP index points past the end of the file ({place})")
        opcode, length, cid, _seq, t, _publish = _MESSAGE_HEAD.unpack_from(head)
        size = length - (_MESSAGE_HEAD.size - 9)
        if opcode != _OP_MESSAGE or cid != channel or t != log_time or size < 0:
            raise ValueError(f"MCAP index doesn't match the message at byte {place}")
        if _MESSAGE_HEAD.size + size <= len(head):
            data = head[_MESSAGE_HEAD.size : _MESSAGE_HEAD.size + size]
        else:
            data = os.pread(self._fd, size, place + _MESSAGE_HEAD.size)
            if len(data) != size:
                raise ValueError(f"MCAP message at byte {place} is cut short")
        return log_time, data, self._decoder(channel)

    def _decoder(self, channel: int) -> Any:
        decoder = self._decoders.get(channel)
        if decoder is None:
            from mcap_ros2.decoder import DecoderFactory

            if self._factory is None:
                self._factory = DecoderFactory()
            ch = self._summary.channels[channel]
            schema = self._summary.schemas.get(ch.schema_id)
            if schema is not None:
                decoder = self._factory.decoder_for(ch.message_encoding, schema)
                self._decoders[channel] = decoder
        return decoder


# -- CDR fast paths -----------------------------------------------------

_CDR_LE = b"\x00\x01"


def _cdr_string(data: bytes, at: int) -> tuple[str, int] | None:
    """A CDR string at ``at`` (4-aligned first) and the offset after it."""
    at += -(at - 4) % 4
    if at + 4 > len(data):
        return None
    n = int.from_bytes(data[at : at + 4], "little")
    end = at + 4 + n
    if n < 1 or end > len(data):
        return None
    try:
        return data[at + 4 : end - 1].decode(), end
    except UnicodeDecodeError:
        return None


class _JointStates:
    """``/joint_states`` read straight from the CDR bytes: the names once
    (they repeat every message), then each message's positions. The generic
    decoder costs ~0.2 ms a message in pure Python, a minute over a long
    recording. Falls back to the decoder for a message laid out any other
    way."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.times: list[int] = []
        self.positions: list[Any] = []
        self._block = b""  # the bytes from the stamp's end through the names
        self._block_names: list[str] = []

    def add(self, log_time: int, data: bytes, decoder: Any) -> None:
        parsed = self._parse(data)
        if parsed is None:
            msg = decoder(data)
            names, position = list(msg.name), list(msg.position)
        else:
            names, position = parsed
        if not self.names:
            self.names = list(names)
        self.times.append(log_time)
        self.positions.append(position)

    def _parse(self, data: bytes) -> tuple[list[str], np.ndarray] | None:
        if data[:2] != _CDR_LE:
            return None
        block = self._block
        if block and data[12 : 12 + len(block)] == block:
            at = 12 + len(block)
            names = self._block_names
        else:
            # header.stamp (8 bytes) then header.frame_id, then name[].
            parsed = _cdr_string(data, 12)
            if parsed is None:
                return None
            at = parsed[1] + (-(parsed[1] - 4) % 4)
            if at + 4 > len(data):
                return None
            count = int.from_bytes(data[at : at + 4], "little")
            at += 4
            if count > len(data):
                return None
            names = []
            for _ in range(count):
                parsed = _cdr_string(data, at)
                if parsed is None:
                    return None
                names.append(parsed[0])
                at = parsed[1]
            self._block, self._block_names = data[12:at], names
        # position[]: a count, then 8-aligned doubles.
        at += -(at - 4) % 4
        if at + 4 > len(data):
            return None
        n = int.from_bytes(data[at : at + 4], "little")
        at += 4
        if n:
            at += -(at - 4) % 8
        if at + 8 * n > len(data):
            return None
        return names, np.frombuffer(data, "<f8", n, at).astype(np.float64)


def _video_parts(data: bytes) -> tuple[bytes, str] | None:
    """``(data, format)`` of a CDR ``foxglove_msgs/CompressedVideo``, or
    ``None`` if it isn't laid out as the recorder writes it."""
    if data[:2] != _CDR_LE:
        return None
    frame_id = _cdr_string(data, 12)  # after the timestamp
    if frame_id is None:
        return None
    at = frame_id[1] + (-(frame_id[1] - 4) % 4)
    if at + 4 > len(data):
        return None
    size = int.from_bytes(data[at : at + 4], "little")
    at += 4
    if at + size > len(data):
        return None
    payload = data[at : at + size]
    fmt = _cdr_string(data, at + size)
    # More than padding after the format: some other layout.
    if fmt is None or fmt[1] + 4 < len(data):
        return None
    return payload, fmt[0]


def _video(data: bytes, decoder: Any) -> tuple[bytes, str]:
    parts = _video_parts(data)
    if parts is not None:
        return parts
    msg = decoder(data)
    return bytes(msg.data), str(msg.format)


# -- decoding and finding the board, in worker processes -----------------


def _decode(au: bytes, fmt: str) -> np.ndarray | None:
    import av

    ctx = av.CodecContext.create("hevc" if fmt == "h265" else "h264", "r")
    frames = ctx.decode(av.Packet(au)) + ctx.decode(None)
    return frames[0].to_ndarray(format="gray") if frames else None


def _detect(board: Board, au: bytes, fmt: str) -> Detection | None:
    image = _decode(au, fmt)
    return board.detect(image) if image is not None else None


_worker_board: Board | None = None


def _worker_start(config: BoardConfig) -> None:
    global _worker_board
    import cv2

    # One thread each: the pool already spreads the work over the cores.
    cv2.setNumThreads(1)
    _worker_board = Board(config)


def _worker_ready() -> None:
    pass


def _worker_detect(au: bytes, fmt: str) -> Detection | None:
    assert _worker_board is not None
    return _detect(_worker_board, au, fmt)


def default_workers() -> int:
    """Worker processes :func:`read` uses unless told: all cores but two."""
    return max(1, (os.cpu_count() or 1) - 2)


def _pool(board: Board, workers: int) -> Any:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    # Spawn, not fork: the caller may hold threads.
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_start,
        initargs=(board.config,),
    )
    # Start the workers now, so they are ready by the time pass 1 ends.
    for _ in range(workers):
        pool.submit(_worker_ready)
    return pool


def _detections(
    jobs: Iterable[tuple[Any, bytes, str]], board: Board, pool: Any, depth: int
) -> Iterator[tuple[Any, Detection | None]]:
    """``(tag, detection)`` for each ``(tag, access unit, format)`` job, in
    the jobs' order. With a pool, at most ``depth`` jobs are in flight."""
    if pool is None:
        for tag, au, fmt in jobs:
            yield tag, _detect(board, au, fmt)
        return
    pending: deque[tuple[Any, Any]] = deque()
    for tag, au, fmt in jobs:
        pending.append((tag, pool.submit(_worker_detect, au, fmt)))
        if len(pending) >= depth:
            done, future = pending.popleft()
            yield done, future.result()
    while pending:
        done, future = pending.popleft()
        yield done, future.result()


def _frames(
    path: Path,
    index: _Index | None,
    topics: dict[str, str],
    wanted: dict[str, set[int]],
) -> Iterator[tuple[tuple[str, int], bytes, str]]:
    """``((camera, number), access unit, format)`` of the ``wanted`` frames
    (by number in each camera's stream), in log-time order."""
    if index is not None:
        rows = {topic: wanted.get(key, set()) for topic, key in topics.items()}
        for topic, n, data, decoder in index.select(rows):
            yield (topics[topic], n), *_video(data, decoder)
        return
    count: dict[str, int] = defaultdict(int)
    for topic, message, decoder in _messages(path, list(topics)):
        key = topics[topic]
        n = count[key]
        count[key] += 1
        if n in wanted.get(key, ()):
            yield (key, n), *_video(message.data, decoder)


@dataclass
class _Scan:
    """Pass 1: everything but the video, and each frame's time."""

    stamps: dict[str, np.ndarray]
    infos: dict[str, Any]
    joints: _JointStates
    head: _JointStates
    stereo: np.ndarray | None
    # Each wrist/head IMU's (log time, ax, ay, az, |gyro|) and frame id, and
    # every static transform's (parent, rotation), for the up finder.
    imu_samples: dict[str, list[tuple[int, float, float, float, float]]] = field(
        default_factory=dict
    )
    imu_frames: dict[str, str] = field(default_factory=dict)
    statics: dict[str, tuple[str, np.ndarray]] = field(default_factory=dict)


def _scan(
    path: Path,
    index: _Index | None,
    topic_camera: dict[str, str],
    info_camera: dict[str, str],
) -> _Scan:
    joints, head = _JointStates(), _JointStates()
    infos: dict[str, Any] = {}
    stereo = None
    imu_camera = {topic: key for key, topic in IMUS.items()}
    imu_samples: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(
        list
    )
    imu_frames: dict[str, str] = {}
    statics: dict[str, tuple[str, np.ndarray]] = {}

    def static(msg: Any) -> None:
        nonlocal stereo
        if stereo is None:
            stereo = _stereo(msg)
        statics.update(_rotations(msg))

    def imu(key: str, log_time: int, msg: Any) -> None:
        imu_frames.setdefault(key, str(msg.header.frame_id))
        a, g = msg.linear_acceleration, msg.angular_velocity
        imu_samples[key].append((log_time, a.x, a.y, a.z, math.hypot(g.x, g.y, g.z)))

    def done(stamps: dict[str, np.ndarray]) -> _Scan:
        return _Scan(
            stamps, infos, joints, head, stereo, dict(imu_samples), imu_frames, statics
        )

    if index is None:
        frame_times: dict[str, list[int]] = defaultdict(list)
        for topic, message, decoder in _messages(
            path,
            [
                *topic_camera,
                *info_camera,
                "/joint_states",
                HEAD_STATES,
                "/tf_static",
                *imu_camera,
            ],
        ):
            if topic in topic_camera:
                frame_times[topic_camera[topic]].append(message.log_time)
            elif topic in info_camera and info_camera[topic] not in infos:
                infos[info_camera[topic]] = decoder(message.data)
            elif topic == "/joint_states":
                joints.add(message.log_time, message.data, decoder)
            elif topic == HEAD_STATES:
                head.add(message.log_time, message.data, decoder)
            elif topic == "/tf_static":
                static(decoder(message.data))
            elif topic in imu_camera:
                imu(imu_camera[topic], message.log_time, decoder(message.data))
        return done(
            {
                key: np.asarray(values, dtype=np.int64)
                for key, values in frame_times.items()
            }
        )

    def first(topics: dict[str, str]) -> list[tuple[str, str]]:
        """``(topic, camera)`` with messages, by their first message (the
        order reading the file through meets them)."""
        found = [(index.first(t), t, k) for t, k in topics.items()]
        return [(t, k) for at, t, k in sorted(f for f in found if f[0] is not None)]

    stamps = {key: index.times(topic) for topic, key in first(topic_camera)}
    for topic, key in first(info_camera):
        _t, data, decoder = next(index.messages(topic))
        infos[key] = decoder(data)
    for log_time, data, decoder in index.messages("/joint_states"):
        joints.add(log_time, data, decoder)
    for log_time, data, decoder in index.messages(HEAD_STATES):
        head.add(log_time, data, decoder)
    for _t, data, decoder in index.messages("/tf_static"):
        static(decoder(data))
    for topic, key in imu_camera.items():
        for log_time, data, decoder in index.messages(topic):
            imu(key, log_time, decoder(data))
    return done(stamps)


def read(
    path: Path,
    board: Board,
    *,
    arm_joints: dict[str, list[str]],
    progress: Any = None,
    workers: int | None = None,
) -> Recording:
    """Every usable still view of the board in the recording at ``path``.

    ``arm_joints`` maps ``left`` / ``right`` to that arm's URDF joint names
    (what ``/joint_states`` calls them).

    The file is read in passes and only the frames looked at are decoded: a
    recording holds tens of GB of video, more than the robot's memory. The
    first pass takes the joint states, the cameras' info and each frame's
    time; the second decodes the frames at the arms' still moments and every
    head camera frame of a head phase; the third decodes the head camera's
    right eye at the moments the left eye found the board held. A file the
    recorder wrote is indexed, so the passes read only the messages they use.

    ``workers`` processes decode the frames and find the board, while this
    process keeps the frames in order (default :func:`default_workers`; 0
    does it all in this process). The result is the same either way. The
    file's SHA-256 is worked out in a thread meanwhile.
    """
    path = Path(path)
    workers = default_workers() if workers is None else max(0, int(workers))
    topics = [
        *(f"{prefix}/video" for prefix in CAMERAS.values()),
        *(f"{prefix}/camera_info" for prefix in CAMERAS.values()),
        "/joint_states",
        HEAD_STATES,
        "/tf_static",
        *IMUS.values(),
    ]
    digest = _Hash(path)
    pool = index = None
    try:
        pool = _pool(board, workers) if workers else None
        index = _Index.open(path, topics)
        out = _read(path, board, arm_joints, progress, index, pool, 4 * workers)
        out.sha256 = digest.result()
        return out
    finally:
        digest.cancel()
        if index is not None:
            index.close()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


def _read(
    path: Path,
    board: Board,
    arm_joints: dict[str, list[str]],
    progress: Any,
    index: _Index | None,
    pool: Any,
    depth: int,
) -> Recording:
    from mcap.reader import make_reader

    topic_camera = {f"{prefix}/video": key for key, prefix in CAMERAS.items()}
    info_camera = {f"{prefix}/camera_info": key for key, prefix in CAMERAS.items()}

    # Pass 1: everything but the video, and each frame's time.
    metadata: dict[str, dict[str, str]] = {}
    with open(path, "rb") as f:
        for record in make_reader(f).iter_metadata():
            metadata[record.name] = dict(record.metadata)
    scan = _scan(path, index, topic_camera, info_camera)
    infos, statics = scan.infos, scan.statics
    imu_samples, imu_frames = scan.imu_samples, scan.imu_frames
    episode = metadata.get("episode", {})
    phases = [Phase(**p) for p in json.loads(episode.get("calibration_phases", "[]"))]
    lenses: dict[str, Lens] = {}
    intrinsics: dict[str, dict[str, Any]] = {}
    for key, info in scan.infos.items():
        lenses[key], intrinsics[key] = _lens(info)
    out = Recording(
        path=path,
        recording_id=episode.get("uuid", ""),
        sha256="",  # read() fills it in
        metadata=metadata,
        phases=phases,
        lenses=lenses,
        intrinsics=intrinsics,
        stereo=scan.stereo,
    )
    times = np.asarray(scan.joints.times, dtype=np.int64)
    q = np.asarray(scan.joints.positions, dtype=np.float64)
    column = {n: i for i, n in enumerate(scan.joints.names)}
    # The arms' own readings: take back out what the recorder added.
    for name, offset in added_offsets(metadata).items():
        if name in column and q.ndim == 2:
            q[:, column[name]] -= offset
            out.removed_offsets[name] = offset
    if out.removed_offsets and progress is not None:
        progress(
            f"{path.name}: took the saved calibration's joint offsets out of "
            "the joint readings"
        )
    stamps = scan.stamps

    optical = {key: str(info.header.frame_id) for key, info in infos.items()}
    ups = {
        key: _UpFinder(samples, statics, imu_frames.get(key, ""), optical.get(key, ""))
        for key, samples in imu_samples.items()
    }

    def up_at(key: str, stamp: int) -> np.ndarray | None:
        finder = ups.get(key)
        return finder.at(stamp) if finder is not None else None

    head_times = np.asarray(scan.head.times, dtype=np.int64)
    head_q = np.asarray(scan.head.positions, dtype=np.float64)

    def joints_at(stamp: int) -> dict[str, float]:
        i = int(np.clip(np.searchsorted(times, stamp), 1, len(times) - 1))
        w = (stamp - times[i - 1]) / max(times[i] - times[i - 1], 1)
        row = (1 - w) * q[i - 1] + w * q[i]
        out = {n: float(row[c]) for n, c in column.items()}
        # The motorized head's angles ride along with the arms' readings.
        for c, name in enumerate(scan.head.names):
            out[name] = float(np.interp(stamp, head_times, head_q[:, c]))
        return out

    # Moments to look at: the arm's still spans in a table or wall phase (for
    # every camera) or with the board in its gripper (for the head camera), and every frame of a head phase (the board moves by hand).
    wanted: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    for phase in phases:
        if phase.kind in PLACED or phase.kind in HELD:
            cols = [column[n] for n in arm_joints.get(phase.arm, []) if n in column]
            inside = (times >= phase.start_ns) & (times <= phase.end_ns)
            for start, end in _still_windows(times[inside], q[inside][:, cols]):
                moment = max((start + end) // 2, end - int(_PICK_BEFORE_END_S * 1e9))
                for key in CAMERAS:
                    # Only the head camera's views of a board in a gripper
                    # are used.
                    if phase.kind in PLACED or key.startswith("head"):
                        wanted[key].append((moment, phase.kind, phase.placement))
    # Each camera's frames (by their index in its stream) at those moments,
    # and the frames either side, to check the board held still in the image.
    picks: dict[str, dict[int, tuple[str, int]]] = {}
    beside: dict[str, set[int]] = {}
    for key, at in stamps.items():
        picked: dict[int, tuple[str, int]] = {}
        for moment, kind, placement in wanted.get(key, []):
            picked[int(np.argmin(np.abs(at - moment)))] = (kind, placement)
        picks[key] = picked
        beside[key] = {
            n for i in picked for n in (i - 1, i + 1) if 0 <= n < len(at)
        } - set(picked)
    # The head phases' frames of the head camera's left eye, by phase.
    head_phase: dict[int, int] = {}
    for number, phase in enumerate(phases):
        if phase.kind != "head" or "head_left" not in stamps:
            continue
        at = stamps["head_left"]
        for i in np.flatnonzero((at >= phase.start_ns) & (at <= phase.end_ns)):
            head_phase.setdefault(int(i), number)

    # Corners and frames per camera, in the order the single-pass reader
    # listed them: the still moments, the right eye's head moments, then the
    # head phases.
    still_corners: dict[str, list[dict[str, Any]]] = defaultdict(list)
    still_frames: dict[str, list[Frame]] = defaultdict(list)
    held_corners: list[dict[str, Any]] = []
    held_frames: list[Frame] = []
    head_moments: list[int] = []
    run: list[tuple[int, Detection]] = []
    previous: Detection | None = None
    current = -1

    def close() -> None:
        """End a run of head camera frames: its middle frame, if the board
        held still for at least two frames."""
        if len(run) < 2:
            return
        i, detection = run[len(run) // 2]
        stamp = int(stamps["head_left"][i])
        head_moments.append(stamp)
        held_corners.append(_corner_record("head_left", stamp, detection, "head", 0))
        if board.usable(detection):
            held_frames.append(
                Frame("head_left", stamp, detection, joints_at(stamp), "head")
            )

    # Pass 2: the frames at the still moments (and either side of them), and
    # the head phases.
    looked_at = {key: set(picked) | beside[key] for key, picked in picks.items()}
    looked_at.setdefault("head_left", set()).update(head_phase)
    decoded: dict[str, dict[int, Detection | None]] = defaultdict(dict)
    jobs = _frames(path, index, topic_camera, looked_at)
    for (key, i), detection in _detections(jobs, board, pool, depth):
        if i in picks.get(key, {}) or i in beside.get(key, ()):
            decoded[key][i] = detection
        if key == "head_left" and i in head_phase:
            if head_phase[i] != current:
                close()
                run, previous, current = [], None, head_phase[i]
            if (
                detection is not None
                and previous is not None
                and _held(previous, detection)
            ):
                run.append((i, detection))
            else:
                close()
                run = [(i, detection)] if detection is not None else []
            previous = detection
    close()

    # The still moments' views. A view counts only when the board sits in the
    # same place in the frames either side: the joints can read still while
    # the arm or the camera on it still sways.
    for key, picked in picks.items():
        swaying = 0
        for i in sorted(picked):
            kind, placement = picked[i]
            detection = decoded[key].get(i)
            stamp = int(stamps[key][i])
            up = up_at(key, stamp)
            record = _corner_record(key, stamp, detection, kind, placement)
            if up is not None:
                record["up"] = [round(float(v), 6) for v in up]
            still_corners[key].append(record)
            joints = joints_at(stamp)
            # A view without a finite reading of every joint can't be placed
            # through the arm: leave it out rather than carry NaNs into the
            # fit and the checks.
            if not board.usable(detection) or not all(
                map(math.isfinite, joints.values())
            ):
                continue
            if not _steady(detection, [decoded[key].get(n) for n in (i - 1, i + 1)]):
                swaying += 1
                continue
            still_frames[key].append(
                Frame(key, stamp, detection, joints, kind, placement, up)
            )
        if swaying and progress is not None:
            progress(
                f"{path.name}: {key}: left out {swaying} views where the camera "
                "was still moving"
            )

    # Pass 3: the right eye at the moments the left eye found the board held,
    # so the pair sees the board together.
    moment_corners: list[dict[str, Any]] = []
    moment_frames: list[Frame] = []
    if head_moments and "head_right" in stamps:
        at = stamps["head_right"]
        targets: dict[int, int] = defaultdict(int)
        for moment in head_moments:
            i = int(np.argmin(np.abs(at - moment)))
            if abs(int(at[i]) - moment) <= 2_000_000:
                targets[i] += 1
        right = {f"{CAMERAS['head_right']}/video": "head_right"}
        jobs = _frames(path, index, right, {"head_right": set(targets)})
        for (_key, i), detection in _detections(jobs, board, pool, depth):
            stamp = int(at[i])
            for _ in range(targets[i]):
                moment_corners.append(
                    _corner_record("head_right", stamp, detection, "head", 0)
                )
                if board.usable(detection):
                    moment_frames.append(
                        Frame("head_right", stamp, detection, joints_at(stamp), "head")
                    )

    order = sorted(stamps, key=lambda k: (k != "head_left", k))
    for key in order:
        frames = list(still_frames[key])
        out.corners.extend(still_corners[key])
        if key == "head_right":
            out.corners.extend(moment_corners)
            frames.extend(moment_frames)
        if key == "head_left":
            out.corners.extend(held_corners)
            frames.extend(held_frames)
        frames.sort(key=lambda fr: fr.stamp_ns)
        out.frames[key] = frames
        if progress is not None:
            progress(f"{path.name}: {key}: {len(frames)} usable views")
    return out


def _rotations(msg: Any) -> dict[str, tuple[str, np.ndarray]]:
    """``{child: (parent, rotation 3x3)}`` of a ``/tf_static`` message."""
    from .file import quaternion_matrix

    out: dict[str, tuple[str, np.ndarray]] = {}
    for t in msg.transforms:
        r = t.transform.rotation
        out[str(t.child_frame_id)] = (
            str(t.header.frame_id),
            quaternion_matrix((r.x, r.y, r.z, r.w)),
        )
    return out


class _UpFinder:
    """Where one camera's IMU says up is, in the camera's optical frame."""

    def __init__(
        self,
        samples: list[tuple[int, float, float, float, float]],
        statics: Mapping[str, tuple[str, np.ndarray]],
        imu_frame: str,
        optical: str,
    ) -> None:
        data = np.asarray(samples, dtype=np.float64).reshape(-1, 5)
        order = np.argsort(data[:, 0], kind="stable")
        self.t = np.asarray([samples[i][0] for i in order], dtype=np.int64)
        self.acc = data[order, 1:4]
        self.turn = data[order, 4]
        # The IMU's frame in the optical frame (its own frame when the two
        # are one), else None: without it up can't be put in the camera.
        self.rotation: np.ndarray | None = None
        if imu_frame and imu_frame == optical:
            self.rotation = np.eye(3)
        elif imu_frame in statics and statics[imu_frame][0] == optical:
            self.rotation = statics[imu_frame][1]

    def at(self, stamp: int) -> np.ndarray | None:
        if self.rotation is None or not len(self.t):
            return None
        half = int(_UP_SPAN_S * 1e9)
        lo, hi = np.searchsorted(self.t, [stamp - half, stamp + half])
        if hi - lo < _UP_MIN_SAMPLES or float(self.turn[lo:hi].max()) > _UP_STILL_RAD_S:
            return None
        mean = self.acc[lo:hi].mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if not math.isfinite(norm) or norm < 1.0:
            return None
        return self.rotation @ (mean / norm)


def _stereo(msg: Any) -> np.ndarray | None:
    """The right head eye in the left one, from ``/tf_static`` (both eyes
    hang from the same link)."""
    from .file import quaternion_matrix

    eyes: dict[str, tuple[str, np.ndarray]] = {}
    for t in msg.transforms:
        if t.child_frame_id in (
            "head_camera_left_optical",
            "head_camera_right_optical",
        ):
            pose = np.eye(4)
            r = t.transform.rotation
            pose[:3, :3] = quaternion_matrix((r.x, r.y, r.z, r.w))
            tr = t.transform.translation
            pose[:3, 3] = (tr.x, tr.y, tr.z)
            eyes[t.child_frame_id] = (t.header.frame_id, pose)
    left = eyes.get("head_camera_left_optical")
    right = eyes.get("head_camera_right_optical")
    if left is None or right is None:
        return None
    if right[0] == "head_camera_left_optical":
        return right[1]
    if right[0] != left[0]:
        return None
    return np.linalg.inv(left[1]) @ right[1]


def _steady(detection: Detection, neighbours: list[Detection | None]) -> bool:
    """Whether the board held still in the image around ``detection``: it
    matches every neighbouring frame that saw the board, and at least one
    did."""
    seen = [n for n in neighbours if n is not None]
    return bool(seen) and all(_held(detection, n) for n in seen)


def _held(a: Detection, b: Detection) -> bool:
    common, ia, ib = np.intersect1d(a.ids, b.ids, return_indices=True)
    if len(common) < 6:
        return False
    moved = np.linalg.norm(a.pixels[ia] - b.pixels[ib], axis=1)
    return bool(np.median(moved) < _HELD_PX)


def _corner_record(
    camera: str, stamp: int, detection: Detection | None, phase: str, placement: int
) -> dict[str, Any]:
    return {
        "camera": camera,
        "stamp_ns": int(stamp),
        "phase": phase,
        "placement": placement,
        "markers": 0 if detection is None else int(detection.markers),
        "ids": [] if detection is None else [int(v) for v in detection.ids],
        "pixels": []
        if detection is None
        else [[round(float(x), 4), round(float(y), 4)] for x, y in detection.pixels],
    }


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    r = a[:3, :3].T @ b[:3, :3]
    return math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(r) - 1) / 2))))
