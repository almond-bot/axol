"""Browse MCAP episodes in the panel: list them, play their video, chart joints.

The Datasets page reads an MCAP recording (one ``episode_NNNNNN.mcap`` per
episode, see :mod:`.recorder`) through the same API as a LeRobot dataset.
Everything here is read-only and reads as little of each file as it can:

- The listing opens each file's summary section only (the footer's index of
  channels, schemas, chunks, metadata and statistics), which the writer
  puts at the end of a finished file. A file with no summary (a take still
  being written, or one cut short) is skipped and counted.
- A camera's video and the joint topics are read through the chunks' message
  indexes (:func:`iter_channel`): each wanted message is seeked to and read
  on its own, so a joint chart never reads the video, which is most of the
  file. Only a compressed chunk, which the recorder never writes, is read
  whole.
- The video is H.264 or H.265 access units as the camera encoded them. A
  child process (:mod:`.remux`) muxes one camera's frames into a
  quick-starting mp4 the browser plays, cached like a LeRobot preview cut.

Summaries are cached per file version (size, mtime, inode), as the LeRobot
listing caches its ``meta/episodes`` rows.
"""

from __future__ import annotations

import hashlib
import logging
import re
import struct
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import numpy as np

from ...constants import ARM_JOINTS, Joint, urdf_joint_name
from ..dataset_browser import (
    DatasetBrowseError,
    DatasetEpisodes,
    EpisodeSummary,
    EpisodeVideo,
    cached_cut,
    preview_step,
)
from ..datasets import mcap_episode_files
from ..episode_data import _largest_joint_jump, _rounded
from .decode import CdrDecodeError, JointStateDecoder

_logger = logging.getLogger(__name__)

VIDEO_SCHEMA = "foxglove_msgs/msg/CompressedVideo"
JOINT_STATE_SCHEMA = "sensor_msgs/msg/JointState"
_EPISODE_RE = re.compile(r"^episode_(\d+)\.mcap$")
# An MCAP record starts with its opcode (1 byte) and length (8 bytes).
_RECORD_HEADER = struct.Struct("<BQ")
# A Chunk record's fields before its records: opcode, length, start time,
# end time, uncompressed size, CRC, the compression string's length and the
# records' length. The compression string itself comes between.
_CHUNK_RECORDS_AT = 1 + 8 + 8 + 8 + 8 + 4 + 4 + 8
# The joint charts are sent at about this rate (the cameras' rate): the
# 240 Hz joint states are decimated to it after the checks run on every
# sample.
CHART_RATE_HZ = 60.0
# A joint sample this many periods after the previous one counts as
# dropped samples (as the LeRobot episode data counts frames).
GAP_FACTOR = 1.5


class McapReadError(DatasetBrowseError):
    """The file can't be read as an MCAP episode (unfinished or broken)."""


# --------------------------------------------------------------------------
# Reading a file: summary, metadata and one channel's messages
# --------------------------------------------------------------------------


def _read_record_header(f: IO[bytes]) -> tuple[int, int]:
    head = f.read(_RECORD_HEADER.size)
    if len(head) != _RECORD_HEADER.size:
        raise McapReadError("the file ends inside a record")
    return _RECORD_HEADER.unpack(head)


def open_summary(f: IO[bytes]) -> tuple[Any, Any]:
    """The seeking reader for ``f`` and the file's summary.

    Raises :class:`McapReadError` when the file is not an MCAP file or has
    no summary (it was never finished, or its end is missing).
    """
    from mcap.exceptions import McapError
    from mcap.reader import make_reader

    try:
        reader = make_reader(f)
        summary = reader.get_summary()
    except (McapError, OSError, ValueError, struct.error) as exc:
        raise McapReadError(f"not a readable MCAP file: {exc}") from exc
    if summary is None or summary.statistics is None:
        raise McapReadError("the file has no summary (it was not finished)")
    return reader, summary


def iter_channel(
    f: IO[bytes], summary: Any, channel_id: int
) -> Iterator[tuple[int, bytes]]:
    """``(log_time, data)`` of every message on one channel, in file order.

    Reads through the chunks' message indexes, so only that channel's
    messages are read (see the module docstring). A chunk without message
    indexes, or a compressed one, is read whole and filtered.
    """
    from mcap.data_stream import ReadDataStream
    from mcap.opcode import Opcode
    from mcap.reader import NonSeekingReader
    from mcap.records import Chunk, Message, MessageIndex
    from mcap.stream_reader import breakup_chunk

    if not summary.chunk_indexes:
        # Not chunked, or not indexed: the one pass there is.
        f.seek(0)
        for _schema, _channel, message in NonSeekingReader(f).iter_messages():
            if message.channel_id == channel_id:
                yield message.log_time, message.data
        return

    def whole_chunk(chunk_index: Any) -> Iterator[tuple[int, bytes]]:
        f.seek(chunk_index.chunk_start_offset + _RECORD_HEADER.size)
        chunk = Chunk.read(ReadDataStream(f))
        for record in breakup_chunk(chunk):
            if isinstance(record, Message) and record.channel_id == channel_id:
                yield record.log_time, record.data

    for chunk_index in sorted(
        summary.chunk_indexes, key=lambda c: c.chunk_start_offset
    ):
        if not chunk_index.message_index_offsets or chunk_index.compression:
            yield from whole_chunk(chunk_index)
            continue
        index_at = chunk_index.message_index_offsets.get(channel_id)
        if index_at is None:
            continue  # the channel has no message in this chunk
        f.seek(index_at)
        opcode, _length = _read_record_header(f)
        if opcode != Opcode.MESSAGE_INDEX:
            raise McapReadError("a chunk's message index is not where its index says")
        index = MessageIndex.read(ReadDataStream(f))
        records_at = (
            chunk_index.chunk_start_offset
            + _CHUNK_RECORDS_AT
            + len(chunk_index.compression.encode())
        )
        for _log_time, offset in index.records:
            f.seek(records_at + offset)
            opcode, length = _read_record_header(f)
            if opcode != Opcode.MESSAGE:
                raise McapReadError("a message is not where its index says")
            message = Message.read(ReadDataStream(f), length)
            yield message.log_time, message.data


def _topic_names(text: str) -> dict[str, str]:
    """The file's ``default=new`` topic renames (see :mod:`.topics`)."""
    out: dict[str, str] = {}
    for pair in text.split(","):
        old, sep, new = (part.strip() for part in pair.partition("="))
        if sep and old and new:
            out[old] = new
    return out


# --------------------------------------------------------------------------
# One episode file
# --------------------------------------------------------------------------


@dataclass
class McapTopic:
    topic: str
    type: str
    messages: int
    channel_id: int

    def to_dict(self) -> dict[str, Any]:
        return {"topic": self.topic, "type": self.type, "messages": self.messages}


@dataclass
class McapCamera:
    """One recorded camera: its video topic and what the metadata says of it."""

    key: str  # the video topic without ``/video``: ``/head/left``
    topic: str
    channel_id: int
    frames: int
    fps: float | None
    width: int | None
    height: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "frames": self.frames,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class McapEpisodeFile:
    """What one file's summary says about its episode."""

    path: Path
    index: int
    size_bytes: int
    # The episode's clock origin and end: the first and last message time.
    # Video cuts and joint data are relative to the origin, so every camera
    # and chart shares one timeline.
    origin_ns: int
    end_ns: int
    metadata: dict[str, dict[str, str]]
    topics: list[McapTopic]
    cameras: dict[str, McapCamera]
    # Default topic name -> the name in this file (renamed topics).
    renames: dict[str, str] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return max(0.0, (self.end_ns - self.origin_ns) / 1e9)

    @property
    def episode(self) -> dict[str, str]:
        return self.metadata.get("episode", {})

    @property
    def recording(self) -> dict[str, str]:
        return self.metadata.get("recording", {})

    @property
    def task(self) -> str:
        return self.episode.get("task", "")

    @property
    def fps(self) -> int:
        """The cameras' frame rate (the first camera's), 0 without video."""
        for camera in self.cameras.values():
            if camera.fps:
                return int(round(camera.fps))
        return 0

    @property
    def keyframe_interval(self) -> int:
        try:
            return max(1, int(self.recording.get("keyframe_interval") or 1))
        except ValueError:
            return 1

    def channel(self, default_topic: str) -> McapTopic | None:
        """The topic recorded under ``default_topic`` (renamed or not)."""
        name = self.renames.get(default_topic, default_topic)
        return next((t for t in self.topics if t.topic == name), None)

    def summary(self) -> EpisodeSummary:
        duration = self.duration_s
        frames = min((c.frames for c in self.cameras.values()), default=0)
        return EpisodeSummary(
            index=self.index,
            length=frames,
            duration_s=duration,
            tasks=[self.task] if self.task else [],
            videos={
                key: EpisodeVideo(self.path.name, 0.0, duration) for key in self.cameras
            },
            mcap=self.details(),
        )

    def details(self) -> dict[str, Any]:
        """The file details the page shows beside the player."""
        episode = self.episode
        robot = self.metadata.get("robot", {})
        start = episode.get("start_time") or _iso(self.origin_ns)
        return {
            "file": self.path.name,
            "sizeBytes": self.size_bytes,
            "startTime": start,
            "uuid": episode.get("uuid", ""),
            "operator": episode.get("operator", ""),
            "outcome": episode.get("outcome", ""),
            "robotSerial": robot.get("serial", ""),
            "softwareVersion": robot.get("software_version", ""),
            "codec": self.recording.get("video_codec", ""),
            "keyframeInterval": self.keyframe_interval,
            "cameras": {key: cam.to_dict() for key, cam in self.cameras.items()},
            "topics": [t.to_dict() for t in self.topics],
            "custom": dict(self.metadata.get("custom", {})),
        }


def _iso(unix_ns: int) -> str:
    return datetime.fromtimestamp(unix_ns / 1e9, tz=UTC).isoformat(
        timespec="milliseconds"
    )


def _camera_of(topic: str, default_topic: str, recording: dict[str, str]) -> tuple:
    """A video topic's camera key and its metadata (fps, width, height)."""
    key = topic[: -len("/video")] if topic.endswith("/video") else topic
    default_key = (
        default_topic[: -len("/video")]
        if default_topic.endswith("/video")
        else default_topic
    )
    prefix = default_key.strip("/").replace("/", "_")

    def number(name: str, cast: Any) -> Any:
        try:
            return cast(recording[f"{prefix}.{name}"])
        except (KeyError, ValueError, TypeError):
            return None

    return key, number("fps", float), number("width", int), number("height", int)


def read_file(path: Path) -> McapEpisodeFile:
    """One file's summary (its channels, counts, times and metadata)."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise McapReadError(str(exc)) from exc
    match = _EPISODE_RE.match(path.name)
    with open(path, "rb") as f:
        reader, summary = open_summary(f)
        try:
            metadata = {
                record.name: dict(record.metadata) for record in reader.iter_metadata()
            }
        except Exception as exc:  # noqa: BLE001 - any torn record
            raise McapReadError(f"unreadable metadata: {exc}") from exc
    statistics = summary.statistics
    recording = metadata.get("recording", {})
    renames = _topic_names(recording.get("topic_names", ""))
    default_name = {new: old for old, new in renames.items()}
    topics: list[McapTopic] = []
    cameras: dict[str, McapCamera] = {}
    for channel_id, channel in sorted(summary.channels.items()):
        schema = summary.schemas.get(channel.schema_id)
        type_name = schema.name if schema is not None else ""
        count = int(statistics.channel_message_counts.get(channel_id, 0))
        topics.append(McapTopic(channel.topic, type_name, count, channel_id))
        if type_name == VIDEO_SCHEMA and count > 0:
            key, fps, width, height = _camera_of(
                channel.topic, default_name.get(channel.topic, channel.topic), recording
            )
            span = (statistics.message_end_time - statistics.message_start_time) / 1e9
            if not fps and count > 1 and span > 0:
                fps = round((count - 1) / span, 3)
            cameras[key] = McapCamera(
                key, channel.topic, channel_id, count, fps, width, height
            )
    if match:
        index = int(match.group(1))
    else:
        try:
            index = int(metadata.get("episode", {}).get("index", ""))
        except ValueError:
            index = -1
    return McapEpisodeFile(
        path=path,
        index=index,
        size_bytes=size,
        origin_ns=int(statistics.message_start_time),
        end_ns=int(statistics.message_end_time),
        metadata=metadata,
        topics=topics,
        cameras=dict(sorted(cameras.items())),
        renames=renames,
    )


# Summaries by file, reused while the file is unchanged (see the module
# docstring). ``None`` remembers a file that could not be read, so a broken
# file is not parsed again on every refresh.
_files: dict[Path, tuple[tuple[int, int, int], McapEpisodeFile | None]] = {}
_files_guard = threading.Lock()


def file_summary(path: Path) -> McapEpisodeFile:
    """:func:`read_file`, cached per file version."""
    st = path.stat()
    key = (st.st_mtime_ns, st.st_size, st.st_ino)
    with _files_guard:
        hit = _files.get(path)
    if hit is not None and hit[0] == key:
        if hit[1] is None:
            raise McapReadError("the file could not be read")
        return hit[1]
    try:
        summary = read_file(path)
    except McapReadError:
        with _files_guard:
            _files[path] = (key, None)
        raise
    with _files_guard:
        _files[path] = (key, summary)
    return summary


# --------------------------------------------------------------------------
# A recording: the episodes listing
# --------------------------------------------------------------------------


def read_episodes(root: Path) -> DatasetEpisodes:
    """Every readable episode file in ``root``, by index."""
    files: list[McapEpisodeFile] = []
    unreadable = 0
    for path in mcap_episode_files(root):
        try:
            files.append(file_summary(path))
        except (McapReadError, OSError) as exc:
            _logger.debug("skipping %s: %s", path, exc)
            unreadable += 1
    files.sort(key=lambda e: (e.index, e.path.name))
    # Every episode's cameras, in the order they first appear.
    cameras: dict[str, None] = {}
    tasks: dict[str, None] = {}
    for episode in files:
        cameras.update(dict.fromkeys(episode.cameras))
        if episode.task:
            tasks[episode.task] = None
    return DatasetEpisodes(
        fps=next((e.fps for e in files if e.fps), 0),
        cameras=list(cameras),
        tasks=list(tasks),
        episodes=[e.summary() for e in files],
        unreadable_files=unreadable,
        format="mcap",
        size_bytes=sum(e.size_bytes for e in files),
    )


def episode_file(root: Path, episode_index: int) -> McapEpisodeFile:
    """The readable file in ``root`` recorded as episode ``episode_index``."""
    for path in mcap_episode_files(root):
        match = _EPISODE_RE.match(path.name)
        if match and int(match.group(1)) != episode_index:
            continue
        try:
            episode = file_summary(path)
        except (McapReadError, OSError):
            continue
        if episode.index == episode_index:
            return episode
    raise DatasetBrowseError(f"episode {episode_index} not found")


def episode_path(root: Path, episode_index: int) -> Path:
    """The ``.mcap`` file of an episode (for downloading it)."""
    return episode_file(root, episode_index).path


# --------------------------------------------------------------------------
# Video
# --------------------------------------------------------------------------


def episode_preview(
    root: Path,
    episode_index: int,
    camera: str,
    preview_fps: int,
    *,
    cache_dir: Path | None = None,
) -> Path:
    """A cached mp4 of one camera's episode, cut from the MCAP file.

    Starts at the episode's origin, keeping every ``preview_step``-th frame
    for ``preview_fps`` when every frame is a keyframe (the default
    recording), else every frame. Cut by :mod:`.remux` in a low-priority
    child process and cached like a LeRobot preview.
    """
    episode = episode_file(root, episode_index)
    source = episode.cameras.get(camera)
    if source is None:
        raise DatasetBrowseError(f"episode {episode_index} has no {camera!r} video")
    step = (
        preview_step(episode.fps, preview_fps) if episode.keyframe_interval == 1 else 1
    )
    st = episode.path.stat()
    key = hashlib.sha256(
        f"{episode.path}|{st.st_size}|{st.st_mtime_ns}|{source.topic}|{step}".encode()
    ).hexdigest()[:32]
    return cached_cut(
        key,
        lambda tmp: [
            sys.executable,
            "-m",
            "almond_axol.recording.mcap.remux",
            str(episode.path),
            tmp,
            "--topic",
            source.topic,
            "--origin-ns",
            str(episode.origin_ns),
            "--step",
            str(step),
        ],
        cache_dir=cache_dir,
    )


def episode_video(
    root: Path, episode_index: int, camera: str
) -> tuple[Path, EpisodeVideo]:
    """Every frame of one camera's episode as an mp4, and its span."""
    episode = episode_file(root, episode_index)
    if camera not in episode.cameras:
        raise DatasetBrowseError(f"episode {episode_index} has no {camera!r} video")
    path = episode_preview(root, episode_index, camera, 0)
    return path, EpisodeVideo(episode.path.name, 0.0, episode.duration_s)


# --------------------------------------------------------------------------
# Joint data
# --------------------------------------------------------------------------

# /joint_states names (URDF joint names) -> the dataset feature names the
# panel charts and replays (``left_shoulder_1.pos``).
_FEATURE_NAMES: dict[str, str] = {
    urdf_joint_name(joint, is_left=is_left): f"{side}_{joint.value}.pos"
    for side, is_left in (("left", True), ("right", False))
    for joint in ARM_JOINTS
}
_FEATURE_NAMES.update(
    {
        f"{side}_gripper": f"{side}_{Joint.GRIPPER.value}.pos"
        for side in ("left", "right")
    }
)


def _feature_name(name: str) -> str:
    return _FEATURE_NAMES.get(name, f"{name}.pos")


def _joint_series(
    f: IO[bytes], summary: Any, channel_id: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """One JointState topic as ``(times_ns, {name: positions})``, by time.

    A message that leaves a joint out (a command for one arm) gives NaN for
    it. Torn messages are skipped.
    """
    decoder = JointStateDecoder()
    runs: list[tuple[list[str], list[int], list[np.ndarray]]] = []
    last_names: list[str] | None = None
    for log_time, data in iter_channel(f, summary, channel_id):
        try:
            state = decoder.decode(data)
        except CdrDecodeError:
            continue
        if len(state.position) != len(state.names):
            continue
        if state.names is not last_names:
            last_names = state.names
            runs.append((state.names, [], []))
        runs[-1][1].append(log_time)
        runs[-1][2].append(state.position)
    columns: dict[str, int] = {}
    for names, _, _ in runs:
        for name in names:
            columns.setdefault(name, len(columns))
    total = sum(len(times) for _, times, _ in runs)
    t = np.empty(total, dtype=np.int64)
    values = np.full((total, len(columns)), np.nan)
    at = 0
    for names, times, positions in runs:
        n = len(times)
        t[at : at + n] = times
        values[at : at + n, [columns[name] for name in names]] = np.array(positions)
        at += n
    order = np.argsort(t, kind="stable")
    t = t[order]
    values = values[order]
    return t, {name: values[:, i] for name, i in columns.items()}


def _sample_at(t_from: np.ndarray, values: np.ndarray, t_to: np.ndarray) -> np.ndarray:
    """``values`` (on ``t_from``) at each ``t_to``: the last one at or before it."""
    if len(t_from) == 0:
        return np.full(len(t_to), np.nan)
    index = np.searchsorted(t_from, t_to, side="right") - 1
    out = values[np.clip(index, 0, len(values) - 1)]
    out = out.astype(np.float64, copy=True)
    out[index < 0] = np.nan
    return out


def read_episode_data(root: Path, episode_index: int) -> dict[str, Any]:
    """One episode's joints and commands in ``episode_data``'s shape.

    ``state`` holds the measured joints (``/joint_states``), ``action`` the
    commanded ones (``/joint_command``) sampled at the same times, both under
    the dataset feature names so the panel's charts and 3D replay read them
    as a LeRobot episode's. Gripper poses are left for the browser to work
    out from the joints, as for a joint-space LeRobot episode. The checks
    (dropped samples, the largest joint jump) run on every sample; the
    series are then decimated to about :data:`CHART_RATE_HZ`.
    """
    episode = episode_file(root, episode_index)
    states = episode.channel("/joint_states")
    if states is None:
        raise DatasetBrowseError(f"episode {episode_index} has no /joint_states")
    commands = episode.channel("/joint_command")
    with open(episode.path, "rb") as f:
        _reader, summary = open_summary(f)
        t_ns, positions = _joint_series(f, summary, states.channel_id)
        if commands is not None:
            cmd_ns, commanded = _joint_series(f, summary, commands.channel_id)
        else:
            cmd_ns, commanded = np.zeros(0, dtype=np.int64), {}
    if len(t_ns) == 0:
        raise DatasetBrowseError(f"episode {episode_index} has no joint samples")

    t = (t_ns - episode.origin_ns) / 1e9
    try:
        rate = float(episode.recording.get("joint_rate_hz") or 0)
    except ValueError:
        rate = 0.0
    gaps = np.diff(t)
    if rate <= 0:
        rate = (
            1.0 / float(np.median(gaps)) if len(gaps) and np.median(gaps) > 0 else 0.0
        )
    nominal = 1.0 / rate if rate > 0 else 0.0
    dropped = gaps[gaps > nominal * GAP_FACTOR] if nominal > 0 else gaps[:0]

    names = [_feature_name(name) for name in positions]
    full = np.column_stack([positions[name] for name in positions])
    joint_jump = _largest_joint_jump(names, full, t)

    step = max(1, int(round(rate / CHART_RATE_HZ))) if rate > 0 else 1
    keep = slice(None, None, step)
    t_out = t[keep]
    cmd_t = (cmd_ns - episode.origin_ns) / 1e9
    return {
        "episode": episode_index,
        "fps": int(round(rate / step)) if rate > 0 else 0,
        "frames": int(len(t_out)),
        "space": "joint",
        "t": _rounded(t_out, 4),
        "state": {
            _feature_name(name): _rounded(values[keep], 4)
            for name, values in positions.items()
        },
        "action": {
            _feature_name(name): _rounded(_sample_at(cmd_t, values, t_out), 4)
            for name, values in commanded.items()
        },
        "pose": {},
        "actionPose": {},
        "poseLagMs": None,
        "intervention": None,
        "checks": {
            "droppedFrames": int(
                sum(round(g / nominal) - 1 for g in dropped) if nominal > 0 else 0
            ),
            "longestGapS": round(float(gaps.max()), 3) if len(gaps) else 0.0,
            "jointJump": joint_jump,
            "poseJump": None,
        },
    }


__all__ = [
    "CHART_RATE_HZ",
    "McapCamera",
    "McapEpisodeFile",
    "McapReadError",
    "McapTopic",
    "episode_file",
    "episode_path",
    "episode_preview",
    "episode_video",
    "file_summary",
    "iter_channel",
    "open_summary",
    "read_episode_data",
    "read_episodes",
    "read_file",
]
