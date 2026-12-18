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

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .board import Board, Detection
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


@dataclass
class Phase:
    kind: str  # "head", "table" or "wall"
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


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


def read(
    path: Path,
    board: Board,
    *,
    arm_joints: dict[str, list[str]],
    progress: Any = None,
) -> Recording:
    """Every usable still view of the board in the recording at ``path``.

    ``arm_joints`` maps ``left`` / ``right`` to that arm's URDF joint names
    (what ``/joint_states`` calls them).

    The file is read in passes and only the frames looked at are decoded, one
    at a time: a recording holds tens of GB of video, more than the robot's
    memory. The first pass takes the joint states, the cameras' info and each
    frame's time; the second decodes the frames at the arms' still moments
    and every head camera frame of a head phase; the third decodes the head
    camera's right eye at the moments the left eye found the board held.
    """
    import av
    from mcap.reader import make_reader

    path = Path(path)
    topic_camera = {f"{prefix}/video": key for key, prefix in CAMERAS.items()}
    info_camera = {f"{prefix}/camera_info": key for key, prefix in CAMERAS.items()}

    # Pass 1: everything but the video, and each frame's time.
    metadata: dict[str, dict[str, str]] = {}
    with open(path, "rb") as f:
        for record in make_reader(f).iter_metadata():
            metadata[record.name] = dict(record.metadata)
    infos: dict[str, Any] = {}
    joint_t: list[int] = []
    joint_q: list[list[float]] = []
    names: list[str] = []
    frame_times: dict[str, list[int]] = defaultdict(list)
    stereo = None
    imu_camera = {topic: key for key, topic in IMUS.items()}
    imu_samples: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(
        list
    )
    imu_frames: dict[str, str] = {}
    statics: dict[str, tuple[str, np.ndarray]] = {}
    for topic, message, decoder in _messages(
        path,
        [*topic_camera, *info_camera, "/joint_states", "/tf_static", *imu_camera],
    ):
        if topic in topic_camera:
            frame_times[topic_camera[topic]].append(message.log_time)
        elif topic in info_camera and info_camera[topic] not in infos:
            infos[info_camera[topic]] = decoder(message.data)
        elif topic == "/joint_states":
            msg = decoder(message.data)
            if not names:
                names = list(msg.name)
            joint_t.append(message.log_time)
            joint_q.append(list(msg.position))
        elif topic == "/tf_static":
            msg = decoder(message.data)
            if stereo is None:
                stereo = _stereo(msg)
            statics.update(_rotations(msg))
        elif topic in imu_camera:
            msg = decoder(message.data)
            key = imu_camera[topic]
            imu_frames.setdefault(key, str(msg.header.frame_id))
            a, g = msg.linear_acceleration, msg.angular_velocity
            imu_samples[key].append(
                (message.log_time, a.x, a.y, a.z, math.hypot(g.x, g.y, g.z))
            )
    episode = metadata.get("episode", {})
    phases = [Phase(**p) for p in json.loads(episode.get("calibration_phases", "[]"))]
    lenses: dict[str, Lens] = {}
    intrinsics: dict[str, dict[str, Any]] = {}
    for key, info in infos.items():
        lenses[key], intrinsics[key] = _lens(info)
    out = Recording(
        path=path,
        recording_id=episode.get("uuid", ""),
        sha256=_sha256(path),
        metadata=metadata,
        phases=phases,
        lenses=lenses,
        intrinsics=intrinsics,
        stereo=stereo,
    )
    times = np.asarray(joint_t, dtype=np.int64)
    q = np.asarray(joint_q, dtype=np.float64)
    column = {n: i for i, n in enumerate(names)}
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
    stamps = {
        key: np.asarray(values, dtype=np.int64) for key, values in frame_times.items()
    }

    optical = {key: str(info.header.frame_id) for key, info in infos.items()}
    ups = {
        key: _UpFinder(samples, statics, imu_frames.get(key, ""), optical.get(key, ""))
        for key, samples in imu_samples.items()
    }

    def up_at(key: str, stamp: int) -> np.ndarray | None:
        finder = ups.get(key)
        return finder.at(stamp) if finder is not None else None

    def joints_at(stamp: int) -> dict[str, float]:
        i = int(np.clip(np.searchsorted(times, stamp), 1, len(times) - 1))
        w = (stamp - times[i - 1]) / max(times[i] - times[i - 1], 1)
        row = (1 - w) * q[i - 1] + w * q[i]
        return {n: float(row[c]) for n, c in column.items()}

    # Moments to look at: the arm's still spans in a table or wall phase (for
    # every camera), and every frame of a head phase (the board moves by hand).
    wanted: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    for phase in phases:
        if phase.kind in PLACED:
            cols = [column[n] for n in arm_joints.get(phase.arm, []) if n in column]
            inside = (times >= phase.start_ns) & (times <= phase.end_ns)
            for start, end in _still_windows(times[inside], q[inside][:, cols]):
                moment = max((start + end) // 2, end - int(_PICK_BEFORE_END_S * 1e9))
                for key in CAMERAS:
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

    def decode(au: bytes, fmt: str) -> np.ndarray | None:
        ctx = av.CodecContext.create("hevc" if fmt == "h265" else "h264", "r")
        frames = ctx.decode(av.Packet(au)) + ctx.decode(None)
        return frames[0].to_ndarray(format="gray") if frames else None

    def detect(message: Any, decoder: Any) -> Detection | None:
        msg = decoder(message.data)
        image = decode(bytes(msg.data), str(msg.format))
        return board.detect(image) if image is not None else None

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
    decoded: dict[str, dict[int, Detection | None]] = defaultdict(dict)
    index: dict[str, int] = defaultdict(int)
    for topic, message, decoder in _messages(path, list(topic_camera)):
        key = topic_camera[topic]
        i = index[key]
        index[key] += 1
        picked_here = picks.get(key, {}).get(i)
        in_head = key == "head_left" and i in head_phase
        near = i in beside.get(key, ())
        if picked_here is None and not in_head and not near:
            continue
        detection = detect(message, decoder)
        stamp = int(stamps[key][i])
        if picked_here is not None or near:
            decoded[key][i] = detection
        if in_head:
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
        i = -1
        for _topic, message, decoder in _messages(
            path, [f"{CAMERAS['head_right']}/video"]
        ):
            i += 1
            if i not in targets:
                continue
            detection = detect(message, decoder)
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
