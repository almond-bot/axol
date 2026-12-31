"""Cut one camera's episode out of an MCAP file into a quick-starting mp4.

An MCAP episode stores each camera's frames as H.264 or H.265 access units
(``foxglove_msgs/CompressedVideo``), each at the time the sensor exposed it.
A browser plays neither the file nor the bare stream, so the dataset browser
muxes the frames into an mp4: no decode, no encode, the bytes are copied.
Each frame keeps its recorded time, relative to the episode's first message
(``--origin-ns``), so every camera's cut and the joint charts share one
clock. The index (``moov``) goes first, so playback starts before the file
has downloaded.

With ``--step N`` every Nth frame is kept, for a lighter preview over a slow
link. That is only sound when every frame is a keyframe (the recorder's
default); a stream with predicted frames is copied whole instead.

Runs as a child process of the serve backend (``python -m
almond_axol.recording.mcap.remux``), like ``preview_remux``: the control
loop may be a thread of that process, and the mux loop holds the GIL per
frame. The child lowers its priority and keeps to the background cores.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

# PyAV's demuxer names for the bare streams, by the CompressedVideo format.
_RAW_FORMATS = {"h264": "h264", "h265": "hevc"}
# NAL unit types of keyframes: H.264 IDR, H.265 BLA, IDR and CRA.
_KEYFRAME_NALS = {"h264": frozenset({5}), "h265": frozenset(range(16, 22))}
_START_CODE = b"\x00\x00\x01"
# The mp4's clock: microseconds.
_TIME_BASE = Fraction(1, 1_000_000)


def video_parts(data: bytes) -> tuple[bytes, str]:
    """``(payload, format)`` of a CDR ``foxglove_msgs/CompressedVideo``."""
    from .decode import CdrReader

    r = CdrReader(data)
    r.time_ns()
    r.string()  # frame_id
    size = r.u32()
    payload = data[r.pos : r.pos + size]
    r.pos += size
    return payload, r.string()


def is_keyframe(payload: bytes, codec: str) -> bool:
    """Does the access unit hold a keyframe slice?"""
    wanted = _KEYFRAME_NALS.get(codec, frozenset())
    at = payload.find(_START_CODE)
    while at >= 0 and at + 3 < len(payload):
        header = payload[at + 3]
        nal = (header >> 1) & 0x3F if codec == "h265" else header & 0x1F
        if nal in wanted:
            return True
        at = payload.find(_START_CODE, at + 3)
    return False


def _frames(path: Path, topic: str) -> Iterator[tuple[int, bytes, str]]:
    """The camera's frames as ``(log_time, payload, format)``, in file order.

    Streams them: a camera's episode is most of the file, too much to hold.
    """
    from .browser import McapReadError, iter_channel, open_summary

    with open(path, "rb") as f:
        _reader, summary = open_summary(f)
        channel_id = next(
            (cid for cid, ch in summary.channels.items() if ch.topic == topic), None
        )
        if channel_id is None:
            raise McapReadError(f"no {topic} in {path.name}")
        for log_time, data in iter_channel(f, summary, channel_id):
            payload, fmt = video_parts(data)
            yield log_time, payload, fmt


class _PredictedFrame(Exception):
    """A frame that needs the one before it turned up while decimating."""


def _cut(
    path: Path, dst: Path, topic: str, origin_ns: int, step: int
) -> dict[str, Any]:
    import av

    frames = _frames(path, topic)
    # The stream starts at its first keyframe, whose parameter sets give it
    # its shape (size, profile) and the mp4 its decoder configuration.
    codec = ""
    first: tuple[int, bytes] | None = None
    total = 0
    for log_time, payload, fmt in frames:
        total += 1
        codec = fmt
        if is_keyframe(payload, fmt):
            first = (log_time, payload)
            break
    if first is None:
        raise ValueError(
            f"{topic} has no keyframe" if total else f"{topic} has no frames"
        )
    raw = _RAW_FORMATS.get(codec)
    if raw is None:
        raise ValueError(f"unsupported video format {codec!r}")

    with (
        av.open(io.BytesIO(first[1]), format=raw) as probe,
        av.open(str(dst), "w", format="mp4", options={"movflags": "+faststart"}) as out,
    ):
        template = probe.streams.video[0]
        stream = out.add_stream_from_template(template, opaque=True)
        stream.time_base = _TIME_BASE
        kept = 0
        # The frame waiting for the next one's time, to get its duration.
        pending: tuple[int, bytes, bool] | None = None
        last_pts = -1
        period = 0

        def write(pts: int, payload: bytes, keyframe: bool, next_pts: int) -> None:
            nonlocal kept
            packet = av.Packet(payload)
            packet.pts = packet.dts = pts
            packet.duration = max(1, next_pts - pts)
            packet.is_keyframe = keyframe
            packet.stream = stream
            out.mux(packet)
            kept += 1

        def take(index: int, log_time: int, payload: bytes) -> None:
            nonlocal pending, last_pts, period
            keyframe = is_keyframe(payload, codec)
            if step > 1 and not keyframe:
                raise _PredictedFrame
            if index % step:
                return
            # The first frame stands in from the episode's start: the
            # camera's first keyframe comes a little after it.
            pts = 0 if pending is None else max(0, (log_time - origin_ns) // 1000)
            if pts <= last_pts:
                return  # never out of order or twice
            if pending is not None:
                period = pts - pending[0]
                write(pending[0], pending[1], pending[2], pts)
            pending = (pts, payload, keyframe)
            last_pts = pts

        take(0, *first)
        for index, (log_time, payload, _) in enumerate(frames, start=1):
            total += 1
            take(index, log_time, payload)
        if pending is not None:
            write(pending[0], pending[1], pending[2], pending[0] + max(period, 1))
    return {"frames": kept, "source_frames": total, "decimated": step > 1}


def remux(
    path: Path, dst: Path, topic: str, origin_ns: int, step: int
) -> dict[str, Any]:
    """Write ``topic``'s frames to ``dst``; see the module docstring.

    Returns ``{"frames": kept, "source_frames": n, "decimated": bool}``;
    ``decimated`` is False when the stream has predicted frames (copied
    whole).
    """
    try:
        return _cut(path, dst, topic, origin_ns, step)
    except _PredictedFrame:
        return _cut(path, dst, topic, origin_ns, 1)


def _lower_priority() -> None:
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        from ...utils import affinity

        affinity.pin_background()
    except Exception:  # best-effort: an unpinned cut is still correct
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--topic", required=True, help="the camera's video topic")
    parser.add_argument(
        "--origin-ns", type=int, required=True, help="the episode's first message time"
    )
    parser.add_argument("--step", type=int, default=1, help="keep every Nth frame")
    args = parser.parse_args(argv)
    _lower_priority()
    result = remux(args.src, args.dst, args.topic, args.origin_ns, max(1, args.step))
    json.dump(result, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
