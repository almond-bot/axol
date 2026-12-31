"""Fast CDR decoders for the messages the dataset browser reads back.

The browser charts an episode's joints from its ``/joint_states`` (240 Hz)
and ``/joint_command`` messages. ``mcap_ros2``'s generic decoder interprets
the schema field by field, which costs about a millisecond per message: a
minute of joint states would take the serve process out of service for ten
seconds or more. These decoders read the same bytes with ``struct`` and
NumPy, mirroring the encoders in :mod:`.messages` (the tests round-trip every
field through both).

A :class:`JointStateDecoder` also remembers the name block of the last
message it saw: every ``/joint_states`` message of an episode names the same
joints in the same order, so after the first one only the three number
sequences are parsed.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

_ENCAPSULATION_SIZE = 4
_U32 = struct.Struct("<I")
_TIME = struct.Struct("<iI")
_F64 = np.dtype("<f8")


class CdrDecodeError(ValueError):
    """The bytes are not the message they should be."""


class CdrReader:
    """Reads CDR (little-endian XCDR1) primitives from one message buffer.

    Alignment is relative to the byte after the 4-byte encapsulation header,
    as :class:`.messages.CdrWriter` writes it.
    """

    __slots__ = ("data", "pos")

    def __init__(self, data: bytes, pos: int = _ENCAPSULATION_SIZE) -> None:
        if len(data) < _ENCAPSULATION_SIZE:
            raise CdrDecodeError("message shorter than its encapsulation header")
        self.data = data
        self.pos = pos

    def align(self, size: int) -> None:
        self.pos += -(self.pos - _ENCAPSULATION_SIZE) % size

    def _take(self, n: int) -> int:
        start = self.pos
        end = start + n
        if end > len(self.data):
            raise CdrDecodeError("message ends inside a field")
        self.pos = end
        return start

    def u32(self) -> int:
        self.align(4)
        return _U32.unpack_from(self.data, self._take(4))[0]

    def time_ns(self) -> int:
        self.align(4)
        sec, nanosec = _TIME.unpack_from(self.data, self._take(8))
        return sec * 1_000_000_000 + nanosec

    def string(self) -> str:
        length = self.u32()
        if length == 0:
            return ""
        start = self._take(length)
        return self.data[start : start + length - 1].decode(errors="replace")

    def string_seq(self) -> list[str]:
        return [self.string() for _ in range(self.u32())]

    def f64_seq(self) -> np.ndarray:
        n = self.u32()
        if n == 0:
            return np.zeros(0)
        self.align(8)
        start = self._take(8 * n)
        return np.frombuffer(self.data, _F64, n, start)


@dataclass
class JointState:
    stamp_ns: int
    names: list[str]
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray


class JointStateDecoder:
    """Decodes ``sensor_msgs/JointState`` messages, one topic at a time."""

    __slots__ = ("_block", "_names")

    def __init__(self) -> None:
        # The bytes from the frame_id through the name sequence, and the names
        # they spell, of the last message decoded.
        self._block: bytes | None = None
        self._names: list[str] = []

    def decode(self, data: bytes) -> JointState:
        r = CdrReader(data)
        stamp = r.time_ns()
        block = self._block
        if block is not None and data.startswith(block, r.pos):
            names = self._names
            r.pos += len(block)
        else:
            start = r.pos
            r.string()  # frame_id
            names = r.string_seq()
            self._block = data[start : r.pos]
            self._names = names
        position = r.f64_seq()
        velocity = r.f64_seq()
        effort = r.f64_seq()
        for values in (position, velocity, effort):
            if len(values) not in (0, len(names)):
                raise CdrDecodeError("a JointState field does not match its names")
        return JointState(stamp, names, position, velocity, effort)


__all__ = ["CdrDecodeError", "CdrReader", "JointState", "JointStateDecoder"]
