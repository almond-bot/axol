"""Adaptive bitrate for the pre-encoded camera streams.

Each camera stream is encoded once on the Jetson and shared by every viewer
(the headset, the control panel). The encoders start at a fixed bitrate
(``hw_video._bitrate_for``). A browser receiving the streams estimates how
much its link carries and reports it back over RTCP as REMB: one number for
all the video on that connection. This module turns those reports into
encoder bitrates:

* :class:`ViewerBudget` holds one connection's budget. It starts unlimited
  and only drops when a report says the link carries less than we send
  (congestion), not merely less than the encoder's target: a still scene
  sends little, and the receiver's estimate follows what it receives, so
  treating a low estimate as a limit would ratchet a quiet camera down. When
  the reports rise again, the budget follows them up until it reaches the
  streams' full bitrate and the limit is lifted. The budget is split across
  the connection's cameras in proportion to their full bitrates.
* :class:`EncoderBitrate` holds one encoder's bitrate: the lowest share any
  viewer asks for, clamped between a floor and the full bitrate. Viewers
  share the encoder, so the slowest link sets the quality for everyone.

Viewers that never send REMB leave every stream at its full bitrate.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

_logger = logging.getLogger(__name__)

#: A report below this fraction of what the connection sends is congestion.
#: Congested receivers report about 0.85x their incoming rate; steady links
#: report at or above it. The margin covers RTP/SRTP overhead (a few percent
#: on top of the H.264 bytes we count) and measurement-window mismatch.
CONGESTED_FRACTION = 0.9

#: Changes smaller than this fraction of the current bitrate are not applied,
#: so a steady estimate doesn't retune the encoder on every report.
MIN_CHANGE_FRACTION = 0.05

#: Lowest bitrate an encoder is set to, as a fraction of its full bitrate.
FLOOR_FRACTION = 1 / 8

#: Absolute lowest bitrate (bits/s). Below this the picture is unusable.
MIN_BITRATE = 300_000


def floor_bitrate(full: int) -> int:
    """Lowest bitrate an encoder with full bitrate ``full`` is set to."""
    return min(full, max(MIN_BITRATE, int(full * FLOOR_FRACTION)))


class EncoderBitrate:
    """One shared encoder's bitrate: the lowest cap any viewer asks for."""

    def __init__(self, name: str, full: int, apply: Callable[[int], bool]) -> None:
        self.name = name
        self.full = int(full)
        self.current = self.full
        self._apply = apply
        self._caps: dict[Any, int] = {}
        self._broken = False

    def set_cap(self, viewer: Any, bitrate: int | None) -> None:
        """Set (or with None, lift) ``viewer``'s cap and retune if needed."""
        if bitrate is None:
            self._caps.pop(viewer, None)
        else:
            self._caps[viewer] = int(bitrate)
        self._update()

    def forget(self, viewer: Any) -> None:
        """Drop a viewer that disconnected."""
        self.set_cap(viewer, None)

    def _update(self) -> None:
        if self._broken:
            return
        want = min([self.full, *self._caps.values()])
        want = max(floor_bitrate(self.full), want)
        if want == self.current:
            return
        # Small steps are skipped, but a return to the full bitrate always
        # lands, so a lifted limit never leaves the stream a few percent down.
        if want != self.full and abs(want - self.current) < (
            MIN_CHANGE_FRACTION * self.current
        ):
            return
        if not self._apply(want):
            self._broken = True
            _logger.warning(
                "camera stream %s: the encoder can't change bitrate while "
                "running; it stays at %.1f Mbps",
                self.name,
                self.current / 1e6,
            )
            return
        _logger.info(
            "camera stream %s: bitrate %.1f -> %.1f Mbps%s",
            self.name,
            self.current / 1e6,
            want / 1e6,
            " (full)" if want == self.full else "",
        )
        self.current = want


class RateSource(Protocol):
    """What a viewer's track reports: bits/s it sent recently."""

    def send_bitrate(self) -> float: ...


@dataclass
class BudgetMember:
    """One camera track on a viewer's connection."""

    ssrc: int
    encoder: EncoderBitrate
    track: RateSource


class ViewerBudget:
    """One connection's bandwidth, from its REMB reports, split across cameras."""

    def __init__(self, viewer: Any, members: Sequence[BudgetMember]) -> None:
        self.viewer = viewer
        self.members = list(members)
        self.budget: int | None = None  # None: unlimited
        self._last_report: object | None = None

    def on_remb(
        self, bitrate: int, ssrcs: Sequence[int], report: object = None
    ) -> None:
        """Handle one REMB report of ``bitrate`` bits/s covering ``ssrcs``.

        aiortc hands the same parsed packet to every sender it lists, so pass
        it as ``report`` and repeats are ignored.
        """
        if report is not None:
            if report is self._last_report:
                return
            self._last_report = report
        covered = [m for m in self.members if m.ssrc in set(ssrcs)]
        if not covered:
            return
        full = sum(m.encoder.full for m in self.members)
        sending = sum(m.track.send_bitrate() for m in covered)
        congested = sending > 0 and bitrate < CONGESTED_FRACTION * sending
        if congested:
            self.budget = bitrate if self.budget is None else min(self.budget, bitrate)
        elif self.budget is not None:
            self.budget = max(self.budget, bitrate)
            if self.budget >= full:
                self.budget = None
        else:
            return
        for m in self.members:
            cap = (
                None
                if self.budget is None
                else int(self.budget * m.encoder.full / full)
            )
            m.encoder.set_cap(self.viewer, cap)

    def close(self) -> None:
        """Lift this viewer's caps (its connection closed)."""
        self.budget = None
        for m in self.members:
            m.encoder.forget(self.viewer)


class RateMeter:
    """Bits/s sent over the last ``window`` seconds."""

    def __init__(
        self, window: float = 2.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._window = window
        self._clock = clock
        self._samples: deque[tuple[float, int]] = deque()
        self._bytes = 0
        self._start: float | None = None

    def add(self, nbytes: int) -> None:
        now = self._clock()
        if self._start is None:
            self._start = now
        self._samples.append((now, nbytes))
        self._bytes += nbytes
        self._trim(now)

    def _trim(self, now: float) -> None:
        while self._samples and self._samples[0][0] < now - self._window:
            self._bytes -= self._samples.popleft()[1]

    def bitrate(self) -> float:
        if self._start is None:
            return 0.0
        now = self._clock()
        self._trim(now)
        span = min(self._window, max(now - self._start, 0.5))
        return 8.0 * self._bytes / span
