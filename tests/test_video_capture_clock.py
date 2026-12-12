"""The camera video's RTP timestamps are the frames' exposure times.

A browser matches each live point cloud to the video frame of the same
exposure by the frame's RTP timestamp (``web/app/src/lib/cloud-video.ts``),
so a capture-timed track must send ``round(exposure * 90000) mod 2^32`` with
no random offset, end to end through aiortc.
"""

from __future__ import annotations

import asyncio
import queue
from fractions import Fraction

import av
import numpy as np
from aiortc import RTCPeerConnection, RTCRtpSender, rtcrtpreceiver

from almond_axol.video.gst_zed import _AU, _split_nals
from almond_axol.video.video import PrecodedVideoTrack, install_capture_clock


def _h264_aus(n: int) -> list[list[bytes]]:
    """``n`` small H.264 access units (an IDR first), as NAL lists."""
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height = 64, 48
    enc.pix_fmt = "yuv420p"
    enc.time_base = Fraction(1, 30)
    enc.options = {"tune": "zerolatency", "bframes": "0", "repeat-headers": "1"}
    out = []
    for i in range(n):
        img = np.full((48, 64, 3), (i * 7) % 255, np.uint8)
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        frame.pts = i
        for packet in enc.encode(frame):
            out.append(_split_nals(bytes(packet)))
    for packet in enc.encode(None):
        out.append(_split_nals(bytes(packet)))
    return out


class _Source:
    """A pre-encoded source whose access units carry exposure times."""

    def __init__(self, capture_times: bool) -> None:
        self.capture_times = capture_times
        self.q: queue.Queue[list[bytes]] = queue.Queue()

    @property
    def alive(self) -> bool:
        return True

    def subscribe(self) -> queue.Queue[list[bytes]]:
        return self.q

    def unsubscribe(self, q: queue.Queue[list[bytes]]) -> None:
        pass


async def _loopback(source: _Source, aus: list[list[bytes]]) -> list[int]:
    """Send ``aus`` from a PrecodedVideoTrack over a local peer connection;
    the RTP timestamps the receiver saw, one per frame."""
    install_capture_clock()
    seen: list[int] = []
    handle = rtcrtpreceiver.RTCRtpReceiver._handle_rtp_packet

    async def spy(self, packet, arrival_time_ms):  # type: ignore[no-untyped-def]
        if not seen or seen[-1] != packet.timestamp:
            seen.append(packet.timestamp)
        await handle(self, packet, arrival_time_ms)

    rtcrtpreceiver.RTCRtpReceiver._handle_rtp_packet = spy  # type: ignore[method-assign]
    pc1, pc2 = RTCPeerConnection(), RTCPeerConnection()
    try:
        track = PrecodedVideoTrack(source)
        pc1.addTrack(track)
        h264 = [
            c
            for c in RTCRtpSender.getCapabilities("video").codecs
            if c.mimeType.lower() == "video/h264"
        ]
        pc1.getTransceivers()[0].setCodecPreferences(h264)
        await pc1.setLocalDescription(await pc1.createOffer())
        await pc2.setRemoteDescription(pc1.localDescription)
        await pc2.setLocalDescription(await pc2.createAnswer())
        await pc1.setRemoteDescription(pc2.localDescription)
        for au in aus:
            source.q.put(au)
        for _ in range(100):
            if len(seen) >= len(aus):
                break
            await asyncio.sleep(0.05)
    finally:
        rtcrtpreceiver.RTCRtpReceiver._handle_rtp_packet = handle  # type: ignore[method-assign]
        await pc1.close()
        await pc2.close()
    return seen


def test_rtp_timestamps_are_the_exposure_times() -> None:
    # Exposure times late in a long uptime, so the 2^32 wrap is in play.
    t0 = 2**32 / 90000 * 3 + 1234.5
    caps = [t0 + i / 30 for i in range(6)]
    aus = [_AU(nals, cap) for nals, cap in zip(_h264_aus(6), caps, strict=False)]
    seen = asyncio.run(_loopback(_Source(True), aus))
    assert len(seen) == len(aus)
    want = [round(c * 90000) % 2**32 for c in caps]
    assert seen == want


def test_other_tracks_keep_a_random_offset() -> None:
    aus = [_AU(nals, 100.0 + i / 30) for i, nals in enumerate(_h264_aus(4))]
    seen = asyncio.run(_loopback(_Source(False), aus))
    assert len(seen) == len(aus)
    # Counted from the first frame (plus aiortc's random offset), not the
    # exposure times.
    assert seen[0] != round(100.0 * 90000) % 2**32


def test_a_frame_without_its_exposure_time_never_goes_back() -> None:
    track = PrecodedVideoTrack(_Source(True))
    a = track._frame_pts(_AU([b"\x65"], 5000.0))
    b = track._frame_pts(_AU([b"\x41"], 4999.0))
    c = track._frame_pts(_AU([b"\x41"], None))
    assert a == 5000 * 90000
    assert b == a + 1
    assert c > b
