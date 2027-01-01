"""The Jetson H.264 encoder behind aiortc, without a Jetson.

aiortc calls :class:`JetsonH264Encoder` by its own internal encoder interface,
which changes between releases. Only a Jetson installs it, so these tests put
a software encoder in place of the GStreamer pipeline and stream through the
real :class:`WebRTCManager` to an aiortc viewer.
"""

from __future__ import annotations

import asyncio
import inspect
import queue
import threading
import time
from fractions import Fraction
from typing import Any

import aiortc.codecs
import aiortc.rtcrtpsender
import av
import numpy as np
import pytest
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.codecs.base import Encoder, EncoderConfig
from aiortc.codecs.h264 import H264Encoder

from almond_axol.video import hw_video
from almond_axol.video.video import WebRTCManager

_W, _H = 320, 240
_BLUE = (200, 30, 30)  # BGR
_RED = (30, 30, 200)
_CONFIG = EncoderConfig(max_payload_size=1150)


def _image(colour: tuple[int, int, int]) -> np.ndarray:
    image = np.full((_H, _W, 4), 255, np.uint8)
    image[..., :3] = colour
    return image


def _frame(pts: int = 0) -> av.VideoFrame:
    frame = av.VideoFrame.from_ndarray(_image(_BLUE), format="bgra")
    frame.pts, frame.time_base = pts, Fraction(1, 90_000)
    return frame


class _SoftwareH264:
    def __init__(self, width: int, height: int) -> None:
        codec = av.CodecContext.create("libx264", "w")
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        codec.time_base, codec.framerate = Fraction(1, 30), Fraction(30, 1)
        codec.options = {"tune": "zerolatency", "preset": "ultrafast", "g": "10"}
        self._codec = codec
        self._count = 0

    def access_unit(self, bgra: np.ndarray) -> list[bytes]:
        frame = av.VideoFrame.from_ndarray(bgra, format="bgra")
        frame = frame.reformat(format="yuv420p")
        frame.pts, frame.time_base = self._count, Fraction(1, 30)
        self._count += 1
        data = b"".join(bytes(p) for p in self._codec.encode(frame))
        return [bytes(nal) for nal in H264Encoder._split_bitstream(data)]


class _FakePipeline:
    """Stands in for ``_GstH264Pipeline``."""

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height, self.alive = width, height, True
        self.frames_written = 0
        self._units: list[list[bytes]] = []
        self._encoder = _SoftwareH264(width, height)

    def write_frame(self, bgra: np.ndarray) -> None:
        self.frames_written += 1
        self._units.append(self._encoder.access_unit(np.ascontiguousarray(bgra)))

    def pop_au(self, timeout: float = 0.0) -> list[bytes] | None:
        return self._units.pop(0) if self._units else None

    def close(self) -> None:
        self.alive = False


class _RawCamera:
    width, height = _W, _H

    def wait_next(self, after_ts: float | None, timeout_ms: float) -> Any:
        return _image(_BLUE), time.perf_counter()


class _PrecodedCamera:
    width, height, alive = _W, _H, True
    stream_bitrate = 0

    def __init__(self) -> None:
        self._queues: list[queue.Queue[list[bytes]]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def subscribe(self) -> queue.Queue[list[bytes]]:
        units: queue.Queue[list[bytes]] = queue.Queue()
        self._queues.append(units)
        return units

    def unsubscribe(self, units: queue.Queue[list[bytes]]) -> None:
        if units in self._queues:
            self._queues.remove(units)

    def _run(self) -> None:
        encoder = _SoftwareH264(_W, _H)
        while not self._stop.wait(1 / 30):
            unit = encoder.access_unit(_image(_RED))
            for units in list(self._queues):
                units.put(unit)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


@pytest.fixture
def jetson(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host where the hardware encoder is available; aiortc is restored after."""
    monkeypatch.setattr(hw_video, "hw_h264_available", lambda: True)
    monkeypatch.setattr(hw_video, "_GstH264Pipeline", _FakePipeline)
    monkeypatch.setattr(hw_video, "_installed", False)
    for module in (aiortc.codecs, aiortc.rtcrtpsender):
        monkeypatch.setattr(module, "get_encoder", module.get_encoder)


def test_the_encoder_matches_the_interface_aiortc_calls() -> None:
    for name in Encoder.__abstractmethods__:
        ours = inspect.signature(getattr(hw_video.JetsonH264Encoder, name))
        theirs = inspect.signature(getattr(Encoder, name))
        assert [(p.name, p.kind) for p in ours.parameters.values()] == [
            (p.name, p.kind) for p in theirs.parameters.values()
        ], name


def test_payloads_fit_the_size_aiortc_asks_for(jetson: None) -> None:
    encoder = hw_video.JetsonH264Encoder()
    payloads, _ = encoder.encode(
        _frame(), config=EncoderConfig(max_payload_size=200), force_keyframe=True
    )
    assert payloads and max(map(len, payloads)) <= 200


def test_a_dead_pipeline_falls_back_to_software(
    jetson: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = hw_video.JetsonH264Encoder()
    assert encoder.encode(_frame(), config=_CONFIG)[0]
    assert encoder._pipeline is not None
    encoder._pipeline.alive = False
    for pts in (3000, 6000):
        assert encoder.encode(_frame(pts), config=_CONFIG)[0]
    assert encoder._fallback is not None


def test_reset_starts_a_new_pipeline(jetson: None) -> None:
    encoder = hw_video.JetsonH264Encoder()
    encoder.encode(_frame(), config=_CONFIG)
    first = encoder._pipeline
    encoder.reset()
    assert first is not None and not first.alive
    assert encoder.encode(_frame(3000), config=_CONFIG)[0]
    assert encoder._pipeline is not first


def test_both_kinds_of_camera_reach_a_viewer(jetson: None) -> None:
    async def stream(precoded: _PrecodedCamera) -> dict[str, list[int]]:
        manager = WebRTCManager({"raw": _RawCamera(), "precoded": precoded})
        viewer = RTCPeerConnection()
        seen: dict[str, list[int]] = {}
        both = asyncio.Event()
        readers: list[asyncio.Task[None]] = []

        async def read(mid: str, track: Any) -> None:
            for _ in range(5):
                frame = await track.recv()
            seen[mid] = frame.to_ndarray(format="bgr24")[_H // 2, _W // 2].tolist()
            if len(seen) == 2:
                both.set()

        try:
            sdp, names = await manager.create_offer(1)
            await viewer.setRemoteDescription(RTCSessionDescription(sdp, "offer"))
            for transceiver in viewer.getTransceivers():
                readers.append(
                    asyncio.create_task(
                        read(transceiver.mid, transceiver.receiver.track)
                    )
                )
            await viewer.setLocalDescription(await viewer.createAnswer())
            await manager.set_answer(1, viewer.localDescription.sdp)
            async with asyncio.timeout(30):
                await both.wait()
            return {names[mid]: colour for mid, colour in seen.items()}
        finally:
            for task in readers:
                task.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            await viewer.close()
            await manager.close_all()

    precoded = _PrecodedCamera()
    try:
        colours = asyncio.run(stream(precoded))
    finally:
        precoded.close()
    assert colours["raw"] == pytest.approx(_BLUE, abs=12)
    assert colours["precoded"] == pytest.approx(_RED, abs=12)
