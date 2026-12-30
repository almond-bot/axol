"""Adaptive camera-stream bitrate: REMB reports retune the shared encoders."""

from __future__ import annotations

import asyncio
import queue
from types import SimpleNamespace

import pytest
from aiortc.rtp import RTCP_PSFB_APP, RtcpPsfbPacket, pack_remb_fci

from almond_axol.video import gst_zed, video
from almond_axol.video.bitrate import (
    BudgetMember,
    EncoderBitrate,
    RateMeter,
    ViewerBudget,
    floor_bitrate,
)

MBPS = 1_000_000


class Applied:
    """Records the bitrates an encoder was set to."""

    def __init__(self, ok: bool = True) -> None:
        self.calls: list[int] = []
        self.ok = ok

    def __call__(self, bitrate: int) -> bool:
        self.calls.append(bitrate)
        return self.ok


class Track:
    def __init__(self, rate: float) -> None:
        self.rate = rate

    def send_bitrate(self) -> float:
        return self.rate


def test_encoder_follows_the_slowest_viewer_and_returns_to_full() -> None:
    applied = Applied()
    enc = EncoderBitrate("left_arm", 4 * MBPS, applied)

    enc.set_cap("headset", 2 * MBPS)
    enc.set_cap("panel", 3 * MBPS)
    assert enc.current == 2 * MBPS

    enc.forget("headset")
    assert enc.current == 3 * MBPS
    enc.forget("panel")
    assert enc.current == 4 * MBPS
    assert applied.calls == [2 * MBPS, 3 * MBPS, 4 * MBPS]


def test_encoder_skips_small_steps_and_holds_the_floor() -> None:
    applied = Applied()
    enc = EncoderBitrate("overhead", 4 * MBPS, applied)

    enc.set_cap("v", int(3.9 * MBPS))  # under 5%: not worth a retune
    assert applied.calls == []

    enc.set_cap("v", 10_000)
    assert enc.current == floor_bitrate(4 * MBPS) == 500_000

    # A lifted limit always lands on the full bitrate, even from a step
    # that would otherwise be too small to apply.
    enc.set_cap("v", int(3.9 * MBPS))
    enc.set_cap("v", None)
    assert enc.current == 4 * MBPS


def test_encoder_that_refuses_is_left_alone() -> None:
    applied = Applied(ok=False)
    enc = EncoderBitrate("overhead", 4 * MBPS, applied)

    enc.set_cap("v", 1 * MBPS)
    enc.set_cap("v", 2 * MBPS)
    assert applied.calls == [1 * MBPS]
    assert enc.current == 4 * MBPS


def _budget(*rates: float, fulls: tuple[int, ...] = (4 * MBPS, 8 * MBPS)):
    encoders = [EncoderBitrate(f"cam{i}", f, Applied()) for i, f in enumerate(fulls)]
    members = [
        BudgetMember(ssrc=100 + i, encoder=e, track=Track(r))
        for i, (e, r) in enumerate(zip(encoders, rates))
    ]
    return ViewerBudget("headset", members), encoders, members


def test_a_low_report_on_a_quiet_link_is_not_a_limit() -> None:
    # A still scene sends little, and the receiver's estimate follows what
    # it receives. That must not ratchet the encoders down.
    budget, encoders, _ = _budget(0.5 * MBPS, 1.0 * MBPS)
    budget.on_remb(int(1.6 * MBPS), [100, 101])
    assert budget.budget is None
    assert [e.current for e in encoders] == [4 * MBPS, 8 * MBPS]


def test_congestion_splits_the_report_across_cameras_by_full_bitrate() -> None:
    budget, encoders, _ = _budget(4 * MBPS, 8 * MBPS)
    budget.on_remb(6 * MBPS, [100, 101])  # 6 < 0.9 * 12: congested
    assert budget.budget == 6 * MBPS
    assert [e.current for e in encoders] == [2 * MBPS, 4 * MBPS]


def test_budget_follows_reports_up_and_lifts_at_full() -> None:
    budget, encoders, members = _budget(4 * MBPS, 8 * MBPS)
    budget.on_remb(6 * MBPS, [100, 101])
    for m, e in zip(members, encoders):
        m.track.rate = e.current  # the encoders now send their caps

    budget.on_remb(9 * MBPS, [100, 101])
    assert budget.budget == 9 * MBPS
    assert [e.current for e in encoders] == [3 * MBPS, 6 * MBPS]

    # Still capped while the scene goes quiet: the budget never falls
    # without congestion.
    for m in members:
        m.track.rate = 0.2 * MBPS
    budget.on_remb(1 * MBPS, [100, 101])
    assert budget.budget == 9 * MBPS

    budget.on_remb(13 * MBPS, [100, 101])
    assert budget.budget is None
    assert [e.current for e in encoders] == [4 * MBPS, 8 * MBPS]


def test_repeated_report_is_handled_once_and_close_lifts_caps() -> None:
    budget, encoders, members = _budget(4 * MBPS, 8 * MBPS)
    report = object()
    budget.on_remb(6 * MBPS, [100, 101], report=report)
    members[0].track.rate = 0  # a second pass would see no congestion
    budget.on_remb(6 * MBPS, [100, 101], report=report)
    assert [e.current for e in encoders] == [2 * MBPS, 4 * MBPS]

    budget.close()
    assert [e.current for e in encoders] == [4 * MBPS, 8 * MBPS]


def test_report_for_other_streams_is_ignored() -> None:
    budget, encoders, _ = _budget(4 * MBPS, 8 * MBPS)
    budget.on_remb(1 * MBPS, [999])
    assert budget.budget is None


def test_rate_meter_counts_the_last_window() -> None:
    now = [0.0]
    meter = RateMeter(window=2.0, clock=lambda: now[0])
    assert meter.bitrate() == 0.0
    for _ in range(40):  # 1 s at 40 packets/s, 1000 bytes each
        meter.add(1000)
        now[0] += 0.025
    assert meter.bitrate() == pytest.approx(320_000, rel=0.05)
    now[0] += 5.0
    assert meter.bitrate() == 0.0


class _Encoder:
    def __init__(self, mutable: bool) -> None:
        self.flags = 0x400 if mutable else 0
        self.props: dict[str, int] = {}

    def find_property(self, name: str):
        return SimpleNamespace(flags=self.flags) if name == "bitrate" else None

    def set_property(self, name: str, value: int) -> None:
        self.props[name] = value


class _Pipeline:
    def __init__(self, elements: dict[str, _Encoder]) -> None:
        self.elements = elements

    def get_by_name(self, name: str):
        return self.elements.get(name)


@pytest.fixture
def fake_gst(monkeypatch: pytest.MonkeyPatch) -> None:
    gst = SimpleNamespace(PARAM_MUTABLE_PLAYING=0x400)
    monkeypatch.setattr(gst_zed, "_require_gst", lambda: (gst, None))


def test_gst_streams_name_their_encoder_and_retune_it(fake_gst) -> None:
    cam = gst_zed.ZedGstCamera(1, "SVGA", 60, want_encoded=True)
    assert cam.stream_bitrate == 4 * MBPS
    assert "name=venc " in cam._pipeline_str()
    assert f"bitrate={cam.stream_bitrate} " in cam._pipeline_str()
    assert cam.set_stream_bitrate(MBPS) is False  # not running yet

    enc = _Encoder(mutable=True)
    cam._pipeline = _Pipeline({"venc": enc})
    assert cam.set_stream_bitrate(MBPS) is True
    assert enc.props == {"bitrate": MBPS}

    cam._pipeline = _Pipeline({"venc": _Encoder(mutable=False)})
    assert cam.set_stream_bitrate(MBPS) is False

    stereo = gst_zed.ZedGstStereoCamera(
        2, "SVGA", 60, want_encoded=True, encoded_eyes=[], encoded_sbs=True
    )
    sbs = stereo.sbs_view
    assert sbs is not None and sbs.stream_bitrate == 2 * cam.stream_bitrate
    enc_s = _Encoder(mutable=True)
    stereo._pipeline = _Pipeline({"venc_s": enc_s})
    assert sbs.set_stream_bitrate(3 * MBPS) is True
    assert enc_s.props == {"bitrate": 3 * MBPS}
    assert "name=venc_s " in stereo._sbs_branch()

    eyes = gst_zed.ZedGstStereoCamera(2, "SVGA", 60, want_encoded=True, eyes="both")
    assert eyes.left_view is not None and eyes.left_view._stream_encoder == "venc_l"
    assert eyes.right_view is not None and eyes.right_view._stream_encoder == "venc_r"


class _Source:
    """A pre-encoded camera source with a tunable encoder."""

    alive = True

    def __init__(self, full: int) -> None:
        self.stream_bitrate = full
        self.applied: list[int] = []

    def subscribe(self) -> queue.Queue[list[bytes]]:
        return queue.Queue()

    def unsubscribe(self, q: queue.Queue[list[bytes]]) -> None:
        pass

    def set_stream_bitrate(self, bitrate: int) -> bool:
        self.applied.append(bitrate)
        return True


def test_manager_feeds_remb_to_the_shared_encoders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video, "install_hw_encoder", lambda: False)
    monkeypatch.setattr(video, "ice_servers", lambda: [])
    wrist, head = _Source(4 * MBPS), _Source(8 * MBPS)
    manager = video.WebRTCManager({"left_arm": wrist, "head_sbs": head})

    async def run() -> None:
        await manager.create_offer(1)
        await manager.create_offer(2)
        pc1 = manager._pcs[1]
        senders = [t.sender for t in pc1.getTransceivers()]
        for s in senders:
            s.track._sent.add(1_500_000)  # 12 Mbit in the first 0.5 s
        ssrcs = [s._ssrc for s in senders]
        packet = RtcpPsfbPacket(
            fmt=RTCP_PSFB_APP, ssrc=1, media_ssrc=0, fci=pack_remb_fci(3 * MBPS, ssrcs)
        )
        for s in senders:  # aiortc hands the report to every listed sender
            await s._handle_rtcp_packet(packet)
        assert wrist.applied == [1 * MBPS]
        assert head.applied == [2 * MBPS]

        await manager.close(1)
        assert wrist.applied[-1] == 4 * MBPS
        assert head.applied[-1] == 8 * MBPS
        await manager.close_all()

    asyncio.run(run())
