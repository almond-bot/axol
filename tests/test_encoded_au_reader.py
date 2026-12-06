from __future__ import annotations

import types
import unittest
from collections.abc import Iterable
from unittest.mock import patch

from almond_axol.video.shm_frames import EncodedAuReader

_IDR = b"\x00\x00\x00\x01\x65\x88"
_P_FRAME = b"\x00\x00\x00\x01\x41\x9a"


class _FakeBuffer:
    def __init__(self, au: bytes, pts: int, *, discont: bool = False) -> None:
        self._au = au
        self.pts = pts
        self._discont = discont

    def has_flags(self, _flags: int) -> bool:
        return self._discont

    def map(self, _flags: int) -> tuple[bool, types.SimpleNamespace]:
        return True, types.SimpleNamespace(data=self._au)

    def unmap(self, _mapinfo: types.SimpleNamespace) -> None:
        pass


class _FakeSample:
    def __init__(self, buffer: _FakeBuffer) -> None:
        self._buffer = buffer

    def get_buffer(self) -> _FakeBuffer:
        return self._buffer


class _FakePipeline:
    def get_bus(self) -> None:
        return None


class _FakeGst:
    SECOND = 1_000_000_000
    CLOCK_TIME_NONE = -1
    BufferFlags = types.SimpleNamespace(DISCONT=1)
    MapFlags = types.SimpleNamespace(READ=1)
    MessageType = types.SimpleNamespace(ERROR=1, EOS=2)

    def parse_launch(self, _pipeline: str) -> _FakePipeline:
        return _FakePipeline()


class _FakeSink:
    def __init__(self, reader: EncodedAuReader, buffers: Iterable[_FakeBuffer]) -> None:
        self._reader = reader
        self._samples = iter(_FakeSample(buffer) for buffer in buffers)

    def emit(self, _signal: str, _timeout: int) -> _FakeSample | None:
        sample = next(self._samples, None)
        if sample is None:
            self._reader._stop.set()
        return sample


def _reader(keyframe_interval: int | None = None) -> EncodedAuReader:
    gst = _FakeGst()
    with patch("almond_axol.video.gst_zed._require_gst", return_value=(gst, None)):
        return EncodedAuReader(
            "/tmp/test-encoded-au.sock",
            width=960,
            height=600,
            fps=60,
            name="test-camera",
            pts_perf_offset_s=0.0,
            keyframe_interval=keyframe_interval,
        )


def _pull(reader: EncodedAuReader, buffers: Iterable[_FakeBuffer]) -> None:
    reader._stop.clear()
    reader._sink = _FakeSink(reader, buffers)
    reader._pull_loop()


class EncodedAuReaderDiscontinuityTest(unittest.TestCase):
    def test_startup_discontinuities_are_validated_and_drained(self) -> None:
        reader = _reader()

        _pull(
            reader,
            [
                _FakeBuffer(_IDR, 1_000_000_000),
                _FakeBuffer(_IDR, 1_016_000_000, discont=True),
                _FakeBuffer(_IDR, 1_032_000_000, discont=True),
            ],
        )

        self.assertTrue(reader._first_sample.is_set())
        self.assertEqual(reader._latest_capture_perf, 1.032)
        self.assertEqual(reader.pending, 0)
        self.assertEqual(reader._delivered, 0)
        self.assertFalse(reader._seen_first_au)
        self.assertIsNone(reader._error)

    def test_episode_discontinuity_after_first_idr_is_counted_not_fatal(self) -> None:
        """An upstream drop costs the lost exposure, not the episode.

        The DISCONT-flagged AU itself is intact (all-intra) and is delivered;
        the capture loop sees the PTS gap in front of it and repeats the prior
        IDR. The reader only counts the loss so the end-of-take quality summary
        can attribute the hole to the transport.
        """
        reader = _reader()
        reader._flush_requested.set()
        reader._complete_flush()

        _pull(
            reader,
            [
                _FakeBuffer(_IDR, 1_016_000_000, discont=True),
                _FakeBuffer(_IDR, 1_032_000_000),
            ],
        )

        self.assertEqual(reader.pending, 2)
        self.assertEqual(reader._delivered, 2)
        self.assertIsNone(reader._error)
        self.assertEqual(reader.lost_exposures, 0)

        _pull(
            reader,
            [_FakeBuffer(_IDR, 1_064_000_000, discont=True)],
        )

        self.assertEqual(reader.pending, 3)
        self.assertEqual(reader._delivered, 3)
        self.assertIsNone(reader._error)
        self.assertEqual(reader.lost_exposures, 1)
        # The AU after the drop is still delivered, with its own exposure PTS,
        # so the capture loop can measure the hole in front of it.
        reader.read_next_au(timeout_ms=0)
        reader.read_next_au(timeout_ms=0)
        _au, capture_ts, _recv = reader.read_next_au(timeout_ms=0)
        self.assertAlmostEqual(capture_ts, 1.064)

        reader.reset_lost_exposures()
        self.assertEqual(reader.lost_exposures, 0)

    def test_lost_timestamp_mid_episode_drops_that_au_only(self) -> None:
        reader = _reader()
        reader._flush_requested.set()
        reader._complete_flush()

        _pull(
            reader,
            [
                _FakeBuffer(_IDR, 1_016_000_000),
                _FakeBuffer(_IDR, 0),  # gdpdepay normalized a lost PTS to 0
                _FakeBuffer(_IDR, 1_048_000_000),
            ],
        )

        self.assertEqual(reader.pending, 2)
        self.assertIsNone(reader._error)
        self.assertEqual(reader.lost_exposures, 1)

    def test_predictive_frame_violates_all_intra_contract(self) -> None:
        reader = _reader()

        _pull(reader, [_FakeBuffer(_P_FRAME, 1_000_000_000)])

        self.assertFalse(reader._first_sample.is_set())
        self.assertEqual(reader.pending, 0)
        self.assertIn("configured all-intra", reader._permanent_error or "")

    def test_invalid_startup_timestamp_remains_fatal(self) -> None:
        reader = _reader()

        _pull(reader, [_FakeBuffer(_IDR, _FakeGst.CLOCK_TIME_NONE)])

        self.assertFalse(reader._first_sample.is_set())
        self.assertEqual(reader.pending, 0)
        self.assertIn("has no PTS", reader._permanent_error or "")


if __name__ == "__main__":
    unittest.main()


class EncodedAuReaderKeyframeIntervalTest(unittest.TestCase):
    """An MCAP take with a longer keyframe interval: predictive frames pass,
    and after a lost frame the reader resumes at the next keyframe."""

    def _armed(self) -> EncodedAuReader:
        reader = _reader(keyframe_interval=4)
        reader._flush_requested.set()
        reader._complete_flush()
        return reader

    def _pts(self, i: int) -> int:
        return 1_000_000_000 + i * 16_666_667

    def test_all_intra_is_the_default(self) -> None:
        self.assertTrue(_reader().frames_are_independent)
        self.assertFalse(_reader(keyframe_interval=4).frames_are_independent)

    def test_the_episode_starts_on_a_keyframe_and_keeps_predictive_frames(
        self,
    ) -> None:
        reader = self._armed()
        frames = [_P_FRAME, _P_FRAME, _IDR, _P_FRAME, _P_FRAME, _P_FRAME, _IDR]
        _pull(reader, [_FakeBuffer(au, self._pts(i)) for i, au in enumerate(frames)])

        self.assertIsNone(reader._error)
        self.assertEqual([au for au, *_ in reader.drain_aus()], frames[2:])

    def test_a_lost_frame_skips_to_the_next_keyframe(self) -> None:
        reader = self._armed()
        buffers = [
            _FakeBuffer(_IDR, self._pts(0)),
            _FakeBuffer(_P_FRAME, self._pts(1)),
            # Frame 2 was dropped upstream: frame 3 decodes against it.
            _FakeBuffer(_P_FRAME, self._pts(3), discont=True),
            _FakeBuffer(_IDR, self._pts(4)),
            _FakeBuffer(_P_FRAME, self._pts(5)),
        ]
        _pull(reader, buffers)

        self.assertIsNone(reader._error)
        self.assertEqual(reader.lost_exposures, 1)
        delivered = [round(t, 3) for _, t, _ in reader.drain_aus()]
        expected = [round(self._pts(i) / 1e9, 3) for i in (0, 1, 4, 5)]
        self.assertEqual(delivered, expected)

    def test_a_lost_timestamp_also_skips_to_the_next_keyframe(self) -> None:
        reader = self._armed()
        buffers = [
            _FakeBuffer(_IDR, self._pts(0)),
            _FakeBuffer(_P_FRAME, 0),  # timestamp lost
            _FakeBuffer(_P_FRAME, self._pts(2)),
            _FakeBuffer(_IDR, self._pts(4)),
        ]
        _pull(reader, buffers)

        self.assertEqual(reader.lost_exposures, 1)
        self.assertEqual(len(reader.drain_aus()), 2)

    def test_a_drop_that_lands_on_a_keyframe_loses_nothing_more(self) -> None:
        reader = self._armed()
        buffers = [
            _FakeBuffer(_IDR, self._pts(0)),
            _FakeBuffer(_IDR, self._pts(4), discont=True),
            _FakeBuffer(_P_FRAME, self._pts(5)),
        ]
        _pull(reader, buffers)

        self.assertEqual(reader.lost_exposures, 1)
        self.assertEqual(len(reader.drain_aus()), 3)

    def test_the_all_intra_contract_still_rejects_a_predictive_frame(self) -> None:
        reader = _reader()
        reader._flush_requested.set()
        reader._complete_flush()
        _pull(
            reader,
            [_FakeBuffer(_IDR, self._pts(0)), _FakeBuffer(_P_FRAME, self._pts(1))],
        )

        self.assertIn("predictive", reader._error or "")
