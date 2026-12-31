"""Reading a calibration recording: the indexed, parallel reader returns what
reading the file through in one process does."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from almond_axol.camera_calibration import recording as rec
from almond_axol.camera_calibration.board import Board, BoardConfig
from almond_axol.camera_calibration.recording import Phase, phases_json, read
from almond_axol.recording.mcap import messages, writer

FPS = 10
WIDTH, HEIGHT = 640, 480
T0 = 1_700_000_000_000_000_000
HEAD_END = 3.0
TABLE_END = 6.2
ARM = {side: [f"{side}_j{n}" for n in range(1, 8)] for side in ("left", "right")}
NAMES = [*ARM["left"], *ARM["right"], "left_gripper", "right_gripper"]
# Spans (s) the left arm holds still in the table phase.
STILL = [(3.6, 4.4), (5.0, 5.8)]
# Spans (s) the board holds still in front of the head camera.
HELD = [(0.0, 0.7), (1.1, 1.9), (2.3, 3.0)]


def _ns(t: float) -> int:
    return T0 + int(round(t * 1e9))


def _arm_speed(t: float) -> float:
    if t < HEAD_END or any(a <= t <= b for a, b in STILL):
        return 0.0
    return 0.5


_GRID = np.arange(0.0, TABLE_END + 0.01, 0.001)
_ANGLE = np.cumsum([_arm_speed(s) for s in _GRID]) * 0.001


def _arm_q(t: float) -> np.ndarray:
    angle = float(np.interp(t, _GRID, _ANGLE))
    base = np.linspace(-0.5, 0.5, len(NAMES))
    out = base + np.sin(np.arange(len(NAMES)) + 1.0) * 0.1
    out[:7] += angle
    return out


def _board_offset(camera: str, t: float) -> tuple[float, float, float]:
    """The board's shift (px) and turn (deg) in ``camera``'s image."""
    if camera.startswith("head"):
        held = [i for i, (a, b) in enumerate(HELD) if a <= t <= b]
        if held:
            dx, dy, turn = (-40.0 + 40 * held[0], -20.0 + 15 * held[0], 4.0 * held[0])
        else:
            dx, dy, turn = (40.0 * t - 60, 20 * np.sin(4 * t), 10 * np.sin(3 * t))
        if camera == "head_right":
            dx -= 25.0
        return dx, dy, turn
    still = [i for i, (a, b) in enumerate(STILL) if a <= t <= b]
    if still:
        return (-30.0 + 50 * still[0], 10.0 * still[0], -3.0 + 6 * still[0])
    return (60 * np.sin(2 * t), 30 * np.cos(2 * t), 8 * np.sin(t))


def _image(board_image: np.ndarray, dx: float, dy: float, turn: float) -> np.ndarray:
    import cv2

    h, w = board_image.shape
    canvas = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    y0, x0 = (HEIGHT - h) // 2, (WIDTH - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = board_image
    m = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), turn, 1.0)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(canvas, m, (WIDTH, HEIGHT), borderValue=255)


def _encode(image: np.ndarray) -> bytes:
    """One all-intra H.264 access unit (Annex B, with its parameter sets)."""
    import av

    ctx = av.CodecContext.create("libx264", "w")
    ctx.options = {
        "preset": "ultrafast",
        "crf": "18",
        "x264-params": "keyint=1:min-keyint=1:scenecut=0:bframes=0:repeat-headers=1",
    }
    ctx.width, ctx.height, ctx.pix_fmt = WIDTH, HEIGHT, "yuv420p"
    from fractions import Fraction

    ctx.time_base = Fraction(1, FPS)
    frame = av.VideoFrame.from_ndarray(image, format="gray").reformat(format="yuv420p")
    packets = ctx.encode(frame) + ctx.encode(None)
    return b"".join(bytes(p) for p in packets)


def write_recording(path: Path, board: Board) -> Path:
    """A small calibration recording: a head phase, then a table phase with
    the left arm, in many small chunks, video written late like the
    recorder's."""
    board_image = board.image(px_per_square=45, margin_squares=0.3)
    cameras = ["head_left", "head_right", "left_wrist"]
    with patch.object(writer, "_CHUNK_SIZE", 96 * 1024):
        out = writer.EpisodeFile(path, clock_offset_ns=0)
        phases = [
            Phase("head", _ns(0.0), _ns(HEAD_END)),
            Phase("table", _ns(HEAD_END), _ns(TABLE_END), placement=1, arm="left"),
        ]
        out.metadata(
            "episode",
            {"uuid": "test-recording", "calibration_phases": phases_json(phases)},
        )
        k = [500.0, 0.0, WIDTH / 2, 0.0, 500.0, HEIGHT / 2, 0.0, 0.0, 1.0]
        p = [500.0, 0.0, WIDTH / 2, 0.0, 0.0, 500.0, HEIGHT / 2, 0.0, 0.0, 0.0, 1, 0]
        eye = (0.0, 0.0, 0.0, 1.0)
        out.write(
            "/tf_static",
            "tf2_msgs/TFMessage",
            messages.tf_message(
                [
                    (T0, "head_link", "head_camera_left_optical", (0, 0.03, 0), eye),
                    (T0, "head_link", "head_camera_right_optical", (0, -0.03, 0), eye),
                ]
            ),
            T0,
        )
        frames = [
            (_ns(n / FPS), n / FPS, camera)
            for n in range(int(TABLE_END * FPS) + 1)
            for camera in cameras
        ]
        lag = int(0.05e9)
        for tick in range(int(TABLE_END * 100) + 1):
            t = tick / 100
            stamp = _ns(t)
            if tick % 100 == 0:
                for camera in cameras:
                    prefix = rec.CAMERAS[camera]
                    out.write(
                        f"{prefix}/camera_info",
                        "sensor_msgs/CameraInfo",
                        messages.camera_info(
                            stamp,
                            camera,
                            width=WIDTH,
                            height=HEIGHT,
                            distortion_model="plumb_bob",
                            d=[0.01 * tick / 100, 0.0, 0.0, 0.0, 0.0],
                            k=k,
                            r=[1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0],
                            p=p,
                        ),
                        stamp,
                    )
            q = _arm_q(t)
            out.write(
                "/joint_states",
                "sensor_msgs/JointState",
                messages.joint_state(stamp, NAMES, q, np.zeros(len(q)), ()),
                stamp,
            )
            while frames and frames[0][0] + lag <= stamp:
                frame_stamp, ft, camera = frames.pop(0)
                au = _encode(_image(board_image, *_board_offset(camera, ft)))
                out.write(
                    f"{rec.CAMERAS[camera]}/video",
                    "foxglove_msgs/CompressedVideo",
                    messages.compressed_video(frame_stamp, camera, au, "h264"),
                    frame_stamp,
                )
        return out.finish()


def _reference(path: Path, board: Board):
    """The file read through in one process with the generic decoder: the
    reader as it was before the index, the workers and the fast paths."""
    with (
        patch.object(rec._Index, "open", return_value=None),
        patch.object(rec._JointStates, "_parse", return_value=None),
        patch.object(rec, "_video_parts", return_value=None),
    ):
        return read(path, board, arm_joints=ARM, workers=0)


class RecordingReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.board = Board(BoardConfig(size="8 x 6 squares, 30 mm"))
        cls.path = write_recording(Path(cls._tmp.name) / "episode.mcap", cls.board)
        cls.reference = _reference(cls.path, cls.board)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def assert_same(self, a: rec.Recording, b: rec.Recording) -> None:
        self.assertEqual(a.path, b.path)
        self.assertEqual(a.recording_id, b.recording_id)
        self.assertEqual(a.sha256, b.sha256)
        self.assertEqual(a.metadata, b.metadata)
        self.assertEqual(a.phases, b.phases)
        self.assertEqual(a.intrinsics, b.intrinsics)
        self.assertEqual(list(a.intrinsics), list(b.intrinsics))
        self.assertEqual(list(a.lenses), list(b.lenses))
        for key, lens in a.lenses.items():
            other = b.lenses[key]
            self.assertEqual((lens.width, lens.height), (other.width, other.height))
            self.assertEqual(lens.fisheye, other.fisheye)
            np.testing.assert_array_equal(lens.k, other.k)
            np.testing.assert_array_equal(lens.d, other.d)
        np.testing.assert_array_equal(a.stereo, b.stereo)
        self.assertEqual(a.corners, b.corners)
        self.assertEqual(list(a.frames), list(b.frames))
        for key, frames in a.frames.items():
            others = b.frames[key]
            self.assertEqual(len(frames), len(others), key)
            for f, g in zip(frames, others, strict=True):
                self.assertEqual(
                    (f.camera, f.stamp_ns, f.phase, f.placement, f.joints),
                    (g.camera, g.stamp_ns, g.phase, g.placement, g.joints),
                )
                np.testing.assert_array_equal(f.detection.ids, g.detection.ids)
                np.testing.assert_array_equal(f.detection.pixels, g.detection.pixels)
                self.assertEqual(f.detection.markers, g.detection.markers)

    def test_the_fixture_has_every_kind_of_view(self) -> None:
        ref = self.reference
        self.assertEqual(ref.sha256, hashlib.sha256(self.path.read_bytes()).hexdigest())
        phases = {(f.camera, f.phase) for fs in ref.frames.values() for f in fs}
        self.assertIn(("head_left", "head"), phases)
        self.assertIn(("head_right", "head"), phases)
        self.assertIn(("left_wrist", "table"), phases)
        self.assertGreater(len(ref.corners), 0)
        self.assertIsNotNone(ref.stereo)
        self.assertEqual(set(ref.lenses), {"head_left", "head_right", "left_wrist"})

    def test_the_motorized_heads_angles_ride_with_the_arms(self) -> None:
        """They are read the same through the index and without it."""
        real = messages.joint_state

        with tempfile.TemporaryDirectory() as tmp:
            write = writer.EpisodeFile.write

            def both(file, topic, schema, data, stamp) -> None:
                write(file, topic, schema, data, stamp)
                if topic == "/joint_states":
                    t = (stamp - _ns(0.0)) / 1e9
                    names = ["head_pan_0", "head_tilt_0"]
                    head = real(stamp, names, [0.01 * t, -0.8])
                    write(file, rec.HEAD_STATES, schema, head, stamp)

            with patch.object(writer.EpisodeFile, "write", both):
                path = write_recording(Path(tmp) / "head.mcap", self.board)
            out = read(path, self.board, arm_joints=ARM, workers=0)
            self.assert_same(out, _reference(path, self.board))
        frames = [f for fs in out.frames.values() for f in fs]
        self.assertTrue(frames)
        for frame in frames:
            t = (frame.stamp_ns - _ns(0.0)) / 1e9
            self.assertAlmostEqual(frame.joints["head_pan_0"], 0.01 * t, places=6)
            self.assertAlmostEqual(frame.joints["head_tilt_0"], -0.8)

    def test_in_process(self) -> None:
        self.assert_same(
            read(self.path, self.board, arm_joints=ARM, workers=0), self.reference
        )

    def test_with_workers(self) -> None:
        messages_seen: list[str] = []
        out = read(
            self.path,
            self.board,
            arm_joints=ARM,
            workers=2,
            progress=messages_seen.append,
        )
        self.assert_same(out, self.reference)
        self.assertTrue(any("usable views" in m for m in messages_seen))

    def test_reading_through_with_workers(self) -> None:
        with patch.object(rec._Index, "open", return_value=None):
            out = read(self.path, self.board, arm_joints=ARM, workers=2)
        self.assert_same(out, self.reference)

    def test_the_index_finds_every_message(self) -> None:
        topics = [
            "/joint_states",
            "/tf_static",
            *(f"{p}/video" for p in rec.CAMERAS.values()),
            *(f"{p}/camera_info" for p in rec.CAMERAS.values()),
        ]
        index = rec._Index.open(self.path, topics)
        self.assertIsNotNone(index)
        assert index is not None
        try:
            through: dict[str, list[tuple[int, bytes]]] = {}
            for topic, message, _decoder in rec._messages(self.path, topics):
                through.setdefault(topic, []).append((message.log_time, message.data))
            for topic in topics:
                found = [(t, data) for t, data, _d in index.messages(topic)]
                self.assertEqual(found, through.get(topic, []), topic)
                np.testing.assert_array_equal(
                    index.times(topic), [t for t, _ in through.get(topic, [])]
                )
        finally:
            index.close()

    def test_joint_states_match_the_decoder(self) -> None:
        fast = rec._JointStates()
        slow = rec._JointStates()
        count = 0
        with patch.object(slow, "_parse", return_value=None):
            for _topic, message, decoder in rec._messages(self.path, ["/joint_states"]):
                fast.add(message.log_time, message.data, decoder)
                slow.add(message.log_time, message.data, decoder)
                self.assertIsNotNone(fast._parse(message.data))
                count += 1
        self.assertGreater(count, 100)
        self.assertEqual(fast.names, NAMES)
        self.assertEqual(fast.names, slow.names)
        self.assertEqual(fast.times, slow.times)
        a = np.asarray(fast.positions, dtype=np.float64)
        b = np.asarray(slow.positions, dtype=np.float64)
        np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))

    def test_joint_states_with_another_layout_use_the_decoder(self) -> None:
        stamp = T0
        data = messages.joint_state(stamp, ["a", "bb"], [1.0, 2.0])
        states = rec._JointStates()
        decoded = type("Msg", (), {"name": ["a", "bb"], "position": [1.0, 2.0]})
        # Big-endian CDR: not the recorder's layout.
        states.add(stamp, b"\x00\x00" + data[2:], lambda _data: decoded)
        states.add(stamp, data, None)
        self.assertEqual(states.names, ["a", "bb"])
        np.testing.assert_array_equal(np.asarray(states.positions), [[1, 2], [1, 2]])

    def test_video_parts_match_the_decoder(self) -> None:
        count = 0
        for _topic, message, decoder in rec._messages(
            self.path, [f"{p}/video" for p in rec.CAMERAS.values()]
        ):
            msg = decoder(message.data)
            self.assertEqual(
                rec._video_parts(message.data), (bytes(msg.data), str(msg.format))
            )
            count += 1
        self.assertGreater(count, 100)
        for frame_id in ("", "a", "abc", "abcd"):
            for size in range(5):
                data = messages.compressed_video(T0, frame_id, b"\x01" * size, "h265")
                self.assertEqual(rec._video_parts(data), (b"\x01" * size, "h265"))

    def test_a_file_without_an_index_is_read_through(self) -> None:
        from mcap.writer import Writer

        # The same messages, unchunked: no chunk indexes to seek with.
        plain = Path(self._tmp.name) / "plain.mcap"
        with open(plain, "wb") as f:
            w = Writer(f, use_chunking=False)
            w.start(profile="ros2", library="test")
            from mcap.reader import make_reader

            with open(self.path, "rb") as src:
                reader = make_reader(src)
                for meta in reader.iter_metadata():
                    w.add_metadata(meta.name, meta.metadata)
                schemas: dict[int, int] = {}
                channels: dict[int, int] = {}
                for schema, channel, message in reader.iter_messages(
                    log_time_order=False
                ):
                    if channel.id not in channels:
                        if schema.id not in schemas:
                            schemas[schema.id] = w.register_schema(
                                schema.name, schema.encoding, schema.data
                            )
                        channels[channel.id] = w.register_channel(
                            channel.topic,
                            channel.message_encoding,
                            schemas[schema.id],
                        )
                    w.add_message(
                        channels[channel.id],
                        message.log_time,
                        message.data,
                        message.publish_time,
                        message.sequence,
                    )
            w.finish()
        self.assertIsNone(rec._Index.open(plain, ["/joint_states"]))
        out = read(plain, self.board, arm_joints=ARM, workers=0)
        expected = self.reference
        self.assertEqual(out.corners, expected.corners)
        self.assertEqual(
            {k: len(v) for k, v in out.frames.items()},
            {k: len(v) for k, v in expected.frames.items()},
        )
        plain.unlink()


if __name__ == "__main__":
    unittest.main()
