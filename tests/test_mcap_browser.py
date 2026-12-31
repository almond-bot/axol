"""Browsing MCAP episodes in the Datasets page (``recording.mcap.browser``).

The fixture writes small episodes with the recorder's own file writer and
message encoders: a few frames of libx264 video per camera, joint states and
commands, and the metadata records Collect data writes. Every test reads
them back through the dataset browser's API.
"""

from __future__ import annotations

import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from tests.safety_isolation import setUpModule, tearDownModule  # noqa: F401

av = pytest.importorskip("av")
pytest.importorskip("mcap")

from almond_axol.constants import urdf_arm_joint_names  # noqa: E402
from almond_axol.recording import dataset_browser, episode_data  # noqa: E402
from almond_axol.recording.dataset_browser import (  # noqa: E402
    DatasetBrowseError,
    dataset_format,
    rename_episode_task,
    resolve_dataset,
)
from almond_axol.recording.datasets import list_datasets  # noqa: E402
from almond_axol.recording.mcap import browser, messages, remux  # noqa: E402
from almond_axol.recording.mcap.decode import JointStateDecoder  # noqa: E402
from almond_axol.recording.mcap.writer import EpisodeFile  # noqa: E402

START_NS = 1_700_000_000_000_000_000
FPS = 10
JOINT_HZ = 60
CAMERAS = ("/head/left", "/wrist/left")
JOINT_NAMES = (
    *urdf_arm_joint_names(is_left=True),
    "left_gripper",
    *urdf_arm_joint_names(is_left=False),
    "right_gripper",
)


def _access_units(
    frames: int, *, keyint: int = 1, codec: str = "libx264"
) -> list[bytes]:
    """Tiny encoded frames; ``keyint`` 1 makes every one a keyframe."""
    ctx = av.CodecContext.create(codec, "w")
    params = (
        f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=0:repeat-headers=1"
    )
    if codec == "libx265":
        ctx.options = {
            "preset": "ultrafast",
            "x265-params": params + ":log-level=error",
        }
    else:
        ctx.options = {"preset": "ultrafast", "x264-params": params}
    ctx.width, ctx.height, ctx.pix_fmt = 32, 24, "yuv420p"
    ctx.time_base = Fraction(1, FPS)
    ctx.framerate = Fraction(FPS, 1)
    out: list[bytes] = []
    for i in range(frames):
        image = np.full((24, 32, 3), (i * 23) % 256, np.uint8)
        frame = av.VideoFrame.from_ndarray(image, format="rgb24").reformat(
            format="yuv420p"
        )
        frame.pts = i
        out.extend(bytes(p) for p in ctx.encode(frame))
    out.extend(bytes(p) for p in ctx.encode(None))
    return out


def write_episode(
    path: Path,
    *,
    index: int,
    task: str = "Pick the cube",
    duration_s: float = 1.0,
    cameras: tuple[str, ...] = CAMERAS,
    keyint: int = 1,
    codec: str = "h264",
    topic_names: dict[str, str] | None = None,
    joint_gap_at: float | None = None,
    start_ns: int = START_NS,
    outcome: str = "success",
) -> Path:
    """One episode in the recorder's layout: video, joints, commands, metadata.

    Joint states run at :data:`JOINT_HZ`; ``joint_gap_at`` (s) drops the two
    samples after that time. Commands run at half the rate, the left arm
    only for the first half of the episode.
    """
    file = EpisodeFile(path, clock_offset_ns=start_ns, topic_names=topic_names)
    file.write(
        "/tf_static",
        "tf2_msgs/TFMessage",
        messages.tf_message([(start_ns, "root", "head", (0, 0, 1), (0, 0, 0, 1))]),
        start_ns,
    )
    frames = int(round(duration_s * FPS))
    units = _access_units(
        frames, keyint=keyint, codec="libx265" if codec == "h265" else "libx264"
    )
    for camera in cameras:
        for i, au in enumerate(units):
            stamp = file.stamp(0.02 + i / FPS)
            file.write(
                f"{camera}/video",
                "foxglove_msgs/CompressedVideo",
                messages.compressed_video(stamp, "cam", au, codec),
                stamp,
            )
    n = len(JOINT_NAMES)
    samples = int(round(duration_s * JOINT_HZ))
    for i in range(samples):
        t = i / JOINT_HZ
        if joint_gap_at is not None and joint_gap_at < t <= joint_gap_at + 2 / JOINT_HZ:
            continue
        stamp = file.stamp(t)
        position = [0.1 * k + 0.5 * t for k in range(n)]
        file.write(
            "/joint_states",
            "sensor_msgs/JointState",
            messages.joint_state(stamp, JOINT_NAMES, position, [0.0] * n, [0.0] * n),
            stamp,
        )
        if i % 2 == 0:
            names = JOINT_NAMES[:8] if t < duration_s / 2 else JOINT_NAMES
            file.write(
                "/joint_command",
                "sensor_msgs/JointState",
                messages.joint_state(stamp, names, [1.0 + t] * len(names)),
                stamp,
            )
    recording = {
        "video_codec": codec,
        "keyframe_interval": keyint,
        "joint_rate_hz": JOINT_HZ,
        "topic_names": ", ".join(
            f"{k}={v}" for k, v in sorted((topic_names or {}).items())
        ),
    }
    for camera in cameras:
        key = camera.strip("/").replace("/", "_")
        recording.update(
            {
                f"{key}.fps": FPS,
                f"{key}.width": 32,
                f"{key}.height": 24,
                f"{key}.frames": frames,
            }
        )
    file.metadata(
        "episode",
        {
            "index": index,
            "uuid": f"uuid-{index}",
            "task": task,
            "operator": "sam",
            "outcome": outcome,
            "start_time": "2024-05-01T10:00:00.000+00:00",
            "duration_s": f"{duration_s:.3f}",
        },
    )
    file.metadata("robot", {"serial": "AX-1", "software_version": "0.3.0"})
    file.metadata("recording", recording)
    file.metadata("custom", {"site": "lab-2"})
    return file.finish()


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    root = tmp_path / "org" / "takes"
    root.mkdir(parents=True)
    write_episode(root / "episode_000000.mcap", index=0, task="Pick the cube")
    write_episode(
        root / "episode_000001.mcap",
        index=1,
        task="Place the cube",
        duration_s=0.5,
        outcome="failure",
        start_ns=START_NS + 60 * 10**9,
    )
    # A take still being written, and one cut short by a crash: listed as
    # unreadable, never fatal.
    (root / "episode_000002.mcap.partial").write_bytes(b"\x89MCAP0\r\n" + b"\0" * 64)
    whole = (root / "episode_000000.mcap").read_bytes()
    (root / "episode_000003.mcap").write_bytes(whole[: len(whole) // 2])
    (root / "episode_000004.mcap").write_bytes(b"not an mcap file at all")
    return root


# -- decoding -------------------------------------------------------------------


def test_joint_state_decoder_round_trips_the_encoder() -> None:
    decoder = JointStateDecoder()
    names = ["left_s1_0", "left_gripper", "right_w2_0"]
    for k in range(3):
        data = messages.joint_state(
            START_NS + k, names, [1.5 + k, 0.25, -2.0], [0.1, 0.2, 0.3], [9.0, 8.0, 7.0]
        )
        state = decoder.decode(data)
        assert state.stamp_ns == START_NS + k
        assert state.names == names
        assert state.position.tolist() == [1.5 + k, 0.25, -2.0]
        assert state.velocity.tolist() == [0.1, 0.2, 0.3]
        assert state.effort.tolist() == [9.0, 8.0, 7.0]
    # The cached name block is dropped when the names change.
    other = decoder.decode(messages.joint_state(1, ["a"], [4.0]))
    assert other.names == ["a"] and other.position.tolist() == [4.0]
    assert len(other.velocity) == 0
    # A frame id (never empty in a foreign file) and odd name lengths align.
    odd = messages.joint_state(2, ["x", "long_name_7"], [1.0, 2.0], frame_id="base")
    assert decoder.decode(odd).position.tolist() == [1.0, 2.0]


def test_joint_state_decoder_matches_the_reference_decoder(recording: Path) -> None:
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    decoder = JointStateDecoder()
    with open(recording / "episode_000000.mcap", "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _schema, _channel, message, ros in reader.iter_decoded_messages(
            topics=["/joint_command"]
        ):
            ours = decoder.decode(message.data)
            assert ours.names == list(ros.name)
            assert ours.position.tolist() == list(ros.position)


# -- reading one channel through the indexes -----------------------------------


def _reference(path: Path, topic: str) -> list[tuple[int, bytes]]:
    from mcap.reader import make_reader

    with open(path, "rb") as f:
        return [
            (m.log_time, bytes(m.data))
            for _s, _c, m in make_reader(f).iter_messages(topics=[topic])
        ]


def test_iter_channel_reads_only_that_channel(recording: Path) -> None:
    path = recording / "episode_000000.mcap"
    with open(path, "rb") as f:
        _reader, summary = browser.open_summary(f)
        channel = next(
            c for c in summary.channels.values() if c.topic == "/joint_states"
        )
        got = list(browser.iter_channel(f, summary, channel.id))
    assert got == _reference(path, "/joint_states")
    assert len(got) == JOINT_HZ


def test_iter_channel_reads_compressed_and_unindexed_files(tmp_path: Path) -> None:
    from mcap.writer import CompressionType, IndexType, Writer

    def write(path: Path, **kwargs: object) -> None:
        with open(path, "wb") as f:
            writer = Writer(f, **kwargs)
            writer.start("ros2")
            schema = writer.register_schema(
                "std_msgs/msg/String", "ros2msg", b"string data\n"
            )
            a = writer.register_channel("/a", "cdr", schema)
            b = writer.register_channel("/b", "cdr", schema)
            for i in range(50):
                writer.add_message(
                    a if i % 3 else b, i, messages.string_message(f"m{i}"), i
                )
            writer.finish()

    compressed = tmp_path / "zstd.mcap"
    write(compressed, compression=CompressionType.ZSTD, chunk_size=512)
    unindexed = tmp_path / "plain.mcap"
    write(unindexed, index_types=IndexType.NONE, compression=CompressionType.NONE)
    for path in (compressed, unindexed):
        with open(path, "rb") as f:
            _reader, summary = browser.open_summary(f)
            channel = next(c for c in summary.channels.values() if c.topic == "/a")
            got = list(browser.iter_channel(f, summary, channel.id))
        assert got == _reference(path, "/a")
        assert len(got) == sum(1 for i in range(50) if i % 3)


# -- discovery and listing --------------------------------------------------------


def test_list_datasets_finds_mcap_recordings_beside_lerobot_datasets(
    recording: Path, tmp_path: Path
) -> None:
    lerobot = tmp_path / "org" / "lerobot-ds"
    (lerobot / "meta").mkdir(parents=True)
    (lerobot / "meta" / "info.json").write_text(
        json.dumps({"fps": 30, "total_episodes": 2})
    )
    os.utime(lerobot / "meta" / "info.json", (1, 1))
    (tmp_path / "empty").mkdir()

    found = {d.repo_id: d for d in list_datasets(tmp_path)}
    assert set(found) == {"org/takes", "org/lerobot-ds"}
    takes = found["org/takes"]
    assert takes.format == "mcap"
    assert takes.episodes == 4  # the finished files, not the .partial one
    assert takes.fps is None
    assert takes.size_bytes == sum(p.stat().st_size for p in recording.glob("*.mcap"))
    assert found["org/lerobot-ds"].format == "lerobot"
    assert [d.repo_id for d in list_datasets(tmp_path)] == [
        "org/takes",
        "org/lerobot-ds",
    ]


def test_resolve_and_format(recording: Path, tmp_path: Path) -> None:
    root = resolve_dataset(tmp_path, "org/takes")
    assert root == recording.resolve()
    assert dataset_format(root) == "mcap"
    with pytest.raises(DatasetBrowseError):
        resolve_dataset(tmp_path, "org")
    with pytest.raises(DatasetBrowseError, match="can't be renamed"):
        rename_episode_task(root, 0, "other")


def test_read_episodes_lists_files_with_their_details(recording: Path) -> None:
    listing = dataset_browser.read_episodes(recording)
    assert listing.format == "mcap"
    assert listing.fps == FPS
    assert listing.cameras == list(CAMERAS)
    assert listing.tasks == ["Pick the cube", "Place the cube"]
    assert listing.unreadable_files == 2  # the truncated and the bogus file
    assert [e.index for e in listing.episodes] == [0, 1]
    first = listing.episodes[0]
    assert first.length == FPS
    # From the first message (/tf_static at 0) to the last (a joint sample).
    assert first.duration_s == pytest.approx(59 / JOINT_HZ, abs=1e-6)
    assert first.videos["/head/left"].to_timestamp == first.duration_s
    details = first.to_dict()["mcap"]
    assert details["file"] == "episode_000000.mcap"
    assert details["sizeBytes"] == (recording / "episode_000000.mcap").stat().st_size
    assert details["startTime"] == "2024-05-01T10:00:00.000+00:00"
    assert details["operator"] == "sam"
    assert details["outcome"] == "success"
    assert details["codec"] == "h264"
    assert details["cameras"]["/head/left"] == {
        "topic": "/head/left/video",
        "frames": FPS,
        "fps": FPS,
        "width": 32,
        "height": 24,
    }
    topics = {t["topic"]: t for t in details["topics"]}
    assert topics["/joint_states"]["messages"] == JOINT_HZ
    assert topics["/joint_states"]["type"] == "sensor_msgs/msg/JointState"
    assert details["custom"] == {"site": "lab-2"}
    assert listing.episodes[1].tasks == ["Place the cube"]
    assert listing.episodes[1].to_dict()["mcap"]["outcome"] == "failure"
    assert listing.to_dict()["sizeBytes"] == listing.size_bytes


def test_summaries_are_cached_per_file_version(recording: Path) -> None:
    path = recording / "episode_000000.mcap"
    with mock.patch.object(browser, "read_file", wraps=browser.read_file) as read:
        dataset_browser.read_episodes(recording)
        dataset_browser.read_episodes(recording)
        assert read.call_count == 4  # each file once, the broken ones included
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
        dataset_browser.read_episodes(recording)
        assert read.call_count == 5


def test_renamed_topics_are_found_by_their_default_names(tmp_path: Path) -> None:
    root = tmp_path / "renamed"
    root.mkdir()
    write_episode(
        root / "episode_000000.mcap",
        index=0,
        topic_names={
            "/joint_states": "/robot/joints",
            "/head/left/video": "/cams/head",
        },
    )
    episode = browser.episode_file(root, 0)
    assert episode.channel("/joint_states").topic == "/robot/joints"
    assert set(episode.cameras) == {"/cams/head", "/wrist/left"}
    assert episode.cameras["/cams/head"].fps == FPS  # metadata under the default name
    data = episode_data.read_episode_data(root, 0)
    assert len(data["t"]) == JOINT_HZ


# -- video ----------------------------------------------------------------------


def _decode(path: Path) -> list[tuple[int, bool]]:
    """``(pts_us, keyframe)`` of each packet, and that every frame decodes."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert stream.time_base == Fraction(1, 1_000_000)
        packets = [
            (p.pts, p.is_keyframe) for p in container.demux(stream) if p.size > 0
        ]
    with av.open(str(path)) as container:
        frames = sum(1 for _ in container.decode(video=0))
    assert frames == len(packets)
    return packets


def test_cut_keeps_every_frame_at_its_time(recording: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    path = dataset_browser.episode_preview(
        recording, 0, "/head/left", 0, cache_dir=cache
    )
    packets = _decode(path)
    assert len(packets) == FPS
    # The first frame stands in from the episode's start; the rest keep
    # their exposure times (20 ms in, then every 100 ms).
    assert [pts for pts, _ in packets] == [
        0,
        *(20_000 + 100_000 * i for i in range(1, FPS)),
    ]
    assert all(key for _, key in packets)
    assert path.parent == cache

    # Cached: the same request runs no child again.
    with mock.patch.object(subprocess, "run", side_effect=AssertionError("re-cut")):
        again = dataset_browser.episode_preview(
            recording, 0, "/head/left", 0, cache_dir=cache
        )
    assert again == path

    video, span = dataset_browser.episode_video(recording, 0, "/head/left")
    assert span.from_timestamp == 0.0 and span.to_timestamp > 0.9
    assert _decode(video) == packets


def test_cut_decimates_an_all_keyframe_stream(recording: Path, tmp_path: Path) -> None:
    path = dataset_browser.episode_preview(
        recording, 0, "/wrist/left", 5, cache_dir=tmp_path / "cache"
    )
    packets = _decode(path)
    assert len(packets) == FPS // 2
    assert [pts for pts, _ in packets] == [
        0,
        *(20_000 + 200_000 * i for i in range(1, 5)),
    ]


def test_cut_copies_a_predicted_stream_whole(tmp_path: Path) -> None:
    root = tmp_path / "gop"
    root.mkdir()
    write_episode(root / "episode_000000.mcap", index=0, duration_s=2.0, keyint=5)
    result = remux.remux(
        root / "episode_000000.mcap",
        tmp_path / "out.mp4",
        "/head/left/video",
        START_NS,
        3,
    )
    assert result == {"frames": 2 * FPS, "source_frames": 2 * FPS, "decimated": False}
    packets = _decode(tmp_path / "out.mp4")
    assert [key for _, key in packets] == [i % 5 == 0 for i in range(2 * FPS)]
    # The browser does not even ask for a thinner cut of such a file.
    path = dataset_browser.episode_preview(
        root, 0, "/head/left", 5, cache_dir=tmp_path / "c"
    )
    assert len(_decode(path)) == 2 * FPS


def test_h265_episodes_cut_too(tmp_path: Path) -> None:
    if "libx265" not in av.codecs_available:
        pytest.skip("no HEVC encoder in this PyAV")
    root = tmp_path / "hevc"
    root.mkdir()
    write_episode(
        root / "episode_000000.mcap", index=0, codec="h265", cameras=("/head/left",)
    )
    path = dataset_browser.episode_preview(
        root, 0, "/head/left", 0, cache_dir=tmp_path / "c"
    )
    with av.open(str(path)) as container:
        assert container.streams.video[0].codec_context.name == "hevc"
    assert len(_decode(path)) == FPS


def test_missing_camera_and_episode_are_404s(recording: Path, tmp_path: Path) -> None:
    with pytest.raises(DatasetBrowseError, match="no '/nope' video"):
        dataset_browser.episode_preview(recording, 0, "/nope", 0, cache_dir=tmp_path)
    with pytest.raises(DatasetBrowseError, match="episode 7 not found"):
        dataset_browser.episode_video(recording, 7, "/head/left")
    with pytest.raises(DatasetBrowseError, match="episode 3 not found"):
        browser.episode_path(recording, 3)  # the truncated file
    assert browser.episode_path(recording, 1).name == "episode_000001.mcap"


def test_keyframe_detection() -> None:
    idr = b"\x00\x00\x00\x01\x67\x42" + b"\x00\x00\x01\x65\x88"
    p_frame = b"\x00\x00\x01\x41\x9a" + b"\x00" * 10
    assert remux.is_keyframe(idr, "h264")
    assert not remux.is_keyframe(p_frame, "h264")
    assert remux.is_keyframe(b"\x00\x00\x01" + bytes([19 << 1]) + b"\x01", "h265")
    assert not remux.is_keyframe(b"\x00\x00\x01" + bytes([1 << 1]) + b"\x01", "h265")
    assert not remux.is_keyframe(idr, "av1")


def test_video_parts_reads_the_encoder_output() -> None:
    data = messages.compressed_video(
        START_NS, "cam", b"\x00\x00\x01\x65payload", "h264"
    )
    assert remux.video_parts(data) == (b"\x00\x00\x01\x65payload", "h264")


# -- joint data -----------------------------------------------------------------


def test_episode_data_has_the_lerobot_shape(recording: Path) -> None:
    data = episode_data.read_episode_data(recording, 0)
    assert data["episode"] == 0
    assert data["space"] == "joint"
    assert data["fps"] == JOINT_HZ  # 60 Hz already: nothing to decimate
    assert data["frames"] == JOINT_HZ == len(data["t"])
    assert data["t"][0] == 0.0 and data["t"][-1] == pytest.approx(
        59 / JOINT_HZ, abs=1e-3
    )
    state = data["state"]
    assert "left_shoulder_1.pos" in state and "right_wrist_3.pos" in state
    assert "left_gripper.pos" in state and "right_gripper.pos" in state
    assert len(state) == len(JOINT_NAMES)
    assert state["left_shoulder_1.pos"][0] == pytest.approx(0.0, abs=1e-4)
    assert state["left_shoulder_2.pos"][0] == pytest.approx(0.1, abs=1e-4)
    # The commanded values: the last command at or before each sample, and
    # none for the right arm until it was commanded.
    action = data["action"]
    assert action["left_shoulder_1.pos"][0] == pytest.approx(1.0, abs=1e-4)
    assert action["left_shoulder_1.pos"][1] == pytest.approx(1.0, abs=1e-4)
    assert action["right_shoulder_1.pos"][0] is None
    assert action["right_shoulder_1.pos"][-1] is not None
    assert data["pose"] == {} and data["actionPose"] == {}
    assert data["poseLagMs"] is None and data["intervention"] is None
    checks = data["checks"]
    assert checks["droppedFrames"] == 0
    assert checks["longestGapS"] == pytest.approx(1 / JOINT_HZ, abs=1e-3)
    assert checks["jointJump"]["deg"] == pytest.approx(
        np.degrees(0.5 / JOINT_HZ), abs=0.01
    )
    assert checks["poseJump"] is None
    # Encodes like a LeRobot episode (the route's column-wise encoder).
    json.loads(episode_data.to_json(data))


def test_episode_data_counts_dropped_samples_and_decimates(tmp_path: Path) -> None:
    root = tmp_path / "gap"
    root.mkdir()
    write_episode(root / "episode_000000.mcap", index=0, joint_gap_at=0.5)
    data = episode_data.read_episode_data(root, 0)
    assert data["checks"]["droppedFrames"] == 2
    assert data["checks"]["longestGapS"] == pytest.approx(3 / JOINT_HZ, abs=1e-3)

    with mock.patch.object(browser, "CHART_RATE_HZ", 20.0):
        thin = episode_data.read_episode_data(root, 0)
    assert thin["fps"] == 20
    assert thin["frames"] == len(thin["t"]) == (JOINT_HZ - 2 + 2) // 3
    assert thin["t"][1] == pytest.approx(3 / JOINT_HZ, abs=1e-3)


def test_episode_data_without_joints_is_an_error(tmp_path: Path) -> None:
    root = tmp_path / "nojoints"
    root.mkdir()
    file = EpisodeFile(root / "episode_000000.mcap", clock_offset_ns=START_NS)
    file.write("/x", "std_msgs/String", messages.string_message("hi"), START_NS)
    file.finish()
    with pytest.raises(DatasetBrowseError, match="no /joint_states"):
        episode_data.read_episode_data(root, 0)


# -- the serve routes -------------------------------------------------------------


def test_routes_serve_mcap_recordings(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import httpx

    from tests.test_serve_session_reservation import (
        _Manager,
        _Runner,
        _Settings,
        _test_app,
    )

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    app = _test_app(_Manager(), _Runner(), settings=_Settings(str(tmp_path)))

    async def exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            datasets = (await client.get("/api/datasets")).json()["datasets"]
            assert datasets[0]["repoId"] == "org/takes"
            assert datasets[0]["format"] == "mcap"
            assert datasets[0]["episodes"] == 4

            listing = await client.get(
                "/api/datasets/episodes", params={"repo_id": "org/takes"}
            )
            assert listing.status_code == 200
            body = listing.json()
            assert body["format"] == "mcap"
            assert body["root"] == str(recording.resolve())
            assert [e["index"] for e in body["episodes"]] == [0, 1]
            assert body["episodes"][0]["mcap"]["file"] == "episode_000000.mcap"
            assert body["unreadableFiles"] == 2

            video = await client.get(
                "/api/datasets/video",
                params={
                    "repo_id": "org/takes",
                    "episode": 1,
                    "camera": "/head/left",
                    "fps": 10,
                },
            )
            assert video.status_code == 200
            assert video.headers["content-type"] == "video/mp4"
            assert video.content[4:8] == b"ftyp"

            data = await client.get(
                "/api/datasets/episode-data",
                params={"repo_id": "org/takes", "episode": 1},
            )
            assert data.status_code == 200
            assert data.json()["frames"] == JOINT_HZ // 2

            download = await client.get(
                "/api/datasets/mcap", params={"repo_id": "org/takes", "episode": 1}
            )
            assert download.status_code == 200
            assert "episode_000001.mcap" in download.headers["content-disposition"]
            assert download.content == (recording / "episode_000001.mcap").read_bytes()

            renamed = await client.put(
                "/api/datasets/episodes/1/task",
                json={"repoId": "org/takes", "task": "other"},
            )
            assert renamed.status_code == 400
            assert "can't be renamed" in renamed.json()["error"]

            missing = await client.get(
                "/api/datasets/mcap", params={"repo_id": "org/takes", "episode": 3}
            )
            assert missing.status_code == 404

    asyncio.run(exercise())


def test_remux_main_writes_the_result(
    recording: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    out = tmp_path / "main.mp4"
    with mock.patch.object(remux, "_lower_priority"):
        code = remux.main(
            [
                str(recording / "episode_000000.mcap"),
                str(out),
                "--topic",
                "/wrist/left/video",
                "--origin-ns",
                str(START_NS),
                "--step",
                "2",
            ]
        )
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {
        "frames": 5,
        "source_frames": FPS,
        "decimated": True,
    }
    assert len(_decode(out)) == 5
    assert out.read_bytes()[4:8] == b"ftyp"
