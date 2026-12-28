"""**Share camera video**: one extra, independent output per camera.

The pipeline tests need no hardware. The transport tests run the real branch
beside a stand-in recording, with a test picture for the camera and
``videoscale`` for the Jetson's ``nvvidconv``, and skip where GStreamer isn't
installed.
"""

from __future__ import annotations

import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from almond_axol.video import gst_zed, shared_video, video_proc
from almond_axol.video.gst_zed import (
    ZedGstCamera,
    ZedGstStereoCamera,
    _GstPipelineBase,
)
from almond_axol.video.shared_video import SharedVideo, shared_video_for

_BRANCH_START = "queue leaky=downstream max-size-buffers=1 ! "


def _shared(camera: str, *, stereo: bool = False) -> SharedVideo:
    with patch.object(shared_video.os, "geteuid", return_value=0):
        shared = shared_video_for(camera, stereo=stereo)
    assert shared is not None
    return shared


# Every way the relay and the policy commands build a camera.
_MONO: dict[str, dict[str, Any]] = {
    "teleop": {},
    "recording": {"raw_socket_path": "/tmp/r.sock", "dataset_fps": 30},
    "recording only": {"want_encoded": False, "raw_socket_path": "/tmp/r.sock"},
    "recording and policy": {
        "raw_socket_path": "/tmp/r.sock",
        "raw_sink": lambda *_: None,
        "policy_fps": 20,
    },
    "in process": {"want_raw": True},
}
_STEREO: dict[str, dict[str, Any]] = {
    "teleop, both eyes": {"encoded_eyes": [], "encoded_sbs": True},
    "teleop, left eye": {"eyes": "left"},
    "recording": {
        "encoded_eyes": [],
        "encoded_sbs": True,
        "raw_eyes": ["left", "right"],
        "left_raw_socket_path": "/tmp/l.sock",
        "right_raw_socket_path": "/tmp/r.sock",
        "dataset_fps": 30,
    },
    "recording only, left eye": {
        "encoded_eyes": [],
        "raw_eyes": ["left"],
        "left_raw_socket_path": "/tmp/l.sock",
    },
}


class PipelineTest(unittest.TestCase):
    def _cameras(self, shared: Callable[[bool], SharedVideo | None]) -> Any:
        for resolution in ("SVGA", "HD1200"):
            for case, kwargs in _MONO.items():
                camera = ZedGstCamera(
                    1, resolution, 60, shared_video=shared(False), **kwargs
                )
                yield f"mono, {case}, {resolution}", camera
            for case, kwargs in _STEREO.items():
                stereo = ZedGstStereoCamera(
                    2, resolution, 60, shared_video=shared(True), **kwargs
                )
                yield f"stereo, {case}, {resolution}", stereo

    def test_the_only_difference_is_one_branch_at_the_end(self) -> None:
        for slot in ("overhead", "left_arm"):
            shared = self._cameras(lambda stereo: _shared(slot, stereo=stereo))
            for (case, off), (_, on) in zip(self._cameras(lambda _: None), shared):
                with self.subTest(case, slot=slot):
                    before, after = off._pipeline_str(), on._pipeline_str()
                    self.assertNotIn("sharedvideo", before)
                    tee = "split" if case.startswith("stereo") else "t"
                    if " tee name=t " not in before and tee == "t":
                        # A single output gains the tee it is split from.
                        before = before.replace(
                            "format=NV12 ! ", "format=NV12 ! tee name=t  t. ! ", 1
                        )
                    self.assertTrue(after.startswith(before + f"  {tee}. ! "))
                    branch = after[len(before) :]
                    self.assertEqual(branch.count("shmsink"), 1)
                    self.assertNotIn("valve", branch)
                    # Recording still opens and closes only its own valves.
                    self.assertEqual(on._raw_gates(), off._raw_gates())

    def test_the_head_sends_both_eyes_and_the_wrists_one(self) -> None:
        cases = (
            # The frame already holds both eyes, so nothing is cropped.
            (ZedGstStereoCamera, "overhead", "nvvidconv ! ", 1920, 600),
            (ZedGstCamera, "overhead", "nvvidconv ! ", 960, 600),
            (ZedGstCamera, "left_arm", "nvvidconv ! ", 640, 400),
            (
                ZedGstStereoCamera,
                "right_arm",
                "nvvidconv left=0 right=1920 top=0 bottom=1200 ! ",
                640,
                400,
            ),
        )
        for cls, slot, convert, width, height in cases:
            with self.subTest(cls.__name__, slot=slot):
                shared = _shared(slot, stereo=cls is ZedGstStereoCamera)
                pipeline = cls(1, "HD1200", 60, shared_video=shared)._pipeline_str()
                self.assertTrue(
                    pipeline.endswith(
                        f". ! {_BRANCH_START}videorate drop-only=true max-rate=30 ! "
                        "video/x-raw(memory:NVMM),format=NV12,framerate=30/1 ! "
                        f"{convert}video/x-raw,format=NV12,width={width},"
                        f"height={height} ! {_BRANCH_START}shmsink name=sharedvideo "
                        f"socket-path=/run/axol-video/{slot}.sock "
                        "wait-for-connection=false sync=false async=false"
                    ),
                    pipeline,
                )

    def test_a_name_that_is_no_file_name_is_not_shared(self) -> None:
        for name in ("../../etc/passwd", "a b", "x ! filesink", ""):
            with self.subTest(name), self.assertLogs(shared_video._logger):
                self.assertIsNone(shared_video_for(name, stereo=False))

    def test_a_login_session_uses_its_own_runtime_folder(self) -> None:
        with (
            patch.object(shared_video.os, "geteuid", return_value=1000),
            patch.dict(os.environ, {"XDG_RUNTIME_DIR": "/run/user/1000"}),
        ):
            self.assertEqual(
                shared_video.shared_video_dir(), Path("/run/user/1000/axol-video")
            )
            del os.environ["XDG_RUNTIME_DIR"]
            self.assertEqual(
                shared_video.shared_video_dir(), Path("/run/user/1000/axol-video")
            )


class _Relay:
    """Stands in for the relay process and keeps the camera specs it got."""

    has_sources = True
    raw_cameras: dict[str, object] = {}
    specs: dict[str, dict]

    def __init__(self, specs: dict[str, dict], want_raw: bool = False) -> None:
        _Relay.specs = specs


class SwitchTest(unittest.TestCase):
    """The setting reaches the cameras, and only when it is on."""

    def setUp(self) -> None:
        for target, value in (
            ("almond_axol.video.video.webrtc_available", lambda: True),
            ("almond_axol.video.video_proc.VideoRelayProcess", _Relay),
        ):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _specs(self, op: str, on: bool) -> dict[str, dict]:
        """The specs ``op`` gives the relay, from the panel's saved setting."""
        from almond_axol.cli import collect_data, teleop
        from almond_axol.cli.config import TeleopCmdConfig, parse
        from almond_axol.serve.commands import build_argv
        from almond_axol.serve.settings import SettingsStore

        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            if on:
                store.update(values={"robot.share_camera_video": True})
            args = store.merged_args(op, {})
        if op == "teleop":
            cfg = parse(TeleopCmdConfig, build_argv(op, args))
            self.assertIs(cfg.share_camera_video, on)
            cfg.cameras = {"overhead": 2, "left_arm": 1, "right_arm": 3}
            teleop._start_video_relay(cfg, {2})
        else:
            args |= {"repo_id": "a/b", "task": "t"}
            for serial, slot in enumerate(("left_arm", "overhead", "right_arm"), 1):
                args[f"robot_config.cameras.{slot}.serial"] = serial
            cfg = parse(collect_data.CollectDataConfig, build_argv(op, args))
            self.assertIs(cfg.share_camera_video, on)
            cfg.robot_config.apply_detected_stereo({2})
            collect_data._start_video_relay(cfg, "SVGA")
        return _Relay.specs

    def test_teleop_and_data_collection_pass_it_to_every_camera(self) -> None:
        for op in ("teleop", "collect-data"):
            with self.subTest(op):
                off, on = self._specs(op, False), self._specs(op, True)
                self.assertEqual(set(on), {"overhead", "left_arm", "right_arm"})
                for name, spec in on.items():
                    self.assertEqual(spec, {**off[name], "share_video": True})
                    self.assertNotIn("share_video", off[name])

    def test_it_is_an_off_by_default_switch_under_teleop_and_vr(self) -> None:
        from almond_axol.serve.settings import settings_schema

        (entry,) = [
            setting
            for category in settings_schema()
            if category["label"] == "Teleop & VR"
            for setting in category["settings"]
            if setting["key"] == "robot.share_camera_video"
        ]
        self.assertEqual(entry["label"], "Share camera video")
        self.assertEqual(entry["type"], "boolean")
        self.assertIs(entry["default"], False)

    def test_no_other_command_is_started_with_it(self) -> None:
        from almond_axol.cli import collect_data, teleop
        from almond_axol.cli.collect_dagger import DaggerConfig
        from almond_axol.cli.jog import JogCmdConfig
        from almond_axol.serve.commands import COMMANDS, build_argv
        from almond_axol.serve.settings import SettingsStore

        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"robot.share_camera_video": True})
            for op in COMMANDS:
                if op in ("teleop", "collect-data"):
                    continue
                with self.subTest(op):
                    argv = build_argv(op, store.merged_args(op, {}))
                    self.assertNotIn("--share_camera_video", argv)
        # DAgger and Jog start their cameras through the same two functions.
        dagger = DaggerConfig(policy_path="p", policy_type="act", task="t", repo_id="r")
        dagger.robot_config.cameras = {
            "left_arm": SimpleNamespace(serial=1, fps=60, stereo=False)
        }
        collect_data._start_video_relay(dagger, "SVGA")
        self.assertNotIn("share_video", _Relay.specs["left_arm"])
        teleop._start_video_relay(JogCmdConfig(cameras={"left_arm": 1}), set())
        self.assertNotIn("share_video", _Relay.specs["left_arm"])


class RelayTest(unittest.TestCase):
    """The relay hands each camera its own output, whichever way it opens it."""

    def _open(self, spec: dict, *, raw: bool, shmsink: bool = True) -> Any:
        opened: list[Any] = []

        class Camera:
            left_view = right_view = sbs_view = pts_perf_offset_s = 0.0

            def __init__(self, *_: object, shared_video: Any, **__: object) -> None:
                opened.append(shared_video)

            def connect(self) -> None:
                pass

        writer = SimpleNamespace(name="w", publish=None, close=lambda: None)
        with (
            patch.object(gst_zed, "ZedGstCamera", Camera),
            patch.object(gst_zed, "ZedGstStereoCamera", Camera),
            patch.object(gst_zed, "zed_gst_available", lambda **_: True),
            patch.object(gst_zed, "zed_stereo_gst_available", lambda **_: True),
            patch.object(gst_zed, "_element_available", lambda _: shmsink),
            patch(
                "almond_axol.video.shm_frames.RawFrameWriter",
                SimpleNamespace(create=lambda *_: writer),
            ),
        ):
            name = spec.pop("name")
            spec = {"serial": 1, "resolution": "SVGA", **spec}
            if raw:
                result = video_proc._open_gst_camera_raw(name, spec, None, "/tmp")
            else:
                result = video_proc._open_gst_camera(name, spec)
        self.assertIsNotNone(result)
        (shared,) = opened
        return shared

    def test_every_way_of_opening_a_camera_shares_it(self) -> None:
        for raw in (False, True):
            for transport in ("gstshm", "pyshm") if raw else (None,):
                for stereo, extra in (
                    (False, {}),
                    (True, {"stream_sbs": True}),
                    (True, {"eyes": ["left"], "eye_suffix": False}),
                ):
                    spec = {"stereo": stereo, "raw_transport": transport, **extra}
                    with self.subTest(raw=raw, **spec):
                        shared = self._open(
                            {"name": "overhead", "share_video": True, **spec}, raw=raw
                        )
                        self.assertEqual(shared.camera, "overhead")
                        self.assertEqual(shared.both_eyes, stereo)
                        off = self._open({"name": "overhead", **spec}, raw=raw)
                        self.assertIsNone(off)

    def test_without_shmsink_the_camera_opens_and_the_log_says_so(self) -> None:
        with self.assertLogs(video_proc._logger, "WARNING") as logs:
            shared = self._open(
                {"name": "left_arm", "share_video": True}, raw=False, shmsink=False
            )
        self.assertIsNone(shared)
        self.assertIn("left_arm camera's video isn't shared", logs.output[0])


# ---------------------------------------------------------------------------
# Real video
# ---------------------------------------------------------------------------

_FPS = 60
_HAVE_GST = shutil.which("gst-launch-1.0") is not None and gst_zed._element_available(
    "shmsink"
)
_NOBODY = pwd.getpwnam("nobody")
# The relay opens its cameras one at a time, and so do these tests.
_OPENING = threading.Lock()


class _TestCamera(_GstPipelineBase):
    """The real shared output beside a stand-in recording of every frame."""

    def __init__(self, shared: SharedVideo, *, blocking: bool = False) -> None:
        super().__init__(shared)
        self.blocking = blocking
        self.recorded: list[float] = []

    def _pipeline_str(self) -> str:
        pipeline = (
            "videotestsrc is-live=true pattern=ball ! video/x-raw,format=NV12,"
            f"width=1920,height=600,framerate={_FPS}/1 ! tee name=t  "
            "t. ! queue leaky=downstream max-size-buffers=2 ! "
            "appsink name=rec emit-signals=true max-buffers=2 drop=true sync=false"
        )
        if self._shared_video is not None:
            branch = gst_zed._shared_video_branch(self._shared_video, _FPS)
            branch = branch.replace("nvvidconv", "videoscale")
            branch = branch.replace("(memory:NVMM)", "")
            # A stuck reader matters once the shared memory is full. Give it
            # room for ten frames so that happens within the test.
            size = 10 * self._shared_video.width * self._shared_video.height * 3 // 2
            branch = branch.replace(" sync=false", f" shm-size={size} sync=false")
            if self.blocking:
                branch = branch.replace("leaky=downstream ", "")
            pipeline += f"  t. ! {branch}"
        return pipeline

    def start(self) -> None:
        with _OPENING:
            self._launch(self._pipeline_str())

        def on_sample(sink: Any) -> Any:
            sink.emit("pull-sample")
            self.recorded.append(time.monotonic())
            return self._gst.FlowReturn.OK

        self._pipeline.get_by_name("rec").connect("new-sample", on_sample)
        self._pipeline.set_state(self._gst.State.PLAYING)


def _reader(shared: SharedVideo, frames: int | None = None, **kwargs: Any) -> Any:
    count = f"num-buffers={frames} " if frames else ""
    pipeline = (
        f"shmsrc socket-path={shared.socket_path} is-live=true {count}! "
        f"video/x-raw,format=NV12,width={shared.width},height={shared.height},"
        "framerate=30/1 ! fdsink sync=false"
    )
    return subprocess.Popen(
        ["gst-launch-1.0", "-q", *pipeline.split()],
        stdout=subprocess.PIPE if frames else subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **kwargs,
    )


@unittest.skipUnless(_HAVE_GST, "needs GStreamer and its shm plugin")
class TransportTest(unittest.TestCase):
    def setUp(self) -> None:
        # Short, because a socket's path is limited to about 100 characters.
        self.folder = Path(tempfile.mkdtemp(prefix="axv-", dir="/tmp"))
        self.folder.chmod(0o755)
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)

    def _output(self, name: str, camera: str = "left_arm") -> SharedVideo:
        width, height = {"overhead": (1920, 600), "left_arm": (640, 400)}[camera]
        return SharedVideo(camera, self.folder / name / "v.sock", width, height)

    def _run(
        self, name: str, camera: str, action: str | None, blocking: bool = False
    ) -> tuple[int, float, float]:
        """Frames recorded a second, the longest wait, and the time to stop."""
        shared = self._output(name, camera)
        device = _TestCamera(shared, blocking=blocking)
        reader = None
        try:
            device.start()
            self.assertIs(device._shared_video, shared)
            time.sleep(0.5)
            if action is not None:
                reader = _reader(shared)
                time.sleep(0.7)
                if action != "read":
                    self.assertIsNone(reader.poll())
                    reader.send_signal(
                        signal.SIGSTOP if action == "freeze" else signal.SIGKILL
                    )
            del device.recorded[:]
            time.sleep(3.0)
            times = list(device.recorded)
        finally:
            stop = time.monotonic()
            device.disconnect()
            stopping = time.monotonic() - stop
            if reader is not None:
                reader.kill()
                reader.wait()
        self.assertFalse(shared.socket_path.exists())
        waits = [b - a for a, b in zip(times, times[1:])]
        return len(times), max(waits, default=3.0), stopping

    def test_no_reader_can_cost_the_recording_a_frame(self) -> None:
        cases = [
            (f"{camera}-{action}", camera, action)
            for camera in ("overhead", "left_arm")
            for action in (None, "read", "freeze", "kill")
        ]
        with ThreadPoolExecutor(2) as pool:
            results = pool.map(lambda case: self._run(*case), cases)
            for (case, *_), (frames, longest, stopping) in zip(cases, results):
                with self.subTest(case):
                    self.assertGreaterEqual(frames, 3 * _FPS - 3)
                    self.assertLess(longest, 0.1)
                    self.assertLess(stopping, 2.0)

    def test_these_checks_notice_an_output_that_blocks(self) -> None:
        frames, _, _ = self._run("blocks", "overhead", "freeze", blocking=True)
        self.assertLess(frames, _FPS)

    def test_a_reader_gets_whole_frames_at_30_fps(self) -> None:
        shared = self._output("frames")
        device = _TestCamera(shared)
        try:
            device.start()
            start = time.monotonic()
            data = _reader(shared, frames=60).communicate(timeout=20)[0]
            took = time.monotonic() - start
        finally:
            device.disconnect()
        self.assertEqual(len(data), 60 * 640 * 400 * 3 // 2)
        self.assertGreater(took, 1.8)
        self.assertLess(took, 4.0)

    def test_a_socket_left_by_a_killed_session_is_replaced(self) -> None:
        shared = self._output("stale")
        shared.socket_path.parent.mkdir()
        shared.socket_path.touch()
        device = _TestCamera(shared)
        try:
            device.start()
            self.assertTrue(shared.socket_path.is_socket())
            self.assertEqual(os.listdir(shared.socket_path.parent), ["v.sock"])
        finally:
            device.disconnect()

    def test_a_folder_that_cannot_be_made_leaves_the_camera_running(self) -> None:
        shared = self._output("missing/deeper")
        device = _TestCamera(shared)
        try:
            with self.assertLogs(gst_zed._logger, "WARNING") as logs:
                device.start()
            self.assertIn("left_arm camera's video isn't shared", logs.output[0])
            self.assertIsNone(device._shared_video)
            time.sleep(0.5)
            self.assertGreater(len(device.recorded), 10)
        finally:
            device.disconnect()

    @unittest.skipUnless(os.geteuid() == 0, "needs root to act as other accounts")
    def test_only_the_operator_can_read_it(self) -> None:
        shared = self._output("access")
        # The recording's shared memory, from the same process.
        recording = self.folder / "recording.sock"
        gst, _ = gst_zed._require_gst()
        other = gst.ElementFactory.make("shmsink", None)
        other.set_property("socket-path", str(recording))
        umask = os.umask(0o027)  # the installed service's
        self.addCleanup(os.umask, umask)
        other.set_state(gst.State.READY)
        self.addCleanup(other.set_state, gst.State.NULL)
        before = shared_video.shared_memory_files()

        device = _TestCamera(shared)
        operator = {"user": _NOBODY.pw_uid, "group": 54321, "extra_groups": []}
        stranger = {"user": 54322, "group": 54322, "extra_groups": []}
        try:
            with patch.object(shared_video, "_operator_gid", return_value=54321):
                device.start()
            (memory,) = shared_video.shared_memory_files() - before
            for path, mode in (
                (shared.socket_path.parent, 0o750),
                (shared.socket_path, 0o660),
                (memory, 0o640),
            ):
                info = path.stat()
                self.assertEqual(stat.S_IMODE(info.st_mode), mode, path)
                self.assertEqual((info.st_uid, info.st_gid), (0, 54321), path)
            for path in before:
                self.assertEqual(path.stat().st_gid, os.getegid())
            size = 640 * 400 * 3 // 2
            data = _reader(shared, frames=10, **operator).communicate(timeout=20)[0]
            self.assertEqual(len(data), 10 * size)
            data = _reader(shared, frames=10, **stranger).communicate(timeout=20)[0]
            self.assertEqual(data, b"")
        finally:
            device.disconnect()


class OperatorTest(unittest.TestCase):
    def test_the_operator_is_the_login_the_service_was_installed_for(self) -> None:
        with (
            patch.object(shared_video.os, "geteuid", return_value=0),
            patch.object(shared_video, "operator_user", return_value="nobody"),
        ):
            self.assertEqual(shared_video._operator_gid(), _NOBODY.pw_gid)
        with (
            patch.object(shared_video.os, "geteuid", return_value=0),
            patch.object(shared_video, "operator_user", return_value=None),
        ):
            self.assertIsNone(shared_video._operator_gid())
        with patch.object(shared_video.os, "geteuid", return_value=1000):
            self.assertIsNone(shared_video._operator_gid())


if __name__ == "__main__":
    sys.exit(unittest.main())
