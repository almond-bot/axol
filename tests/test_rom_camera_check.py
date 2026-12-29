"""The ROM test's camera check: streaming every camera while the arms sweep.

A GMSL cable pinched at a wrist drops the camera only at some poses, so
``diag.arm-cycle`` streams every camera for the whole run and fails at the
first stop, tagged with the sweep that was running. These tests pin the
bookkeeping (stop detection, the failure, start retries and the restart
policy, kernel errors, the report) with explicit clocks, the skip reasons when
the check can't run, that the ROM test stops on a camera stop and prints the
report on every way out before the arms return home, and that a failed check
always exits with an error.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from almond_axol.constants import Joint
from almond_axol.diagnostics.rom import enable as rom
from almond_axol.diagnostics.zed import stream_check as sc

A, B = 303528817, 308053933
T0 = 1_000_000.0


def _state() -> sc.StreamState:
    state = sc.StreamState([(A, "mono"), (B, "mono")], started=T0)
    state.pipeline_started(T0)
    return state


def _stream(state: sc.StreamState, start: float, end: float, *cams: int) -> None:
    """Healthy 60 fps reports every 2 s from ``cams`` over [start, end]."""
    t = start
    frames = 0
    while t <= end:
        frames += 120
        for cam in cams:
            state.on_report(cam, frames, 60.0, t)
        t += 2.0


class ParseTest(unittest.TestCase):
    def test_fps_report(self) -> None:
        line = (
            "18:07:05 /GstPipeline:pipeline0/GstFPSDisplaySink:cam308053933: "
            "last-message = rendered: 965, dropped: 0, current: 59.98, average: 60.07"
        )
        self.assertEqual(sc.parse_fps_line(line), (B, 965, 59.98))
        self.assertIsNone(sc.parse_fps_line("Setting pipeline to PLAYING ..."))

    def test_kernel_line(self) -> None:
        line = (
            "2026-12-09T18:29:43,616786+00:00 bmi_spsc spsc_bmi0: spsc_bmi0: "
            "I/O error, stopping acquisition"
        )
        ts, text = sc.parse_kernel_line(line) or (0.0, "")
        expected = datetime(2026, 12, 9, 18, 29, 43, 616786, tzinfo=timezone.utc)
        self.assertAlmostEqual(ts, expected.timestamp(), places=5)
        self.assertTrue(text.startswith("bmi_spsc spsc_bmi0"))
        self.assertIsNone(sc.parse_kernel_line("[ 12.3] not iso"))

    def test_camera_errors_only(self) -> None:
        self.assertTrue(
            sc.is_camera_error("zedx 2-0010: zedx_set_gain: GAIN control error")
        )
        self.assertTrue(
            sc.is_camera_error("sl_max9296 2-0048: No camera found on gmsl 0")
        )
        self.assertFalse(sc.is_camera_error("bmi088 2-003b: probe done"))
        self.assertFalse(sc.is_camera_error("usb 1-2: device descriptor read error"))


class PipelineTest(unittest.TestCase):
    def test_every_camera_streams_at_1200p60(self) -> None:
        argv = sc.pipeline_argv([(A, "mono"), (53553582, "stereo")])
        text = " ".join(argv)
        self.assertEqual(argv[0], "gst-launch-1.0")
        self.assertIn(
            f"zedxonesrc camera-sn={A} camera-resolution=2 camera-fps=60", text
        )
        self.assertIn(
            "zedsrc camera-sn=53553582 camera-resolution=2 camera-fps=60", text
        )
        self.assertIn(f"name=cam{A}", text)
        self.assertIn("name=cam53553582", text)


class StreamStateTest(unittest.TestCase):
    def test_a_quiet_camera_is_a_stop_tagged_with_the_sweep(self) -> None:
        state = _state()
        state.note_step("cycle 3, WRIST 2 (right)", T0 + 15)
        _stream(state, T0 + 2, T0 + 20, A, B)
        _stream(state, T0 + 22, T0 + 26, B)  # A goes quiet after T0+20
        self.assertIsNone(state.poll(T0 + 29, exited=False))
        self.assertEqual(state.poll(T0 + 30, exited=False), "stop")
        stop = state.stops[0]
        self.assertEqual(stop.order, [(A, T0 + 20)])
        self.assertEqual(stop.still_streaming, [B])
        self.assertEqual(stop.step, "cycle 3, WRIST 2 (right)")
        self.assertIs(state.failure, stop)
        self.assertEqual(
            sc.failure_message(state),
            f"Camera {A} stopped streaming during cycle 3, WRIST 2 (right).",
        )
        # Polling again after the failure doesn't record a second stop.
        state.pipeline_started(T0 + 31)
        self.assertIsNone(state.poll(T0 + 32, exited=False))
        self.assertEqual(len(state.stops), 1)

    def test_a_failed_start_is_back_when_every_camera_reports(self) -> None:
        state = _state()
        self.assertEqual(state.poll(T0 + 6, exited=True), "failed")
        state.record_failed_start(T0 + 6)
        state.record_service_restart()
        state.pipeline_started(T0 + 12)
        state.on_report(A, 100, 60.0, T0 + 20)
        self.assertIsNotNone(state.open_stop())
        state.on_report(B, 100, 60.0, T0 + 21)
        stop = state.stops[0]
        self.assertEqual(stop.recovered_at, T0 + 21)
        self.assertEqual(stop.service_restarts, 1)
        self.assertIsNone(state.open_stop())
        # A start that recovers isn't a failure, even at the end.
        state.close()
        self.assertIsNone(state.failure)

    def test_cameras_that_never_all_stream_fail_at_the_deadline(self) -> None:
        state = _state()
        state.note_step("getting ready", T0)
        state.on_report(A, 100, 60.0, T0 + 3)  # B never reports
        self.assertEqual(state.poll(T0 + 13, exited=False), "failed")
        state.record_failed_start(T0 + 13)
        # A later retry is still within its own start timeout at the deadline.
        state.pipeline_started(T0 + sc.START_DEADLINE_S - 10)
        self.assertIsNone(state.poll(T0 + sc.START_DEADLINE_S - 1, exited=False))
        self.assertEqual(state.poll(T0 + sc.START_DEADLINE_S, exited=False), "stop")
        self.assertTrue(state.failure is not None and state.failure.failed_start)
        self.assertEqual(len(state.stops), 1)
        self.assertEqual(
            sc.failure_message(state), "The cameras didn't start streaming."
        )

    def test_not_streaming_at_the_end_is_a_failure(self) -> None:
        state = _state()
        self.assertEqual(state.poll(T0 + 6, exited=True), "failed")
        state.record_failed_start(T0 + 6)
        self.assertIsNone(state.failure)
        state.close()  # the operator stopped the test during the retry
        self.assertIsNotNone(state.failure)

    def test_a_clean_run_is_not_a_failure(self) -> None:
        state = _state()
        _stream(state, T0 + 2, T0 + 60, A, B)
        self.assertIsNone(state.poll(T0 + 61, exited=False))
        state.close()
        self.assertIsNone(state.failure)
        self.assertIsNone(sc.failure_message(state))

    def test_every_third_failed_start_restarts_the_service(self) -> None:
        state = _state()
        self.assertIsNone(state.poll(T0 + 5, exited=False))
        self.assertEqual(state.poll(T0 + 6, exited=True), "failed")
        self.assertFalse(state.record_failed_start(T0 + 6))
        self.assertFalse(state.record_failed_start(T0 + 12))
        self.assertTrue(state.record_failed_start(T0 + 18))
        self.assertFalse(state.record_failed_start(T0 + 24))
        self.assertEqual(len(state.stops), 1)
        self.assertTrue(state.stops[0].failed_start)
        self.assertEqual(state.stops[0].failed_starts, 4)

    def test_no_frames_in_time_is_a_failed_start(self) -> None:
        state = _state()
        self.assertIsNone(state.poll(T0 + 29, exited=False))
        self.assertEqual(state.poll(T0 + 30, exited=False), "failed")

    def test_one_camera_quiet_before_the_other_starts_is_a_failed_start(
        self,
    ) -> None:
        state = _state()
        state.on_report(A, 100, 60.0, T0 + 3)
        self.assertIsNone(state.poll(T0 + 12, exited=False))
        # A has been quiet 10 s while B never started: a failed start, not a stop.
        self.assertEqual(state.poll(T0 + 13, exited=False), "failed")

    def test_a_pipeline_exit_after_streaming_is_a_stop(self) -> None:
        state = _state()
        _stream(state, T0 + 2, T0 + 10, A, B)
        self.assertEqual(state.poll(T0 + 11, exited=True), "stop")

    def test_slow_windows_skip_the_warm_up(self) -> None:
        state = _state()
        state.on_report(A, 50, 30.0, T0 + 2)  # warm-up, ignored
        state.on_report(A, 150, 37.2, T0 + 10)
        state.on_report(A, 270, 60.0, T0 + 12)
        cam = state.cameras[A]
        self.assertEqual(cam.slow, [(T0 + 10, 37.2)])
        self.assertEqual(cam.lowest_fps, 37.2)

    def test_frames_add_up_across_restarts(self) -> None:
        state = _state()
        state.on_report(A, 500, 60.0, T0 + 10)
        state.pipeline_started(T0 + 20)
        state.on_report(A, 300, 60.0, T0 + 30)
        self.assertEqual(state.total_frames(A), 800)

    def test_kernel_errors_are_counted_and_probes_name_devices(self) -> None:
        state = _state()
        gain = "zedx 2-0010: zedx_set_gain: GAIN control error"
        state.on_kernel(T0 - 30, f"zedx 2-0010: zedx_probe: Serial Number : {A}")
        state.on_kernel(T0 - 30, gain)  # history from before the check: ignored
        state.on_kernel(T0 + 5, gain)
        state.on_kernel(T0 + 6, gain)
        state.on_kernel(T0 + 6, "bmi088 2-003b: probe done")
        self.assertEqual(state.devices, {A: "2-0010"})
        err = state.kernel_errors[gain]
        self.assertEqual((err.count, err.first, err.last), (2, T0 + 5, T0 + 6))
        self.assertEqual(len(state.kernel_errors), 1)


class ReportTest(unittest.TestCase):
    def test_clean_run(self) -> None:
        state = _state()
        _stream(state, T0 + 2, T0 + 120, A, B)
        lines = sc.format_report(state, T0 + 121)
        self.assertIn("Streamed 2 cameras at 1920x1200, 60 fps for 2 min 1 s.", lines)
        self.assertIn("No camera issues.", lines)

    def test_stops_slow_frames_and_kernel_errors(self) -> None:
        state = _state()
        state.note_step("cycle 1, WRIST 2 (right)", T0 + 5)
        _stream(state, T0 + 2, T0 + 10, A, B)
        state.on_report(B, 1000, 37.0, T0 + 12)
        self.assertEqual(state.poll(T0 + 22, exited=False), "stop")
        state.on_kernel(T0 + 9, "zedx 2-0010: zedx_set_gain: GAIN control error")
        text = "\n".join(sc.format_report(state, T0 + 60))
        self.assertIn("The stream stopped 1 time:", text)
        self.assertIn(
            f"Arm: cycle 1, WRIST 2 (right). {A} stopped first, then {B} 2 s later.",
            text,
        )
        self.assertIn("The test stopped.", text)
        self.assertIn("Restart the camera service before you use them.", text)
        self.assertNotIn("Still streaming", text)
        self.assertIn(f"{B}: 1 window, lowest 37 fps", text)
        self.assertIn("1 x  zedx 2-0010: zedx_set_gain: GAIN control error", text)
        self.assertNotIn("No camera issues.", text)

    def test_a_failed_start_at_the_end_says_to_restart_the_service(self) -> None:
        state = _state()
        state.poll(T0 + 10, exited=True)
        state.record_failed_start(T0 + 10)
        state.close()
        text = "\n".join(sc.format_report(state, T0 + 50))
        self.assertIn("The cameras didn't start streaming.", text)
        self.assertIn("Not back when the test ended (50 s later)", text)
        self.assertIn("Restart the camera service before you use them.", text)


class StartTest(unittest.TestCase):
    def _check(self, **kw: Any) -> tuple[sc.CameraStreamCheck, list[str]]:
        out: list[str] = []
        kw.setdefault("restart_service", lambda: None)
        return sc.CameraStreamCheck(emit=out.append, **kw), out

    def test_no_gstreamer(self) -> None:
        check, out = self._check(list_devices=lambda: [])
        with patch.object(sc.shutil, "which", return_value=None):
            self.assertFalse(check.start())
        self.assertIn("Camera check off: GStreamer isn't installed", out[-1])
        self.assertIsNone(check.finish())

    def test_no_cameras(self) -> None:
        check, out = self._check(list_devices=lambda: [])
        with patch.object(sc.shutil, "which", return_value="/usr/bin/gst-launch-1.0"):
            self.assertFalse(check.start())
        self.assertEqual(out[-1], "Camera check off: no cameras found.")

    def test_service_restart_fails(self) -> None:
        def fail() -> None:
            raise RuntimeError("sudo: a password is required")

        check, out = self._check(restart_service=fail, list_devices=lambda: [])
        with patch.object(sc.shutil, "which", return_value="/usr/bin/gst-launch-1.0"):
            self.assertFalse(check.start())
        self.assertIn("couldn't restart the camera service", out[-1])

    def test_a_stop_during_the_service_restart_streams_nothing(self) -> None:
        devices = [{"serial": A, "kind": "mono", "model": "ZED_XONE_GS"}]
        check, out = self._check(list_devices=lambda: devices)
        # The panel's Stop lands while start() is restarting the camera service.
        check._restart_service = lambda: check.finish()
        with (
            patch.object(sc.shutil, "which", return_value="/usr/bin/gst-launch-1.0"),
            patch.object(sc, "_element_installed", return_value=True),
            patch.object(sc, "_spawn") as spawn,
        ):
            self.assertFalse(check.start())
        spawn.assert_not_called()
        self.assertFalse(check.running)
        self.assertIsNone(check.finish())
        self.assertIn("stopped before the cameras started streaming", out[-1])

    def test_missing_source_element(self) -> None:
        devices = [{"serial": A, "kind": "mono", "model": "ZED_XONE_GS"}]
        check, out = self._check(list_devices=lambda: devices)
        with (
            patch.object(sc.shutil, "which", return_value="/usr/bin/gst-launch-1.0"),
            patch.object(sc, "_element_installed", return_value=False),
        ):
            self.assertFalse(check.start())
        self.assertIn("zedxonesrc", out[-1])


_FAKE_GST = """#!/bin/sh
# Two healthy reports per camera, then the stream goes quiet (a stall).
for n in 1 2; do
  for cam in %(cams)s; do
    echo "/GstPipeline:pipeline0/GstFPSDisplaySink:cam$cam: last-message = rendered: ${n}20, dropped: 0, current: 60.00, average: 60.00"
  done
  sleep 0.05
done
exec sleep 60
"""

_FAKE_DMESG = """#!/bin/sh
echo "$(date -u +%Y-%m-%dT%H:%M:%S),000000+00:00 zedx 2-0010: zedx_set_gain: GAIN control error"
exec sleep 60
"""


@unittest.skipIf(os.name != "posix", "needs a POSIX shell")
class WatchdogEndToEndTest(unittest.TestCase):
    def test_a_stall_fails_the_check_without_a_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Resolved: the report is saved without following directory links,
            # and macOS's temp folder sits behind one.
            tmp = str(Path(tmp_dir).resolve())
            bin_dir = Path(tmp, "bin")
            bin_dir.mkdir()
            for name, body in (
                ("gst-launch-1.0", _FAKE_GST % {"cams": f"{A} {B}"}),
                ("dmesg", _FAKE_DMESG),
            ):
                path = bin_dir / name
                path.write_text(body)
                path.chmod(0o755)
            restarts: list[float] = []
            out: list[str] = []
            devices = [
                {"serial": A, "kind": "mono", "model": "ZED_XONE_GS"},
                {"serial": B, "kind": "mono", "model": "ZED_XONE_GS"},
            ]
            check = sc.CameraStreamCheck(
                restart_service=lambda: restarts.append(time.time()),
                list_devices=lambda: devices,
                out_dir=Path(tmp, "captures"),
                emit=out.append,
            )
            with (
                patch.dict(os.environ, {"PATH": f"{bin_dir}:{os.environ['PATH']}"}),
                patch.object(sc, "_element_installed", return_value=True),
                patch.object(sc, "STALL_S", 0.4),
                patch.object(sc, "_TICK_S", 0.05),
                patch.object(sc, "WARMUP_S", 0.0),
            ):
                self.assertTrue(check.start())
                check.note_step("cycle 1, WRIST 2 (left)")
                deadline = time.time() + 10
                while check.failure is None and time.time() < deadline:
                    time.sleep(0.05)
                failure = check.failure
                time.sleep(0.3)  # the failed check doesn't restart anything
                lines = check.finish()
                self.assertEqual(check.finish(), lines)  # idempotent
            assert lines is not None
            text = "\n".join(lines)
            # The restart before streaming, and none for the stall.
            self.assertEqual(len(restarts), 1)
            self.assertEqual(
                failure, f"Camera {A} stopped streaming during cycle 1, WRIST 2 (left)."
            )
            self.assertIn(f"Camera check failed: {failure}", out)
            self.assertIn("The stream stopped", text)
            self.assertIn("The test stopped.", text)
            self.assertIn("Arm: cycle 1, WRIST 2 (left).", text)
            self.assertIn("zedx_set_gain: GAIN control error", text)
            saved = list(Path(tmp, "captures").glob("cameras_*.txt"))
            self.assertEqual(len(saved), 1)
            self.assertIn("=== CAMERA CHECK ===", saved[0].read_text())


class _FakeCheck:
    """Records the ROM test's calls in order, sharing a timeline."""

    timeline: list[str]
    # Set to fail the check: before finish() (a camera stop the soak sees) or
    # only from finish() on (cameras not streaming at the end).
    fail_with: str | None = None
    fail_at_finish = False

    def __init__(self) -> None:
        self.notes: list[str] = []
        self.finished = False
        self.running = True
        _FakeCheck.instance = self

    @property
    def failure(self) -> str | None:
        if self.fail_at_finish and not self.finished:
            return None
        return self.fail_with

    def start(self) -> bool:
        self.timeline.append("camera start")
        return True

    def note_step(self, label: str) -> None:
        self.notes.append(label)

    def finish(self) -> list[str]:
        # Idempotent, like the real check: only the first call reports.
        self.finished = True
        if "camera report" not in self.timeline:
            self.timeline.append("camera report")
        return []


class _Robot:
    corrected_motors: set = set()

    def add_state_listener(self, _listener) -> None:
        pass

    def remove_state_listener(self, _listener) -> None:
        pass

    limp = None

    async def enable(self) -> None:
        pass

    async def get_positions(self) -> tuple[Any, Any]:
        return np.zeros(rom.NUM_JOINTS), np.zeros(rom.NUM_JOINTS)

    async def get_torques(self) -> tuple[Any, Any]:
        return np.zeros(rom.NUM_JOINTS), np.zeros(rom.NUM_JOINTS)

    async def motion_control(self, left: Any, right: Any) -> None:
        pass

    def set_payload(self, *_: Any) -> None:
        pass

    async def disconnect(self) -> None:
        pass

    async def disable(self) -> None:
        pass


class RomReportsCamerasTest(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        _FakeCheck.fail_with = None
        _FakeCheck.fail_at_finish = False

    async def _run(self, cycle: Any, **kw: Any) -> list[str]:
        timeline: list[str] = []
        _FakeCheck.timeline = timeline

        async def no_wait(*_: Any, **__: Any) -> None:
            pass

        async def home(*_: Any, **__: Any) -> Any:
            timeline.append("return home")
            return np.zeros(rom.NUM_JOINTS), np.zeros(rom.NUM_JOINTS)

        async def grip(_robot: Any, left_q: Any, right_q: Any, *_: Any) -> Any:
            return left_q, right_q

        async def all_joints(_channel: str, joints: Any) -> set[Joint]:
            return set(joints)

        async def no_hold(*_: Any, **__: Any) -> dict[str, float]:
            return {}

        with (
            patch.object(sc, "CameraStreamCheck", _FakeCheck),
            patch.object(rom, "resolve_gripper", return_value="parallel"),
            patch.object(rom, "probe_bus_joints", all_joints),
            patch.object(rom, "Axol", lambda **_: _Robot()),
            patch.object(rom, "sweep_unchecked", no_wait),
            patch.object(rom, "_confirm", no_wait),
            patch.object(rom, "move_grippers", grip),
            patch.object(rom, "hold_pose", no_wait),
            patch.object(rom, "measure_grip_hold", no_hold),
            patch.object(rom, "run_rom_cycle", cycle),
            patch.object(rom, "return_home", home),
            patch.object(rom, "sweep_to_target", home),
            patch("builtins.print"),
        ):
            await rom.run_axol(capture=False, payload_kg=0.0, camera_check=True, **kw)
        return timeline

    async def test_stop_reports_before_returning_home(self) -> None:
        async def cycle(_robot: Any, left_q: Any, right_q: Any, **kw: Any) -> Any:
            kw["on_step"]("WRIST 2 (right)")
            raise asyncio.CancelledError  # the panel's Stop (SIGINT)

        timeline = await self._run(cycle)
        self.assertEqual(timeline, ["camera start", "camera report", "return home"])
        self.assertIn("cycle 1, WRIST 2 (right)", _FakeCheck.instance.notes)

    async def test_finished_soak_reports_before_returning_home(self) -> None:
        async def cycle(_robot: Any, left_q: Any, right_q: Any, **_: Any) -> Any:
            return left_q, right_q

        timeline = await self._run(cycle, duration_min=1e-9)
        self.assertEqual(timeline, ["camera start", "camera report", "return home"])

    async def test_an_error_still_reports(self) -> None:
        async def cycle(*_: Any, **__: Any) -> Any:
            raise rom.CoreLimp("fault")

        timeline = await self._run(cycle)
        self.assertEqual(timeline, ["camera start", "camera report"])

    async def test_a_camera_stop_ends_the_soak_and_fails_the_run(self) -> None:
        sweeps: list[str] = []

        async def cycle(_robot: Any, left_q: Any, right_q: Any, **_: Any) -> Any:
            sweeps.append("cycle")
            _FakeCheck.fail_with = "Camera 1 stopped streaming during cycle 1."
            await asyncio.sleep(3600)  # the camera watch cancels the sweep

        with self.assertRaises(SystemExit) as raised:
            await asyncio.wait_for(self._run(cycle), timeout=10)
        self.assertIn("Test failed: Camera 1 stopped streaming", str(raised.exception))
        self.assertEqual(sweeps, ["cycle"])
        self.assertEqual(
            _FakeCheck.timeline, ["camera start", "camera report", "return home"]
        )

    async def test_a_stopped_run_with_a_failed_check_still_fails(self) -> None:
        async def cycle(*_: Any, **__: Any) -> Any:
            raise asyncio.CancelledError  # the panel's Stop (SIGINT)

        _FakeCheck.fail_with = "The cameras didn't start streaming."
        _FakeCheck.fail_at_finish = True
        with self.assertRaises(SystemExit) as raised:
            await self._run(cycle)
        self.assertIn("The cameras didn't start streaming.", str(raised.exception))


class CliTest(unittest.TestCase):
    def _kwargs(self, argv: list[str]) -> dict[str, Any]:
        seen: dict[str, Any] = {}

        async def fake_run_axol(**kwargs: Any) -> None:
            seen.update(kwargs)

        with patch.object(rom, "run_axol", fake_run_axol):
            rom.main(argv)
        return seen

    def test_on_by_default(self) -> None:
        self.assertTrue(self._kwargs([])["camera_check"])

    def test_flag_turns_it_off(self) -> None:
        self.assertFalse(self._kwargs(["--no-camera-check"])["camera_check"])


if __name__ == "__main__":
    unittest.main()
