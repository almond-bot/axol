from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from almond_axol.cli import provision


class ProvisionSafetyTest(unittest.TestCase):
    def test_upgrade_scrubs_only_exact_legacy_can_root_references(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unsafe_unit = root / "axol-can-up.service"
            safe_unit = root / "unrelated.service"
            unsafe_unit.write_text(
                "[Service]\nExecStart=/bin/bash /home/operator/.almond/can/startup.sh\n"
            )
            safe_content = (
                "[Service]\nExecStart=/bin/bash /etc/almond-axol/can/startup.sh\n"
            )
            safe_unit.write_text(safe_content)
            legacy_cron = (
                "@reboot /root/.almond/can/startup_mantis.sh\n"
                "@reboot /home/operator/bin/backup\n"
            )

            calls: list[tuple[list[str], dict[str, object]]] = []

            def run_root(
                command: list[str], **kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                calls.append((command, kwargs))
                if command == ["env", "LC_ALL=C", "crontab", "-l"]:
                    return subprocess.CompletedProcess(command, 0, legacy_cron, "")
                return subprocess.CompletedProcess(command, 0, "", "")

            output = io.StringIO()
            with (
                patch.object(
                    provision.shutil, "which", return_value="/usr/bin/crontab"
                ),
                patch.object(
                    provision,
                    "_LEGACY_CAN_UNIT_FILES",
                    (unsafe_unit, safe_unit),
                ),
                patch.object(provision, "run_root", side_effect=run_root),
                contextlib.redirect_stdout(output),
            ):
                self.assertTrue(provision._neutralize_legacy_can_root_execution())

            crontab_write = next(
                kwargs["input_text"]
                for command, kwargs in calls
                if command == ["crontab", "-"]
            )
            self.assertEqual(crontab_write, "@reboot /home/operator/bin/backup\n")
            self.assertIn(
                (["systemctl", "stop", unsafe_unit.name], {"check": True}),
                calls,
            )
            self.assertIn(
                (["systemctl", "disable", unsafe_unit.name], {"check": True}),
                calls,
            )
            self.assertIn((["rm", "-f", str(unsafe_unit)], {"check": True}), calls)
            self.assertNotIn((["rm", "-f", str(safe_unit)], {"check": True}), calls)
            self.assertEqual(safe_unit.read_text(), safe_content)
            self.assertIn("Run `axol can.setup`", output.getvalue())
            self.assertNotIn("sudo axol", output.getvalue())

    def test_safe_cron_and_unit_are_left_untouched_without_warning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            safe_unit = Path(directory) / "axol-can-up.service"
            safe_unit.write_text(
                "[Service]\nExecStart=/bin/bash /etc/almond-axol/can/startup.sh\n"
            )
            current = subprocess.CompletedProcess(
                ["env", "LC_ALL=C", "crontab", "-l"],
                0,
                "@reboot /home/operator/bin/backup\n",
                "",
            )
            output = io.StringIO()
            with (
                patch.object(
                    provision.shutil, "which", return_value="/usr/bin/crontab"
                ),
                patch.object(provision, "_LEGACY_CAN_UNIT_FILES", (safe_unit,)),
                patch.object(provision, "run_root", return_value=current) as run_root,
                contextlib.redirect_stdout(output),
            ):
                self.assertFalse(provision._neutralize_legacy_can_root_execution())

            run_root.assert_called_once_with(["env", "LC_ALL=C", "crontab", "-l"])
            self.assertEqual(output.getvalue(), "")

    def test_unit_shutdown_failure_aborts_before_any_reference_is_removed(
        self,
    ) -> None:
        for failed_action in ("stop", "disable"):
            with (
                self.subTest(failed_action=failed_action),
                tempfile.TemporaryDirectory() as directory,
            ):
                unsafe_unit = Path(directory) / "axol-can-up.service"
                unsafe_unit.write_text(
                    "[Service]\n"
                    "ExecStart=/bin/bash /home/operator/.almond/can/startup.sh\n"
                )
                legacy_cron = "@reboot /root/.almond/can/startup_mantis.sh\n"
                calls: list[tuple[list[str], dict[str, object]]] = []

                def run_root(
                    command: list[str], **kwargs: object
                ) -> subprocess.CompletedProcess[str]:
                    calls.append((command, kwargs))
                    if command == ["env", "LC_ALL=C", "crontab", "-l"]:
                        return subprocess.CompletedProcess(command, 0, legacy_cron, "")
                    if command == ["systemctl", failed_action, unsafe_unit.name]:
                        raise RuntimeError(
                            f"`systemctl` failed: {failed_action} denied"
                        )
                    return subprocess.CompletedProcess(command, 0, "", "")

                output = io.StringIO()
                with (
                    patch.object(
                        provision.shutil, "which", return_value="/usr/bin/crontab"
                    ),
                    patch.object(provision, "_LEGACY_CAN_UNIT_FILES", (unsafe_unit,)),
                    patch.object(provision, "run_root", side_effect=run_root),
                    contextlib.redirect_stdout(output),
                    self.assertRaisesRegex(RuntimeError, f"{failed_action} denied"),
                ):
                    provision._neutralize_legacy_can_root_execution()

                mutations = (
                    ["crontab", "-"],
                    ["rm", "-f", str(unsafe_unit)],
                )
                self.assertFalse(any(command in mutations for command, _ in calls))
                self.assertTrue(unsafe_unit.exists())
                self.assertEqual(output.getvalue(), "")

    def test_localized_host_uses_c_locale_for_no_crontab_diagnostic(self) -> None:
        no_crontab = subprocess.CompletedProcess(
            ["env", "LC_ALL=C", "crontab", "-l"],
            1,
            "",
            "no crontab for root\n",
        )
        output = io.StringIO()
        with (
            patch.object(provision.shutil, "which", return_value="/usr/bin/crontab"),
            patch.object(provision, "_LEGACY_CAN_UNIT_FILES", ()),
            patch.object(provision, "run_root", return_value=no_crontab) as run_root,
            contextlib.redirect_stdout(output),
        ):
            self.assertFalse(provision._neutralize_legacy_can_root_execution())

        run_root.assert_called_once_with(["env", "LC_ALL=C", "crontab", "-l"])
        self.assertEqual(output.getvalue(), "")

    def test_migration_failure_aborts_before_best_effort_steps(self) -> None:
        with (
            patch.object(provision.os, "geteuid", return_value=0),
            patch.object(
                provision, "host_update_lock", return_value=contextlib.nullcontext()
            ),
            patch.object(
                provision,
                "_neutralize_legacy_can_root_execution",
                side_effect=RuntimeError("crontab unreadable"),
            ),
            patch.object(provision, "_step") as step,
            self.assertRaisesRegex(RuntimeError, "crontab unreadable"),
        ):
            provision.run()
        step.assert_not_called()

    def _run_with_failures(
        self,
        failing: set[str],
        *,
        under_serve: bool = False,
        clock: Callable[[], float] | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[list[str], SystemExit | None, str]:
        """Run provision with every step stubbed; ``failing`` steps raise.

        Stdout lines (the required-phase marker) are recorded in ``attempted``
        as ``"stdout: <line>"`` where they fall between the steps.
        """
        attempted: list[str] = []

        def step(label: str) -> None:
            attempted.append(label)
            if label in failing:
                raise RuntimeError(f"{label} failed")

        class _Stdout(io.StringIO):
            def write(self, text: str) -> int:
                if text.strip():
                    attempted.append(f"stdout: {text.strip()}")
                return len(text)

        def stub(label: str) -> Mock:
            return Mock(side_effect=lambda *_, **__: step(label))

        stderr = io.StringIO()
        with contextlib.ExitStack() as stack:
            zed_sdk = stack.enter_context(tempfile.TemporaryDirectory())
            for target, name, value in (
                (provision.os, "geteuid", Mock(return_value=0)),
                (
                    provision,
                    "host_update_lock",
                    Mock(return_value=contextlib.nullcontext()),
                ),
                (provision, "_neutralize_legacy_can_root_execution", Mock()),
                (provision, "_ZED_SDK", Path(zed_sdk)),
                (provision, "privileged_service_active", Mock(return_value=False)),
                (provision, "spawned_by_serve", Mock(return_value=under_serve)),
                (provision.adb, "install", stub("adb")),
                (provision.tracker_install, "run", stub("tracker")),
                (provision.zed_driver, "ensure_driver", stub("driver")),
                (provision.zed_sdk, "ensure", stub("sdk")),
                (provision.gyro, "install", stub("gyro")),
                (provision.rtprio, "install", stub("rtprio")),
                (provision.can_purge, "install", stub("can-purge")),
                (provision.zed_install, "run", stub("pyzed")),
                (
                    provision.zed_calibration,
                    "share_calibration_files",
                    stub("calibration"),
                ),
                (provision.gst_install, "run", stub("gst")),
                (provision.gst_build_zed, "run", stub("gst-build")),
                (provision.zed_depth_model, "ensure", stub("depth-model")),
                (provision.servo_gpu, "run", stub("servo-gpu")),
                (provision.rt_install, "run", stub("rt")),
                (provision.web_install, "run", stub("web")),
                (provision, "_warm_ik", stub("ik-warm")),
                (provision.shared_install, "share", stub("share")),
                (provision, "tune_host", stub("tuning")),
            ):
                stack.enter_context(patch.object(target, name, value))
            if clock is not None:
                stack.enter_context(
                    patch.object(provision, "time", SimpleNamespace(monotonic=clock))
                )
            stack.enter_context(patch.dict(provision.os.environ, env or {}))
            if not env:
                provision.os.environ.pop(provision.OPTIONAL_BUDGET_ENV, None)
            stack.enter_context(contextlib.redirect_stderr(stderr))
            stack.enter_context(contextlib.redirect_stdout(_Stdout()))
            try:
                provision.run()
            except SystemExit as exc:
                return attempted, exc, stderr.getvalue()
        return attempted, None, stderr.getvalue()

    def test_step_failures_are_aggregated_after_all_repairs_are_attempted(self) -> None:
        attempted, exc, stderr = self._run_with_failures({"tracker", "pyzed"})

        self.assertEqual(
            attempted,
            [
                # Required first, so a slow optional step can't starve them.
                "rt",
                "web",
                "ik-warm",
                "share",
                f"stdout: {provision.REQUIRED_DONE_LINE}",
                "adb",
                "gyro",
                "rtprio",
                "can-purge",
                "tracker",
                "driver",
                "sdk",
                "pyzed",
                "calibration",
                "gst",
                "gst-build",
                "depth-model",
                "servo-gpu",
                "share",
                "tuning",
            ],
        )
        # Only optional features failed: the dedicated exit code lets the
        # installer finish onto the new release with a warning.
        assert exc is not None
        self.assertEqual(exc.code, provision.OPTIONAL_STEPS_FAILED_EXIT)
        last_line = stderr.strip().splitlines()[-1]
        self.assertTrue(last_line.startswith("Optional provisioning steps failed"))
        self.assertIn("Lighthouse tracking (tracker.install)", last_line)
        self.assertIn("pyzed (zed.install)", last_line)
        self.assertNotIn("GStreamer + PyGObject", last_line)

    def test_optional_failures_inside_serve_succeed_with_a_warning(self) -> None:
        # Every released self-updater stays on old code on any non-zero exit.
        _attempted, exc, stderr = self._run_with_failures(
            {"tracker", "gst-build"}, under_serve=True
        )

        self.assertIsNone(exc)
        self.assertIn(provision.OPTIONAL_FAILURE_PREFIX, stderr)
        self.assertIn("patched zed-gstreamer plugins (gst.build-zed)", stderr)

    def test_realtime_core_failure_fails_the_command(self) -> None:
        for under_serve in (False, True):
            with self.subTest(under_serve=under_serve):
                _attempted, exc, _stderr = self._run_with_failures(
                    {"rt", "gst-build"}, under_serve=under_serve
                )
                assert exc is not None
                message = str(exc.code)
                self.assertTrue(message.startswith("Provisioning failed for: "))
                self.assertIn("axol-rt realtime core (rt.install)", message)

    def test_no_required_done_line_when_the_core_failed(self) -> None:
        attempted, _exc, _stderr = self._run_with_failures({"rt"})

        self.assertNotIn(f"stdout: {provision.REQUIRED_DONE_LINE}", attempted)
        # Every other step still has its chance.
        self.assertIn("depth-model", attempted)

    def test_slow_steps_do_not_start_past_the_callers_budget(self) -> None:
        # Each step takes 10 min on this clock; the updater gave the optional
        # steps 30 min (less the start margin).
        ticks = iter(range(0, 10_000, 600))
        attempted, exc, stderr = self._run_with_failures(
            set(),
            under_serve=True,
            clock=lambda: float(next(ticks)),
            env={provision.OPTIONAL_BUDGET_ENV: str(30 * 60)},
        )

        self.assertIsNone(exc)
        self.assertIn("rt", attempted)
        self.assertNotIn("servo-gpu", attempted)
        last_line = stderr.strip().splitlines()[-1]
        self.assertTrue(last_line.startswith(provision.OPTIONAL_FAILURE_PREFIX))
        self.assertIn(
            "visual servo GPU environment (servo.gpu) (not started, out of time)",
            last_line,
        )
        self.assertEqual(attempted[-2:], ["share", "tuning"])

    def test_an_older_updater_leaves_the_long_steps_to_the_next_start(self) -> None:
        attempted, exc, stderr = self._run_with_failures(set(), under_serve=True)

        self.assertIsNone(exc)
        self.assertIn("pyzed", attempted)
        for label in ("sdk", "depth-model", "servo-gpu"):
            self.assertNotIn(label, attempted)
        self.assertIn("ZED SDK (zed.sdk) (not started, out of time)", stderr)

    def test_an_operator_run_has_no_budget(self) -> None:
        ticks = iter(range(0, 100_000, 3600))
        attempted, exc, _stderr = self._run_with_failures(
            set(), clock=lambda: float(next(ticks))
        )

        self.assertIsNone(exc)
        self.assertIn("servo-gpu", attempted)

    def test_an_older_updater_gets_its_whole_run_limit(self) -> None:
        # A released updater sets no budget and kills the run at 35 min.
        started = 1000.0
        with (
            patch.dict(provision.os.environ, {}, clear=False),
            patch.object(provision, "spawned_by_serve", return_value=True),
        ):
            provision.os.environ.pop(provision.OPTIONAL_BUDGET_ENV, None)
            deadline = provision._optional_deadline(started)
        assert deadline is not None
        self.assertLess(deadline, started + 35 * 60)
        with patch.object(provision, "spawned_by_serve", return_value=False):
            self.assertIsNone(provision._optional_deadline(started))

    def test_realtime_core_failure_names_every_failed_step(self) -> None:
        _attempted, exc, _stderr = self._run_with_failures({"rt", "gst-build"})

        assert exc is not None
        message = str(exc.code)
        self.assertTrue(message.startswith("Provisioning failed for: "))
        self.assertIn("axol-rt realtime core (rt.install)", message)
        self.assertIn("patched zed-gstreamer plugins (gst.build-zed)", message)


class ProvisionEscalationTest(unittest.TestCase):
    def _holder(self, ready: str) -> Mock:
        holder = Mock()
        holder.stdout.readline.return_value = ready
        return holder

    def test_operator_run_keeps_steps_unprivileged_behind_a_sudo_lock(self) -> None:
        events: list[str] = []
        holder = self._holder("locked\n")
        holder.stdin.close.side_effect = lambda: events.append("released")
        with (
            patch.object(provision.os, "geteuid", return_value=1000),
            patch.object(provision, "prime_sudo", return_value=True),
            patch.object(provision.subprocess, "Popen", return_value=holder) as popen,
            patch.object(provision, "host_update_lock") as direct_lock,
            patch.object(
                provision, "_run_locked", side_effect=lambda: events.append("steps")
            ),
        ):
            provision.run()

        self.assertEqual(events, ["steps", "released"])
        self.assertEqual(
            popen.call_args.args[0],
            [
                "sudo",
                "-n",
                provision.sys.executable,
                "-m",
                "almond_axol.utils.host_update_lock",
            ],
        )
        holder.wait.assert_called_once_with()
        direct_lock.assert_not_called()

    def test_holder_failure_stops_before_any_step(self) -> None:
        holder = self._holder("")
        with (
            patch.object(provision.os, "geteuid", return_value=1000),
            patch.object(provision, "prime_sudo", return_value=True),
            patch.object(provision.subprocess, "Popen", return_value=holder),
            patch.object(provision, "_run_locked") as locked,
            self.assertRaisesRegex(SystemExit, "lock holder did not start"),
        ):
            provision.run()
        locked.assert_not_called()
        holder.stdin.close.assert_called_once_with()

    def test_operator_without_sudo_gets_a_message_not_a_traceback(self) -> None:
        with (
            patch.object(provision.os, "geteuid", return_value=1000),
            patch.object(provision, "prime_sudo", return_value=False),
            patch.object(provision.subprocess, "Popen") as popen,
            patch.object(provision, "_run_locked") as locked,
            self.assertRaisesRegex(SystemExit, "needs sudo"),
        ):
            provision.run()
        popen.assert_not_called()
        locked.assert_not_called()

    def test_lock_contention_is_reported_without_a_traceback(self) -> None:
        with (
            patch.object(provision.os, "geteuid", return_value=0),
            patch.object(
                provision,
                "host_update_lock",
                side_effect=provision.HostUpdateLockError("another transaction"),
            ),
            patch.object(provision, "_run_locked") as locked,
            self.assertRaisesRegex(SystemExit, "another transaction"),
        ):
            provision.run()
        locked.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class HostTuningTest(unittest.TestCase):
    """`axol provision` is the only command a host needs, Jetson or not."""

    def test_boot_runs_only_the_tuning_without_the_update_lock(self) -> None:
        with (
            patch.object(provision, "tune_host") as tune,
            patch.object(provision, "host_update_lock") as lock,
            patch.object(provision, "_sudo_held_update_lock") as sudo_lock,
            patch.object(provision, "_run_locked") as locked,
        ):
            provision.run(SimpleNamespace(boot=True))
        tune.assert_called_once()
        lock.assert_not_called()
        sudo_lock.assert_not_called()
        locked.assert_not_called()

    def test_inside_serve_the_tuning_is_left_to_the_unit(self) -> None:
        # The self-updater's provision can overlap a robot session; the
        # restart it ends with runs the unit's ExecStartPre tuning anyway.
        with (
            patch.object(provision.os, "geteuid", return_value=0),
            patch.object(
                provision, "host_update_lock", return_value=contextlib.nullcontext()
            ),
            patch.object(provision, "_neutralize_legacy_can_root_execution"),
            patch.object(provision, "_step", return_value=True) as step,
            patch.object(provision, "privileged_service_active", return_value=True),
            patch.object(provision, "tune_host") as tune,
        ):
            provision.run()
        labels = [c.args[0] for c in step.call_args_list]
        self.assertFalse(any(label.startswith("host tuning") for label in labels))
        tune.assert_not_called()

    def test_jetson_hosts_get_the_realtime_tuning(self) -> None:
        with (
            patch.object(provision.jetson, "_is_jetson", return_value=True),
            patch.object(
                provision.jetson,
                "host_model",
                return_value="NVIDIA Jetson AGX Thor Developer Kit",
            ),
            patch.object(provision.jetson, "pin_realtime_clocks") as pin,
            self.assertLogs(provision._logger, "INFO") as logs,
        ):
            provision.tune_host(interactive=False)
        pin.assert_called_once_with(interactive=False)
        self.assertIn("AGX Thor", logs.output[0])
        self.assertIn("core layout:", logs.output[-1])

    def test_other_hosts_are_left_alone(self) -> None:
        with (
            patch.object(provision.jetson, "_is_jetson", return_value=False),
            patch.object(
                provision.jetson,
                "host_model",
                return_value="Raspberry Pi 5 Model B Rev 1.0",
            ),
            patch.object(provision.jetson, "pin_realtime_clocks") as pin,
            self.assertLogs(provision._logger, "INFO") as logs,
        ):
            provision.tune_host()
        pin.assert_not_called()
        self.assertIn("no Jetson tuning", logs.output[0])

    def test_jetson_setup_is_an_alias_of_the_boot_tuning(self) -> None:
        from almond_axol.cli.jetson import setup as jetson_setup

        with patch.object(provision, "tune_host") as tune:
            jetson_setup.run()
        tune.assert_called_once_with(interactive=True)

    def test_installer_leaves_tuning_to_provision_and_the_unit(self) -> None:
        script = (
            Path(__file__).resolve().parents[1] / "web" / "app" / "public" / "install"
        ).read_text()
        self.assertIn("ExecStartPre=-${BIN_DIR}/axol provision --boot", script)
        self.assertIn("After=network-online.target nvpmodel.service", script)
        # No separate operator/installer step any more.
        self.assertNotIn("axol jetson.setup", script)
