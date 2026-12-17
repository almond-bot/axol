"""Arm buses on direct CAN interfaces (``axol can.setup --left/--right``)."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from almond_axol.cli import motor
from almond_axol.cli.can import setup


def _quiet() -> contextlib.AbstractContextManager[object]:
    return contextlib.redirect_stdout(io.StringIO())


class DirectListTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.list_file = self.dir / "direct_interfaces"

    def test_missing_list_is_empty(self) -> None:
        self.assertEqual(setup.direct_channels(self.list_file), ())

    def test_list_keeps_valid_names_in_order_once(self) -> None:
        self.list_file.write_text(
            "# comment\ncan1\n  can0 \n\ncan1\nbad name\n$(reboot)\nwaytoolonginterface0\n"
        )
        self.assertEqual(setup.direct_channels(self.list_file), ("can1", "can0"))


class StartupScriptTest(unittest.TestCase):
    """The generated bring-up script configures the listed direct interfaces."""

    def _script(self, list_file: Path) -> str:
        installed = ""

        def run_root(command: list[str], **_kwargs: object) -> SimpleNamespace:
            nonlocal installed
            if command[:2] == ["install", "-o"]:
                installed = Path(command[-2]).read_text()
            return SimpleNamespace(stdout="")

        with (
            patch.object(setup, "CAN_DIRECT_LIST", list_file),
            patch.object(setup, "_ensure_root_lock_file"),
            patch.object(setup, "run_root", side_effect=run_root),
            _quiet(),
        ):
            setup._write_cron_script()
        return installed

    def test_script_passes_bash_syntax_check(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".sh") as script:
            script.write(self._script(Path("/etc/almond-axol/can/direct_interfaces")))
            script.flush()
            checked = subprocess.run(
                ["bash", "-n", script.name], capture_output=True, text=True
            )
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_script_brings_up_each_present_listed_interface(self) -> None:
        work = Path(tempfile.mkdtemp())
        list_file = work / "direct_interfaces"
        list_file.write_text("# arms\ncan0\nbad;name\ncan7\ncan1")  # no final newline
        script = self._script(list_file)
        # Run it as an unprivileged test: point the root lock files at scratch
        # files and put a fake `ip` first on PATH that logs its arguments.
        for lock in (setup._GLOBAL_LOCK_FILE, setup._AXOL_PROFILE.lock_file):
            scratch_lock = work / lock.name
            scratch_lock.touch()
            script = script.replace(str(lock), str(scratch_lock))
        bin_dir = work / "bin"
        bin_dir.mkdir()
        log = work / "ip.log"
        fake_ip = bin_dir / "ip"
        fake_ip.write_text(
            "#!/bin/bash\n"
            f'echo "$*" >> "{log}"\n'
            # Only can0 and can1 exist; every hub/wheel/chest name is absent.
            'if [ "$1 $2" = "link show" ]; then\n'
            '  case "$3" in can0|can1) exit 0 ;; *) exit 1 ;; esac\n'
            "fi\n"
        )
        fake_ip.chmod(0o755)
        script_path = work / "startup.sh"
        script_path.write_text(script)
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
        ran = subprocess.run(
            ["bash", str(script_path)], capture_output=True, text=True, env=env
        )
        self.assertEqual(ran.returncode, 0, ran.stderr)
        calls = log.read_text().splitlines()
        for name in ("can0", "can1"):
            self.assertIn(f"link set {name} type can bitrate {setup._BITRATE}", calls)
            self.assertIn(f"link set {name} txqueuelen {setup._TXQUEUELEN}", calls)
            self.assertIn(f"link set {name} up", calls)
        self.assertIn("can7 not present", ran.stdout)
        self.assertFalse(any("bad" in line for line in calls))

    def test_only_down_leaves_a_live_direct_interface_alone(self) -> None:
        work = Path(tempfile.mkdtemp())
        list_file = work / "direct_interfaces"
        list_file.write_text("can0\ncan1\n")
        script = self._script(list_file)
        for lock in (setup._GLOBAL_LOCK_FILE, setup._AXOL_PROFILE.lock_file):
            scratch_lock = work / lock.name
            scratch_lock.touch()
            script = script.replace(str(lock), str(scratch_lock))
        # can0 is up (IFF_UP set), can1 is down.
        net = work / "net"
        for name, flags in (("can0", "0x1003"), ("can1", "0x1002")):
            (net / name).mkdir(parents=True)
            (net / name / "flags").write_text(flags)
        script = script.replace("/sys/class/net/", f"{net}/")
        bin_dir = work / "bin"
        bin_dir.mkdir()
        log = work / "ip.log"
        fake_ip = bin_dir / "ip"
        fake_ip.write_text(
            "#!/bin/bash\n"
            f'echo "$*" >> "{log}"\n'
            'if [ "$1 $2" = "link show" ]; then\n'
            '  case "$3" in can0|can1) exit 0 ;; *) exit 1 ;; esac\n'
            "fi\n"
        )
        fake_ip.chmod(0o755)
        script_path = work / "startup.sh"
        script_path.write_text(script)
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
        ran = subprocess.run(
            ["bash", str(script_path), "--only-down"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(ran.returncode, 0, ran.stderr)
        calls = log.read_text().splitlines()
        self.assertFalse(any(line.startswith("link set can0") for line in calls))
        self.assertIn("can0 already up", ran.stdout)
        self.assertIn("link set can1 up", calls)


class ValidateDirectChannelTest(unittest.TestCase):
    def test_hub_names_are_refused(self) -> None:
        for name in (setup.CAN_LEFT, setup.CAN_RIGHT, setup.CAN_MANTIS_LEFT):
            with self.assertRaisesRegex(ValueError, "without --left or --right"):
                setup._validate_direct_channel(name)

    def test_invalid_name_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a valid"):
            setup._validate_direct_channel("can0; reboot")

    def test_missing_interface_lists_the_alternatives(self) -> None:
        with (
            patch.object(setup, "_is_can_interface", side_effect=lambda n: n == "can1"),
            patch.object(setup, "_JETSON_RELEASE", Path("/nonexistent")),
            patch.object(Path, "glob", return_value=[Path("/sys/class/net/can1")]),
        ):
            with self.assertRaisesRegex(ValueError, "can0 not found.*can1"):
                setup._validate_direct_channel("can0")

    def test_jetson_loads_its_can_driver_before_giving_up(self) -> None:
        loaded: list[list[str]] = []
        present = {"can0": False}

        def run_root(command: list[str], **_kwargs: object) -> None:
            loaded.append(command)
            present["can0"] = True

        release = Path(tempfile.mkdtemp()) / "nv_tegra_release"
        release.touch()
        with (
            patch.object(setup, "_is_can_interface", side_effect=lambda n: present[n]),
            patch.object(setup, "_JETSON_RELEASE", release),
            patch.object(setup, "run_root", side_effect=run_root),
            patch.object(setup, "_interface_usb_device_identity", return_value=None),
        ):
            self.assertEqual(setup._validate_direct_channel("can0"), "can0")
        self.assertEqual(loaded, [["modprobe", "mttcan"]])

    def test_a_configured_hub_channel_under_a_kernel_name_is_refused(self) -> None:
        with (
            patch.object(setup, "_is_can_interface", return_value=True),
            patch.object(
                setup, "_interface_usb_device_identity", return_value=("1-1", "HUB")
            ),
            patch.object(
                setup,
                "_configured_profile_usb_serials",
                return_value={"axol": "HUB", "mantis": None},
            ),
        ):
            with self.assertRaisesRegex(ValueError, "belongs to the Axol"):
                setup._validate_direct_channel("can0")


class RememberDirectChannelsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.list_file = self.dir / "direct_interfaces"
        self.script = self.dir / "startup.sh"
        self.published: dict[Path, str] = {}

        def publish(path: Path, content: str, **_kwargs: object) -> None:
            self.published[path] = content
            path.write_text(content)

        def write_script(*_args: object) -> None:
            self.script.write_text(f"reads {self.list_file}\n")

        self.patches = [
            patch.object(setup, "CAN_DIRECT_LIST", self.list_file),
            patch.object(setup, "CAN_BRINGUP_SCRIPT", self.script),
            patch.object(setup, "_CRON_SCRIPT", self.script),
            patch.object(setup, "_publish_privileged_text", side_effect=publish),
            patch.object(setup, "_write_cron_script", side_effect=write_script),
            patch.object(setup, "_register_cron"),
            patch.object(setup, "_write_modules_load"),
            patch.object(setup, "_global_setup_lock", contextlib.nullcontext),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])

    def test_first_call_writes_list_script_and_boot_entry(self) -> None:
        with _quiet():
            self.assertTrue(setup.remember_direct_channels(["can0", "can1"]))
        self.assertEqual(setup.direct_channels(self.list_file), ("can0", "can1"))
        self.assertTrue(self.script.exists())
        setup._register_cron.assert_called_once()

    def test_second_call_with_the_same_channels_writes_nothing(self) -> None:
        with _quiet():
            setup.remember_direct_channels(["can0", "can1"])
            self.published.clear()
            self.assertFalse(setup.remember_direct_channels(["can0", "can1"]))
        self.assertEqual(self.published, {})

    def test_script_predating_the_list_is_rewritten(self) -> None:
        self.script.write_text("#!/bin/bash\n# old script\n")
        with _quiet():
            setup.remember_direct_channels(["can0"])
        self.assertIn(str(self.list_file), self.script.read_text())

    def test_hub_names_are_never_listed(self) -> None:
        with self.assertRaises(ValueError):
            setup.remember_direct_channels([setup.CAN_LEFT])
        self.assertFalse(self.list_file.exists())


class FlapForPurgeTest(unittest.TestCase):
    def test_listed_direct_interface_flaps_through_the_granted_script(self) -> None:
        work = Path(tempfile.mkdtemp())
        script = work / "startup.sh"
        script.touch()
        listed = work / "direct_interfaces"
        listed.write_text("can0\n")
        with (
            patch.object(setup, "CAN_BRINGUP_SCRIPT", script),
            patch.object(setup, "CAN_RESET_SCRIPT", work / "absent.sh"),
            patch.object(setup, "CAN_DIRECT_LIST", listed),
            patch.object(setup, "run_root") as root,
            patch.object(setup, "bring_up_interfaces") as bring_up,
        ):
            setup._flap_for_purge(["can0"])
        root.assert_called_once_with(["bash", str(script)], check=True)
        bring_up.assert_not_called()

    def test_unlisted_interface_is_cycled_directly(self) -> None:
        # The script never touches can3, so running it would leave the queue.
        work = Path(tempfile.mkdtemp())
        script = work / "startup.sh"
        script.touch()
        with (
            patch.object(setup, "CAN_BRINGUP_SCRIPT", script),
            patch.object(setup, "CAN_RESET_SCRIPT", work / "absent.sh"),
            patch.object(setup, "CAN_DIRECT_LIST", work / "absent"),
            patch.object(setup, "run_root") as root,
            patch.object(setup, "bring_up_interfaces") as bring_up,
        ):
            setup._flap_for_purge(["can3"])
        root.assert_not_called()
        bring_up.assert_called_once_with(["can3"], force_cycle=True)


class ConfigureDirectTest(unittest.TestCase):
    def test_saves_the_arm_map_and_cycles_the_interfaces(self) -> None:
        with (
            patch.object(setup, "_global_setup_lock", contextlib.nullcontext),
            patch.object(setup, "_validate_direct_channel", side_effect=lambda n: n),
            patch.object(setup, "_interface_usb_device_identity", return_value=None),
            patch.object(setup, "_remember_direct_channels_locked") as remember,
            patch.object(setup, "bring_up_interfaces") as bring_up,
            patch.object(setup, "_save_arm_channels") as save,
        ):
            self.assertEqual(setup.configure_direct("can0", None), ("can0", None))
        remember.assert_called_once_with(("can0",))
        bring_up.assert_called_once_with(["can0"], force_cycle=True)
        save.assert_called_once_with("can0", None)

    def test_one_interface_for_both_arms_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "distinct"):
            setup.configure_direct("can0", "can0")

    def test_cli_flags_take_the_direct_path(self) -> None:
        with (
            patch.object(setup, "_run_direct") as direct,
            patch.object(setup.driver, "ensure_driver") as hub_driver,
        ):
            setup._run_locked(argparse.Namespace(left="can0", right="can1"))
        direct.assert_called_once_with("can0", "can1")
        hub_driver.assert_not_called()


class MotorChannelDefaultTest(unittest.TestCase):
    def _args(self, **kwargs: object) -> argparse.Namespace:
        return argparse.Namespace(
            l=kwargs.get("l", True), r=not kwargs.get("l", True), channel=None
        )

    def test_arm_follows_the_saved_direct_interface(self) -> None:
        store = SimpleNamespace(can_channels=lambda: ("can0", "can1"))
        with patch("almond_axol.serve.settings.SettingsStore", return_value=store):
            self.assertEqual(motor.resolve_channel(self._args(l=True)), "can0")
            self.assertEqual(motor.resolve_channel(self._args(l=False)), "can1")

    def test_arm_turned_off_or_unreadable_settings_use_the_hub_name(self) -> None:
        store = SimpleNamespace(can_channels=lambda: (None, "can1"))
        with patch("almond_axol.serve.settings.SettingsStore", return_value=store):
            self.assertEqual(motor.resolve_channel(self._args(l=True)), setup.CAN_LEFT)
        with patch(
            "almond_axol.serve.settings.SettingsStore", side_effect=RuntimeError
        ):
            self.assertEqual(
                motor.resolve_channel(self._args(l=False)), setup.CAN_RIGHT
            )


if __name__ == "__main__":
    unittest.main()


class AutoDetectTest(unittest.TestCase):
    def test_lower_numbered_arm_interface_is_left(self) -> None:
        names = sorted(["can10", "can2"], key=setup._interface_sort_key)
        self.assertEqual(setup._assign_arm_sides(names), ("can2", "can10"))

    def test_lone_arm_side_follows_the_hub_channel_number(self) -> None:
        self.assertEqual(setup._assign_arm_sides(["can0"]), ("can0", None))
        self.assertEqual(setup._assign_arm_sides(["can1"]), (None, "can1"))
        self.assertEqual(setup._assign_arm_sides([]), (None, None))

    def test_silent_interface_that_was_down_is_taken_down_again(self) -> None:
        with (
            patch.object(setup, "iface_up", return_value=False),
            patch.object(setup, "bring_up_interfaces") as bring_up,
            patch.object(setup, "_probe_axol_shoulder", return_value=False),
            patch.object(setup, "run_root") as root,
            _quiet(),
        ):
            self.assertFalse(setup._direct_interface_has_arm("can0"))
        bring_up.assert_called_once_with(["can0"])
        root.assert_called_once_with(["ip", "link", "set", "can0", "down"], check=False)

    def test_interface_up_at_another_bitrate_is_not_touched(self) -> None:
        with (
            patch.object(setup, "iface_up", return_value=True),
            patch.object(setup, "_can_bitrate", return_value=500_000),
            patch.object(setup, "_probe_axol_shoulder") as probe,
            patch.object(setup, "run_root") as root,
            _quiet(),
        ):
            self.assertFalse(setup._direct_interface_has_arm("can0"))
        probe.assert_not_called()
        root.assert_not_called()

    def test_arm_on_an_interface_already_up_leaves_it_up(self) -> None:
        with (
            patch.object(setup, "iface_up", return_value=True),
            patch.object(setup, "_can_bitrate", return_value=1_000_000),
            patch.object(setup, "_probe_axol_shoulder", return_value=True),
            patch.object(setup, "run_root") as root,
            _quiet(),
        ):
            self.assertTrue(setup._direct_interface_has_arm("can0"))
        root.assert_not_called()

    def test_more_than_two_arm_interfaces_stop_setup(self) -> None:
        with (
            patch.object(
                setup, "_direct_arm_candidates", return_value=["can0", "can1", "can2"]
            ),
            patch.object(setup, "_direct_port", return_value=None),
            patch.object(setup, "_identify_direct_bus", return_value="arm"),
            _quiet(),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            setup._find_direct_buses(set(), arms=True, jelly=False)

    def _run(self, *, hub: str | None, attached: set[str], direct=(None, None)):
        with (
            patch.object(setup.driver, "ensure_driver", return_value=False),
            patch.object(setup, "_configured_serial", return_value=None),
            patch.object(setup, "_configured_named_serial", return_value=None),
            patch.object(setup, "_find_dual_serials", return_value=(hub, None)),
            patch.object(
                setup,
                "_find_single_serials",
                return_value=setup.SingleBusRoles(None, None),
            ),
            patch.object(
                setup, "_attached_supported_usb_serials", return_value=attached
            ),
            patch.object(
                setup, "_find_direct_buses", return_value=(direct, [])
            ) as find,
            patch.object(setup, "_DIRECT_RULES_FILE", Path("/nonexistent/rules")),
            patch.object(setup, "_apply_setup"),
            patch.object(setup, "_pull_factory_calibration"),
            patch.object(setup, "configure_direct") as configure,
            patch.object(setup, "_forget_direct_arms") as forget,
            _quiet() as output,
        ):
            setup._run_locked(argparse.Namespace(left=None, right=None))
        return find, configure, forget, output.getvalue()

    def test_plain_setup_without_a_hub_configures_the_arms_it_finds(self) -> None:
        find, configure, forget, output = self._run(
            hub=None, attached=set(), direct=("can0", "can1")
        )
        find.assert_called_once()
        configure.assert_called_once_with("can0", "can1")
        forget.assert_not_called()
        self.assertIn("Left arm : can0", output)
        self.assertIn("Right arm: can1", output)

    def test_plain_setup_with_the_hub_attached_drops_direct_arms(self) -> None:
        find, configure, forget, _output = self._run(hub="HUB", attached={"HUB"})
        self.assertFalse(find.call_args.kwargs["arms"])
        configure.assert_not_called()
        forget.assert_called_once()

    def test_unplugged_configured_hub_still_looks_for_direct_arms(self) -> None:
        find, configure, _forget, _output = self._run(
            hub="HUB", attached=set(), direct=("can0", None)
        )
        find.assert_called_once()
        configure.assert_called_once_with("can0", None)

    def test_forget_points_the_arms_back_at_the_hub(self) -> None:
        with (
            patch.object(setup, "direct_channels", return_value=("can0",)),
            patch.object(setup, "_remember_direct_channels_locked") as remember,
            patch.object(setup, "_save_arm_channels") as save,
            _quiet(),
        ):
            setup._forget_direct_arms()
        remember.assert_called_once_with(())
        save.assert_called_once_with(setup.CAN_LEFT, setup.CAN_RIGHT)

    def test_forget_without_direct_arms_changes_nothing(self) -> None:
        with (
            patch.object(setup, "direct_channels", return_value=()),
            patch.object(setup, "_remember_direct_channels_locked") as remember,
        ):
            setup._forget_direct_arms()
        remember.assert_not_called()
