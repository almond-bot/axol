"""``axol can.ethernet`` and how the USB setup treats a hub bridged over Ethernet.

The bridge (``axol-rt hub-bridge``) presents the hub's buses as virtual CAN
interfaces. Nothing in the bring-up may configure or cycle them as CAN
controllers, and the hub's own USB channels must not compete for their names.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from almond_axol.cli import build_parser
from almond_axol.cli.can import ethernet, setup
from almond_axol.constants import CAN_BASE, CAN_CHEST, CAN_LEFT, CAN_RIGHT
from tests.test_can_setup_rev2 import _fake_net, _rev2


class _Tmp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = self.tmp / "can-ethernet.json"
        self.net = self.tmp / "net"
        self.net.mkdir()
        self.enterContext(patch.object(ethernet, "CONFIG_FILE", self.config))
        self.enterContext(patch.object(ethernet, "_NET_CLASS", self.net))

    def _configure(self, buses: dict[int, str], serial: str = "HUB2") -> None:
        self.config.write_text(
            json.dumps(
                {
                    "hub": "192.168.77.2",
                    "serial": serial,
                    "buses": {str(b): n for b, n in buses.items()},
                }
            )
        )

    def _iface(self, name: str, *, virtual: bool = True) -> None:
        (self.net / name).mkdir()
        if not virtual:
            (self.net / name / "device").mkdir()


class ConfigTest(_Tmp):
    def test_without_a_config_nothing_is_bridged(self) -> None:
        self.assertIsNone(ethernet.load_config())
        self.assertEqual(ethernet.bridged_interfaces(), set())
        self.assertIsNone(ethernet.bridged_serial())
        self.config.write_text("not json")
        self.assertIsNone(ethernet.load_config())

    def test_config_names_the_interfaces_and_the_serial(self) -> None:
        self._configure({0: CAN_LEFT, 1: CAN_RIGHT, 3: CAN_BASE})
        self.assertEqual(ethernet.bridged_interfaces(), {CAN_LEFT, CAN_RIGHT, CAN_BASE})
        self.assertEqual(ethernet.bridged_serial(), "HUB2")

    def test_virtual_means_no_device_behind_it(self) -> None:
        self._iface("vcan_a")
        self._iface("can0", virtual=False)
        self.assertTrue(ethernet.is_virtual("vcan_a"))
        self.assertFalse(ethernet.is_virtual("can0"))
        self.assertFalse(ethernet.is_virtual("missing"))

    def test_unit_runs_the_bridge_for_every_bus(self) -> None:
        text = ethernet.unit_text(
            "/opt/axol-rt", "192.168.77.2", {1: CAN_RIGHT, 0: CAN_LEFT, 3: CAN_CHEST}
        )
        self.assertIn(
            "ExecStart=/opt/axol-rt hub-bridge --hub 192.168.77.2 "
            f"--bus 0={CAN_LEFT} --bus 1={CAN_RIGHT} --bus 3={CAN_CHEST} "
            "--status-dir /run/almond-axol\n",
            text,
        )
        self.assertIn("Restart=always", text)
        self.assertIn("WantedBy=multi-user.target", text)

    def test_parser(self) -> None:
        args = build_parser().parse_args(["can.ethernet", "--hub", "10.0.0.5"])
        self.assertEqual(
            (args.hub, args.status, args.remove), ("10.0.0.5", False, False)
        )
        self.assertIs(args.func, ethernet.run)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["can.ethernet", "--status", "--remove"])


class StatusTest(_Tmp):
    def test_a_dead_bridge_is_reported_not_its_stale_states(self) -> None:
        self._configure({0: CAN_LEFT})
        status_dir = self.tmp / "run"
        status_dir.mkdir()
        (status_dir / "hub-bridge-HUB2.json").write_text(
            json.dumps({"pid": 2**22 + 12345, "buses": {"0": {"state": "open"}}})
        )
        out = io.StringIO()
        with (
            patch.object(ethernet, "STATUS_DIR", status_dir),
            contextlib.redirect_stdout(out),
        ):
            ethernet.status()
        self.assertIn("not running", out.getvalue())
        self.assertIn(f"hub bus 0 -> {CAN_LEFT}: unknown", out.getvalue())

        (status_dir / "hub-bridge-HUB2.json").write_text(
            json.dumps({"pid": os.getpid(), "buses": {"0": {"state": "open"}}})
        )
        out = io.StringIO()
        with (
            patch.object(ethernet, "STATUS_DIR", status_dir),
            contextlib.redirect_stdout(out),
        ):
            ethernet.status()
        self.assertIn(f"hub bus 0 -> {CAN_LEFT}: open", out.getvalue())


class UsbNamesTest(_Tmp):
    def test_usb_interfaces_holding_the_names_are_refused(self) -> None:
        self._iface(CAN_LEFT, virtual=False)
        with (
            contextlib.redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit),
        ):
            ethernet._refuse_usb_names([CAN_LEFT, CAN_RIGHT])
        self.assertIn(CAN_LEFT, err.getvalue())

    def test_existing_bridge_interfaces_are_fine(self) -> None:
        self._iface(CAN_LEFT)
        ethernet._refuse_usb_names([CAN_LEFT, CAN_RIGHT])


class BridgedHubOnUsbTest(unittest.TestCase):
    """The same hub on USB too: its channels keep their kernel names."""

    def test_scan_skips_the_bridged_hub(self) -> None:
        netdevs = {**_rev2("HUB2"), **{"can4": ("WHEEL", 0, None)}}
        with (
            _fake_net(netdevs),
            patch.object(ethernet, "bridged_serial", return_value="HUB2"),
        ):
            keys = {channel.key for channel in setup._scan_bus_channels()}
        self.assertEqual(keys, {"WHEEL"})

    def test_attached_usb_devices_skip_the_bridged_hub(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            usb = Path(directory)
            for port, serial in (("1-1", "HUB2"), ("1-2", "OTHER")):
                device = usb / port
                device.mkdir()
                for name, value in {
                    "idVendor": "1d50",
                    "idProduct": "606f",
                    "serial": serial,
                    "manufacturer": "Almond",
                    "product": "Almond CAN Hub rev 2",
                    "devnum": "4",
                }.items():
                    (device / name).write_text(value + "\n")
            with (
                patch.object(setup, "_USB_DEVICES", usb),
                patch.object(ethernet, "bridged_serial", return_value="HUB2"),
            ):
                serials = {s for _i, s in setup._attached_supported_usb_devices()}
        self.assertEqual(serials, {"OTHER", "OTHER#3"})


class BringUpTest(unittest.TestCase):
    def _net(self, names: dict[str, bool]) -> Path:
        net = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, virtual in names.items():
            (net / name).mkdir()
            (net / name / "flags").write_text("0x1\n")
            if not virtual:
                (net / name / "device").mkdir()
        return net

    def test_bridged_interfaces_are_never_configured_as_can(self) -> None:
        net = self._net({CAN_LEFT: True, "can0": False})
        (net / "can0" / "flags").write_text("0x0\n")
        calls: list[list[str]] = []
        real_path = Path

        def path(value: str) -> Path:
            return net if value == "/sys/class/net" else real_path(value)

        with (
            patch.object(setup, "Path", side_effect=path),
            patch.object(ethernet, "_NET_CLASS", net),
            patch.object(
                setup, "run_root", side_effect=lambda cmd, **_k: calls.append(cmd)
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup._bring_up_interfaces_locked([CAN_LEFT, "can0"], force_cycle=True)
        touched = {cmd[3] for cmd in calls}
        self.assertEqual(touched, {"can0"})
        self.assertIn(
            ["ip", "link", "set", "can0", "type", "can", "bitrate", "1000000"], calls
        )

    def test_a_missing_bridged_interface_starts_the_bridge(self) -> None:
        net = self._net({})
        real_path = Path

        def path(value: str) -> Path:
            return net if value == "/sys/class/net" else real_path(value)

        def start() -> bool:
            (net / CAN_LEFT).mkdir()
            (net / CAN_LEFT / "flags").write_text("0x1\n")
            return True

        with (
            patch.object(setup, "Path", side_effect=path),
            patch.object(ethernet, "_NET_CLASS", net),
            patch.object(ethernet, "bridged_interfaces", return_value={CAN_LEFT}),
            patch.object(ethernet, "start_bridge", side_effect=start) as started,
            patch.object(setup, "run_root") as run_root,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup._bring_up_interfaces_locked([CAN_LEFT])
        started.assert_called_once()
        run_root.assert_not_called()


class BringUpScriptTest(unittest.TestCase):
    """The generated script on real bash, against a fake ``ip`` and sysfs."""

    def test_script_leaves_bridged_interfaces_alone(self) -> None:
        text = setup._cron_script_text()
        self.assertIn("is_bridged", text)
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        net = tmp / "net"
        for name, virtual in ((CAN_LEFT, True), (CAN_RIGHT, True), (CAN_BASE, False)):
            (net / name).mkdir(parents=True)
            (net / name / "flags").write_text("0x1\n")
            if not virtual:
                (net / name / "device").mkdir()
        log = tmp / "ip.log"
        fake_ip = tmp / "bin" / "ip"
        fake_ip.parent.mkdir()
        fake_ip.write_text(
            "#!/bin/bash\n"
            f'echo "$*" >> "{log}"\n'
            f'if [ "$1 $2" = "link show" ]; then [ -e "{net}/$3" ]; exit $?; fi\n'
            "exit 0\n"
        )
        fake_ip.chmod(0o755)
        flock = fake_ip.parent / "flock"  # util-linux, absent on macOS
        flock.write_text("#!/bin/sh\nexit 0\n")
        flock.chmod(0o755)
        lock = tmp / "lock"
        lock.touch()
        script = (
            text.replace("/sys/class/net", str(net))
            .replace(str(setup._GLOBAL_LOCK_FILE), str(lock))
            .replace(str(setup._AXOL_PROFILE.lock_file), str(lock))
        )
        # The transceiver and direct-interface tails are host specific.
        script = script.replace(str(setup.CAN_DIRECT_LIST), str(tmp / "none"))
        result = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            env={"PATH": f"{fake_ip.parent}:/usr/bin:/bin"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("bridged over Ethernet", result.stdout)
        commands = log.read_text().splitlines()
        self.assertFalse(
            [c for c in commands if CAN_LEFT in c and not c.startswith("link show")]
        )
        self.assertIn(f"link set {CAN_BASE} type can bitrate 1000000", commands)


class EnsureSetupTest(unittest.TestCase):
    def test_a_fully_bridged_robot_only_starts_the_bridge(self) -> None:
        with (
            patch.object(
                ethernet,
                "bridged_interfaces",
                return_value={CAN_LEFT, CAN_RIGHT, CAN_BASE},
            ),
            patch.object(ethernet, "start_bridge", return_value=True) as start,
            patch.object(setup.driver, "ensure_driver") as ensure_driver,
            patch.object(setup, "_apply_setup") as apply_setup,
        ):
            setup._ensure_setup_locked(
                hub_serial=None, wheels_serial=None, chest_serial=None
            )
        start.assert_called_once()
        ensure_driver.assert_not_called()
        apply_setup.assert_not_called()

    def test_a_bridge_that_does_not_come_up_is_an_error(self) -> None:
        with (
            patch.object(
                ethernet, "bridged_interfaces", return_value={CAN_LEFT, CAN_RIGHT}
            ),
            patch.object(ethernet, "start_bridge", return_value=False),
            self.assertRaisesRegex(RuntimeError, "Ethernet bridge"),
        ):
            setup._ensure_setup_locked(
                hub_serial=None, wheels_serial=None, chest_serial=None
            )

    def test_usb_jelly_adapters_are_still_set_up_next_to_bridged_arms(self) -> None:
        with (
            patch.object(
                ethernet, "bridged_interfaces", return_value={CAN_LEFT, CAN_RIGHT}
            ),
            patch.object(ethernet, "start_bridge", return_value=True),
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=(("1-2", "W"),)
            ),
            patch.object(setup.driver, "ensure_driver"),
            patch.object(setup, "_attached_configured_hub_serials", return_value={}),
            patch.object(setup, "_resolve_hub_serial") as resolve_hub,
            patch.object(setup, "_configured_serial", return_value=None),
            patch.object(
                setup, "_find_single_serials", return_value=("W", None, False)
            ),
            patch.object(setup, "_apply_setup") as apply_setup,
            patch.object(setup, "_pull_factory_calibration"),
        ):
            setup._ensure_setup_locked(
                hub_serial=None, wheels_serial=None, chest_serial=None
            )
        resolve_hub.assert_not_called()
        apply_setup.assert_called_once_with(None, "W", None, arms=setup.ArmAdapters())


class RunWhileBridgedTest(unittest.TestCase):
    """``axol can.setup`` (USB) on a robot whose hub runs over Ethernet."""

    def _run(self, roles: setup.SingleBusRoles):
        out = io.StringIO()
        with (
            patch.object(
                ethernet,
                "bridged_interfaces",
                return_value={CAN_LEFT, CAN_RIGHT, CAN_BASE},
            ),
            patch.object(setup.driver, "ensure_driver", return_value=False),
            patch.object(setup, "_configured_serial", return_value=None),
            patch.object(setup, "_configured_named_serial", return_value=None),
            patch.object(setup, "_find_dual_serials", return_value=(None, None)),
            patch.object(setup, "_find_single_serials", return_value=roles),
            patch.object(setup, "_attached_supported_usb_serials", return_value=set()),
            patch.object(setup, "_find_direct_buses", return_value=((None, None), [])),
            patch.object(setup, "_release_direct_jelly"),
            patch.object(setup, "drop_bridged_usb_rules") as drop,
            patch.object(setup, "_apply_setup") as apply_setup,
            patch.object(setup, "_pull_factory_calibration"),
            contextlib.redirect_stdout(out),
        ):
            setup._run_locked(None)
        return drop, apply_setup, out.getvalue()

    def test_a_kept_usb_wheel_adapter_does_not_take_the_bridged_name(self) -> None:
        # An unplugged wheel adapter from before the bridge keeps its pin; its
        # role now belongs to the bridge, so nothing is renamed or written.
        drop, apply_setup, text = self._run(setup.SingleBusRoles("OLDWHEELS", None))
        apply_setup.assert_not_called()
        drop.assert_called_once()
        self.assertIn("run over Ethernet", text)
        self.assertIn("axol can.ethernet --remove", text)

    def test_a_usb_chest_adapter_is_still_set_up(self) -> None:
        drop, apply_setup, _ = self._run(setup.SingleBusRoles("OLDWHEELS", "CHEST"))
        apply_setup.assert_called_once_with(None, None, "CHEST")
        drop.assert_not_called()


class DropBridgedUsbRulesTest(unittest.TestCase):
    def _drop(self, bridged: set[str], configured: tuple):
        with (
            patch.object(ethernet, "bridged_interfaces", return_value=bridged),
            patch.object(setup, "_configured_serial", return_value=configured[0]),
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect={CAN_BASE: configured[1], CAN_CHEST: configured[2]}.get,
            ),
            patch.object(setup, "_write_udev_rules") as write,
            patch.object(setup, "_reload_udev") as reload_udev,
        ):
            setup.drop_bridged_usb_rules()
        return write, reload_udev

    def test_rules_for_bridged_roles_are_removed(self) -> None:
        write, reload_udev = self._drop({CAN_BASE}, ("HUB1", "OLDWHEELS", "CHEST"))
        write.assert_called_once_with("HUB1", None, "CHEST")
        reload_udev.assert_called_once()

    def test_arms_over_ethernet_drop_the_usb_hub_rule(self) -> None:
        write, _ = self._drop({CAN_LEFT, CAN_RIGHT}, ("HUB1", None, None))
        write.assert_called_once_with(None, None, None)

    def test_nothing_to_drop_writes_nothing(self) -> None:
        write, reload_udev = self._drop({CAN_LEFT, CAN_RIGHT}, (None, "W", None))
        write.assert_not_called()
        reload_udev.assert_not_called()


if __name__ == "__main__":
    unittest.main()
