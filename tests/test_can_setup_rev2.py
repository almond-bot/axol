"""``can.setup`` with the four-channel Almond CAN Hub rev 2.

Channels 0/1 are the arm pair (Axol or Mantis, like the rev 1 hub), channel 2
the head bus (never touched), channel 3 the Jelly port (a single bus keyed
``<serial>#3``).
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from almond_axol.cli.can import setup
from almond_axol.hub.models import AXOL_HUB, CAN_HUB_REV2

REV2 = CAN_HUB_REV2.product
REV1 = AXOL_HUB.product
PORT = "HUB2#3"


def _udev_info(
    serial: str,
    dev_id: int,
    product: str | None = None,
    *,
    vid: str = setup._VID,
    pid: str = setup._PID,
) -> str:
    """``udevadm info -a`` for one gs_usb netdev (nearest parent first)."""
    lines = [
        f'    ATTR{{dev_id}}=="0x{dev_id:x}"',
        '    DRIVERS=="gs_usb"',
        f'    ATTRS{{idVendor}}=="{vid}"',
        f'    ATTRS{{idProduct}}=="{pid}"',
        f'    ATTRS{{serial}}=="{serial}"',
    ]
    if product is not None:
        lines += [
            '    ATTRS{manufacturer}=="Almond"',
            f'    ATTRS{{product}}=="{product}"',
        ]
    return "\n".join(lines) + "\n"


def _rev2(serial: str = "HUB2", names: tuple[str, ...] = ()) -> dict:
    """Netdevs of one rev 2 hub: name -> (serial, dev_id, product)."""
    names = names or tuple(f"can{dev_id}" for dev_id in range(4))
    return {name: (serial, dev_id, REV2) for dev_id, name in enumerate(names)}


@contextlib.contextmanager
def _fake_net(netdevs: dict[str, tuple]) -> Iterator[dict[str, tuple]]:
    """Fake ``/sys/class/net`` and udevadm for ``name -> (serial, dev_id, product)``.

    Yields the live mapping, which a patched ``run_root`` keeps in step with
    ``ip link set X name Y`` renames.
    """
    current = dict(netdevs)
    with tempfile.TemporaryDirectory() as directory:
        net_dir = Path(directory)
        for name in current:
            (net_dir / name).touch()

        def make_path(value: str) -> Path:
            return net_dir if value == "/sys/class/net" else Path(value)

        def udev_info(command: list[str], **_kwargs: object) -> SimpleNamespace:
            serial, dev_id, product = current[Path(command[-1]).name]
            return SimpleNamespace(stdout=_udev_info(serial, dev_id, product))

        def physical(path: Path) -> tuple[str, str]:
            serial = current[Path(path).name][0]
            return f"usb-{serial}", serial

        with (
            patch.object(setup, "Path", side_effect=make_path),
            patch.object(setup.subprocess, "run", side_effect=udev_info),
            patch.object(setup, "_interface_usb_device_identity", side_effect=physical),
        ):
            yield current


class BusKeyTest(unittest.TestCase):
    def test_jelly_port_key_round_trips_and_rejects_other_channels(self) -> None:
        self.assertEqual(setup._jelly_port_key("HUB2"), PORT)
        self.assertEqual(setup._split_bus_key(PORT), ("HUB2", 3))
        self.assertEqual(setup._split_bus_key("WHEEL"), ("WHEEL", None))
        for bad in ("HUB2#2", "HUB2#", "#3", 'HUB"#3', "HUB2#3#3"):
            with self.subTest(key=bad), self.assertRaises(ValueError):
                setup._split_bus_key(bad)
        # A hub arm pair is a whole device, never a port key.
        with self.assertRaises(ValueError):
            setup._validated_usb_serial(PORT)

    def test_hub_serial_and_its_jelly_port_are_separate_assignments(self) -> None:
        setup._validate_adapter_assignments("HUB2", PORT, "CHEST")
        with self.assertRaisesRegex(RuntimeError, "arm hub and wheel bus"):
            setup._validate_adapter_assignments("HUB2", "HUB2", None)
        with self.assertRaisesRegex(RuntimeError, r"HUB2 \(Jelly port\)"):
            setup._validate_adapter_assignments(None, PORT, PORT)
        with self.assertRaises(ValueError):
            setup._validate_adapter_assignments(PORT, None, None)


class ScanClassificationTest(unittest.TestCase):
    NETDEVS = {
        **_rev2(),
        "can4": ("WHEEL", 0, None),
        "can5": ("AXOL1", 0, REV1),
        "can6": ("AXOL1", 1, REV1),
    }

    def test_rev2_splits_into_arm_pair_and_jelly_port_and_skips_head(self) -> None:
        with _fake_net(self.NETDEVS):
            adapters = setup._scan_adapters()
            pair = setup._ifaces_for_serial("HUB2")
            port = setup._iface_for_serial(PORT)
            whole = setup._iface_for_serial("HUB2")
            rev1 = setup._ifaces_for_serial("AXOL1")
            wheel = setup._iface_for_serial("WHEEL")

        self.assertEqual(set(adapters), {"HUB2", PORT, "WHEEL", "AXOL1"})
        self.assertEqual(adapters["HUB2"]["interfaces"], [("can0", 0), ("can1", 1)])
        self.assertEqual(adapters[PORT]["interfaces"], [("can3", 0)])
        self.assertTrue(setup._adapter_has_exact_channels(adapters["HUB2"], (0, 1)))
        self.assertTrue(setup._adapter_has_exact_channels(adapters[PORT], (0,)))
        self.assertTrue(
            setup._adapter_belongs_to_physical_device(adapters[PORT], "usb-HUB2@dev4")
        )
        # The head channel belongs to no bus axol assigns.
        names = {
            name for adapter in adapters.values() for name, _ in adapter["interfaces"]
        }
        self.assertNotIn("can2", names)
        self.assertEqual(pair, ["can0", "can1"])
        self.assertEqual(port, "can3")
        self.assertIsNone(whole)
        # Rev 1 and single-channel adapters are unchanged.
        self.assertEqual(rev1, ["can5", "can6"])
        self.assertEqual(wheel, "can4")
        self.assertNotIn("model", adapters["WHEEL"])
        self.assertEqual(adapters["AXOL1"]["dev_ids"], {0, 1})

    def test_detection_lists_the_arm_pair_and_the_jelly_port(self) -> None:
        devices = (
            ("usb-HUB2@dev4", "HUB2"),
            ("usb-HUB2@dev4", PORT),
            ("usb-WHEEL@dev5", "WHEEL"),
            ("usb-AXOL1@dev6", "AXOL1"),
        )
        with (
            _fake_net(self.NETDEVS),
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=devices
            ),
        ):
            self.assertEqual(sorted(setup._detect_serials()), ["AXOL1", "HUB2"])
            self.assertEqual(
                sorted(setup._detect_single_serials(set())), [PORT, "WHEEL"]
            )
            # Excluding the hub (its pair is Axol or Mantis) keeps its port.
            self.assertEqual(
                sorted(setup._detect_single_serials({"HUB2"})), [PORT, "WHEEL"]
            )

    def test_rev2_without_exactly_four_channels_is_unresolved(self) -> None:
        for dev_ids in ((0, 1), (0, 1, 2), (0, 1, 3), (0,)):
            netdevs = {f"can{d}": ("HUB2", d, REV2) for d in dev_ids}
            devices = (("usb-HUB2@dev4", "HUB2"), ("usb-HUB2@dev4", PORT))
            with (
                self.subTest(dev_ids=dev_ids),
                _fake_net(netdevs),
                patch.object(
                    setup, "_attached_supported_usb_devices", return_value=devices
                ),
            ):
                adapters = setup._scan_adapters()
                self.assertEqual(set(adapters), {"HUB2"})
                self.assertTrue(adapters["HUB2"]["unresolved"])
                self.assertFalse(
                    setup._adapter_has_exact_channels(adapters["HUB2"], (0, 1))
                )
                self.assertEqual(setup._detect_serials(), [])
                self.assertEqual(setup._detect_single_serials(set()), [])
                self.assertEqual(setup._ifaces_for_serial("HUB2"), [])
                self.assertIsNone(setup._iface_for_serial(PORT))
                # The head channel number is never part of any bus.
                self.assertNotIn(
                    2, {channel for _name, channel in adapters["HUB2"]["interfaces"]}
                )

    def test_named_jelly_port_reads_back_as_its_key(self) -> None:
        netdevs = _rev2(names=("can0", "can1", "can2", setup.CAN_BASE))
        with _fake_net(netdevs):
            self.assertEqual(setup._bus_key_of_interface(setup.CAN_BASE), PORT)
            self.assertIsNone(setup._bus_key_of_interface("can2"))
            self.assertIsNone(setup._bus_key_of_interface(setup.CAN_CHEST))

    def test_usb_devices_list_a_rev2_hub_twice_before_the_driver_loads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, serial, product in (
                ("1-1", "HUB2", REV2),
                ("1-2", "AXOL1", REV1),
                ("1-3", "WHEEL", None),
            ):
                device = root / name
                device.mkdir()
                device.joinpath("idVendor").write_text(setup._VID)
                device.joinpath("idProduct").write_text(setup._PID)
                device.joinpath("serial").write_text(f"{serial}\n")
                device.joinpath("devnum").write_text("7\n")
                if product is not None:
                    device.joinpath("manufacturer").write_text("Almond\n")
                    device.joinpath("product").write_text(f"{product}\n")
            with patch.object(setup, "_USB_DEVICES", root):
                devices = setup._attached_supported_usb_devices()
        self.assertEqual(
            devices,
            (
                ("1-1@dev7", "HUB2"),
                ("1-1@dev7", PORT),
                ("1-2@dev7", "AXOL1"),
                ("1-3@dev7", "WHEEL"),
            ),
        )

    def test_waiting_for_a_rev2_hub_includes_its_jelly_port(self) -> None:
        pair = {
            "vid": setup._VID,
            "pid": setup._PID,
            "model": CAN_HUB_REV2.key,
            "dev_ids": {0, 1},
            "interfaces": [("can0", 0), ("can1", 1)],
        }
        port = {"dev_ids": {0}, "interfaces": [("can3", 0)]}
        with (
            patch.object(
                setup,
                "_scan_adapters",
                side_effect=[{"HUB2": pair}, {"HUB2": pair, PORT: port}],
            ),
            patch.object(setup.time, "sleep") as sleep,
        ):
            self.assertTrue(
                setup._wait_for_dual_channel_serial(
                    "HUB2", timeout=1.0, poll_interval=0.01
                )
            )
        sleep.assert_called_once_with(0.01)


class UdevRulesTest(unittest.TestCase):
    def _rules(self, *args: str | None, **kwargs: object) -> str:
        published: list[str] = []
        with (
            patch.object(
                setup,
                "_publish_privileged_text",
                side_effect=lambda _path, text, **_kw: published.append(text),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup._write_udev_rules(*args, **kwargs)
        (text,) = published
        return text

    def test_jelly_port_rule_matches_hub_serial_and_dev_id_and_round_trips(
        self,
    ) -> None:
        text = self._rules("HUB2", PORT, "CHEST")
        self.assertIn(
            'SUBSYSTEM=="net", ACTION=="add", ATTRS{idVendor}=="1d50", '
            'ATTRS{idProduct}=="606f", ATTRS{serial}=="HUB2", '
            f'ATTR{{dev_id}}=="0x3", NAME="{setup.CAN_BASE}"\n',
            text,
        )
        # The plain single-channel rule is unchanged.
        self.assertIn(
            'SUBSYSTEM=="net", ACTION=="add", ATTRS{serial}=="CHEST", '
            f'NAME="{setup.CAN_CHEST}"\n',
            text,
        )
        # One hotplug rule per USB device: the hub's pair rules carry it.
        self.assertEqual(text.count('ATTR{serial}=="HUB2", TAG+="systemd"'), 1)
        self.assertEqual(text.count('ATTR{serial}=="CHEST", TAG+="systemd"'), 1)
        # The hub that carries the arms names its channel 2 as the head bus.
        self.assertIn(
            'ATTRS{serial}=="HUB2", ATTR{dev_id}=="0x2", '
            f'NAME="{setup.CAN_HEAD}"\n',
            text,
        )

        with tempfile.TemporaryDirectory() as directory:
            rules = Path(directory) / "90-can.rules"
            rules.write_text(text)
            self.assertEqual(setup._rules_serial_for(setup.CAN_BASE, rules), PORT)
            self.assertEqual(setup._rules_serial_for(setup.CAN_CHEST, rules), "CHEST")
            self.assertEqual(setup._rules_serial_for(setup.CAN_LEFT, rules), "HUB2")
            self.assertEqual(
                setup._dual_channel_rule_serial(rules, setup.CAN_LEFT, setup.CAN_RIGHT),
                "HUB2",
            )
            with patch.object(setup, "_UDEV_RULES_FILE", rules):
                self.assertEqual(setup._configured_named_serial(setup.CAN_BASE), PORT)

    def test_jelly_port_without_the_hub_pair_gets_its_own_hotplug_rule(self) -> None:
        # The rev 2 pair is the Mantis (its own rules file); the Axol rules
        # still pull the Axol unit in when that device enumerates.
        text = self._rules(None, None, PORT)
        self.assertIn(
            'ATTRS{serial}=="HUB2", ATTR{dev_id}=="0x3", '
            f'NAME="{setup.CAN_CHEST}"\n',
            text,
        )
        self.assertIn(
            'ATTR{serial}=="HUB2", TAG+="systemd", '
            f'ENV{{SYSTEMD_WANTS}}+="{setup._AXOL_PROFILE.hotplug_unit}"\n',
            text,
        )

    def test_head_rule_follows_the_hub_and_never_a_single_adapter(self) -> None:
        self.assertIn(setup.CAN_HEAD, self._rules(None, PORT))
        self.assertNotIn(setup.CAN_HEAD, self._rules(None, "WHEEL", "CHEST"))
        self.assertNotIn(
            setup.CAN_HEAD, self._rules("HUB2", profile=setup._MANTIS_PROFILE)
        )
        # One hub owns the name: the one with the arms.
        both = self._rules("OTHER", PORT)
        self.assertEqual(both.count(setup.CAN_HEAD), 1)
        self.assertIn('ATTRS{serial}=="OTHER", ATTR{dev_id}=="0x2"', both)

    def test_bad_port_key_is_rejected_before_publication(self) -> None:
        publish = Mock()
        with (
            patch.object(setup, "_publish_privileged_text", publish),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for key in ("HUB2#2", 'HUB"#3'):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    setup._write_udev_rules(None, key, None)
        publish.assert_not_called()


class RenameTest(unittest.TestCase):
    def _rename(
        self,
        netdevs: dict[str, tuple],
        *args: str | None,
        profile: setup._Profile = setup._AXOL_PROFILE,
    ) -> tuple[dict[str, tuple], list[list[str]]]:
        commands: list[list[str]] = []
        with _fake_net(netdevs) as current:
            net_dir = setup.Path("/sys/class/net")

            def run_root(command: list[str], **_kwargs: object) -> SimpleNamespace:
                commands.append(command)
                if len(command) > 5 and command[4] == "name":
                    old, new = command[3], command[5]
                    if new in current:
                        raise RuntimeError(f"interface {new} already exists")
                    current[new] = current.pop(old)
                    (net_dir / old).rename(net_dir / new)
                return SimpleNamespace(stdout="")

            with (
                patch.object(setup, "run_root", side_effect=run_root),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                setup._rename_interfaces(*args, profile=profile)
            return dict(current), commands

    def test_arm_pair_jelly_port_and_head_are_named(self) -> None:
        current, _ = self._rename(_rev2(), "HUB2", PORT, None)
        self.assertEqual(current[setup.CAN_LEFT][:2], ("HUB2", 0))
        self.assertEqual(current[setup.CAN_RIGHT][:2], ("HUB2", 1))
        self.assertEqual(current[setup.CAN_BASE][:2], ("HUB2", 3))
        self.assertEqual(current[setup.CAN_HEAD][:2], ("HUB2", 2))
        # Running it again changes nothing.
        again, commands = self._rename(current, "HUB2", PORT, None)
        self.assertEqual(again, current)
        self.assertEqual(commands, [])

    def test_head_name_moves_when_another_hub_takes_the_arms(self) -> None:
        netdevs = {
            **_rev2(names=("can0", "can1", setup.CAN_HEAD, "can3")),
            **{f"can{4 + i}": ("NEW", i, REV2) for i in range(4)},
        }
        current, _ = self._rename(netdevs, "NEW", None, None)
        self.assertEqual(current[setup.CAN_HEAD][:2], ("NEW", 2))

    def test_rev1_hub_has_no_head_bus(self) -> None:
        netdevs = {"can0": ("AXOL1", 0, REV1), "can1": ("AXOL1", 1, REV1)}
        current, _ = self._rename(netdevs, "AXOL1", None, None)
        self.assertEqual(set(current), {setup.CAN_LEFT, setup.CAN_RIGHT})

    def test_jelly_port_can_be_the_chest_bus(self) -> None:
        current, _ = self._rename(_rev2(), None, None, PORT)
        self.assertEqual(current[setup.CAN_CHEST][:2], ("HUB2", 3))
        # The unassigned arm pair keeps its names.
        self.assertLessEqual({"can0", "can1", setup.CAN_HEAD}, set(current))

    def test_mantis_pass_names_the_pair_and_leaves_the_jelly_port(self) -> None:
        netdevs = _rev2(names=("can0", "can1", "can2", setup.CAN_BASE))
        current, commands = self._rename(netdevs, "HUB2", profile=setup._MANTIS_PROFILE)
        self.assertEqual(current[setup.CAN_MANTIS_LEFT][:2], ("HUB2", 0))
        self.assertEqual(current[setup.CAN_MANTIS_RIGHT][:2], ("HUB2", 1))
        self.assertEqual(current[setup.CAN_BASE][:2], ("HUB2", 3))
        self.assertFalse(
            any(setup.CAN_BASE in command or "can2" in command for command in commands)
        )

    def test_incomplete_rev2_hub_is_refused(self) -> None:
        netdevs = {"can0": ("HUB2", 0, REV2), "can1": ("HUB2", 1, REV2)}
        with self.assertRaisesRegex(RuntimeError, "unambiguous physical"):
            self._rename(netdevs, "HUB2", None, None)


class SingleRolePrecedenceTest(unittest.TestCase):
    def _find(
        self,
        detected: dict[str, str | None],
        *,
        wheels: str | None = None,
        chest: str | None = None,
        hub: str | None = None,
        mantis: str | None = None,
    ) -> tuple[setup.SingleBusRoles, str]:
        configured = {setup.CAN_BASE: wheels, setup.CAN_CHEST: chest}
        output = io.StringIO()
        with (
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: configured[name],
            ),
            patch.object(setup, "_detect_single_serials", return_value=list(detected)),
            patch.object(setup, "_mantis_claimed_serials", return_value=set()),
            patch.object(
                setup, "_scan_adapters", return_value={key: {} for key in detected}
            ),
            patch.object(
                setup,
                "_identify_adapter",
                side_effect=lambda key, **_kwargs: detected[key],
            ),
            patch("builtins.input", side_effect=AssertionError("prompted")),
            contextlib.redirect_stdout(output),
        ):
            roles = setup._find_single_serials(hub, mantis)
        return roles, output.getvalue()

    def _headless(
        self,
        observed: dict[str, str | None],
        *,
        wheels: str | None = None,
        chest: str | None = None,
    ) -> setup.SingleBusRoles:
        return setup._resolve_headless_single_roles(
            observed,
            attached_serials=set(observed),
            configured_wheels=wheels,
            configured_chest=chest,
        )

    def test_jelly_port_wins_the_wheels_over_a_pinned_wheel_adapter(self) -> None:
        roles, output = self._find(
            {PORT: "wheels", "WHEEL": "wheels"}, wheels="WHEEL", hub="HUB2"
        )
        self.assertEqual(roles, (PORT, None, False))
        self.assertIn("HUB2 (Jelly port): Damiao wheel motors answered", output)
        self.assertIn("WHEEL: also identified as the wheels bus", output)

        self.assertEqual(
            self._headless({PORT: "wheels", "WHEEL": "wheels"}, wheels="WHEEL"),
            (PORT, None, False),
        )
        # Unpinned on both sides, the hub port still wins.
        self.assertEqual(
            self._headless({PORT: "wheels", "WHEEL": "wheels"}), (PORT, None, False)
        )

    def test_separate_adapter_takes_the_chest_when_the_jelly_port_is_wheels(
        self,
    ) -> None:
        roles, _ = self._find({PORT: "wheels", "LIFT": "chest"}, hub="HUB2")
        self.assertEqual(roles, (PORT, "LIFT", False))
        self.assertEqual(
            self._headless({PORT: "wheels", "LIFT": "chest"}, wheels="LIFT"),
            (PORT, "LIFT", False),
        )

    def test_jelly_port_shared_bus_drops_a_silent_chest_pin(self) -> None:
        self.assertEqual(
            self._headless({PORT: "shared", "OLD": None}, chest="OLD"),
            (PORT, None, True),
        )

    def test_silent_jelly_port_is_like_a_silent_single_adapter(self) -> None:
        # Interactive: offered to the operator.
        configured = {setup.CAN_BASE: None, setup.CAN_CHEST: None}
        with (
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: configured[name],
            ),
            patch.object(setup, "_detect_single_serials", return_value=[PORT]),
            patch.object(setup, "_mantis_claimed_serials", return_value=set()),
            patch.object(setup, "_scan_adapters", return_value={PORT: {}}),
            patch.object(setup, "_identify_adapter", return_value=None),
            patch("builtins.input", return_value="w") as prompt,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            roles = setup._find_single_serials("HUB2")
        self.assertEqual(roles, (PORT, None, False))
        prompt.assert_called_once()
        self.assertIn("HUB2 (Jelly port): nothing answered", output.getvalue())
        # Headless: a fresh silent port is skipped; a pinned one keeps its role
        # and is not replaced by another wheel responder.
        self.assertEqual(self._headless({PORT: None}), (None, None, False))
        self.assertEqual(
            self._headless({PORT: None, "WHEEL": "wheels"}, wheels=PORT),
            (PORT, None, False),
        )

    def test_mantis_claim_on_the_hub_does_not_exclude_its_jelly_port(self) -> None:
        # Rev 2 Mantis on channels 0/1, Jelly's wheels on channel 3.
        devices = (("usb-HUB2@dev4", "HUB2"), ("usb-HUB2@dev4", PORT))
        identify = Mock(return_value="wheels")
        with (
            _fake_net(_rev2()),
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=devices
            ),
            patch.object(setup, "_configured_named_serial", return_value=None),
            patch.object(setup, "_mantis_claimed_serials", return_value={"HUB2"}),
            patch.object(setup, "_identify_adapter", identify),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            roles = setup._find_single_serials(None, "HUB2")
        self.assertEqual(roles, (PORT, None, False))
        identify.assert_called_once_with(PORT, recover_silence=False)


class PlainRunTest(unittest.TestCase):
    def test_rev2_mantis_pair_and_jelly_wheels_are_both_configured(self) -> None:
        with (
            patch.object(
                setup, "_global_setup_lock", return_value=contextlib.nullcontext()
            ),
            patch.object(setup.driver, "ensure_driver", return_value=False),
            patch.object(setup, "_find_direct_buses", return_value=((None, None), [])),
            patch.object(setup, "_configured_serial", return_value=None),
            patch.object(setup, "_configured_named_serial", return_value=None),
            patch.object(setup, "_find_dual_serials", return_value=(None, "HUB2")),
            patch.object(
                setup,
                "_find_single_serials",
                return_value=setup.SingleBusRoles(PORT, None),
            ),
            patch.object(setup, "_attached_supported_usb_serials", return_value=set()),
            patch.object(setup, "_write_udev_rules") as write_rules,
            patch.object(setup, "_apply_setup") as apply_setup,
            patch.object(setup, "_configure_mantis") as configure_mantis,
            patch.object(setup, "_apply_direct_jelly"),
            patch.object(setup, "_release_direct_jelly"),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            setup.run(SimpleNamespace())
        apply_setup.assert_called_once_with(None, PORT, None)
        configure_mantis.assert_called_once_with("HUB2")
        write_rules.assert_not_called()
        self.assertIn(f"Wheels   : {setup.CAN_BASE}", output.getvalue())
        self.assertIn(f"Mantis L : {setup.CAN_MANTIS_LEFT}", output.getvalue())


class HeadlessRev2Test(unittest.TestCase):
    def _run(
        self,
        dual: dict[str, str],
        single: dict[str, str | None],
        *,
        records: dict[str, tuple[tuple[str, int, str | None], ...]] | None = None,
        strict_axol: str | None = None,
        strict_mantis: str | None = None,
        wheels: str | None = None,
        chest: str | None = None,
        devices: tuple[tuple[str, str], ...] | None = None,
        candidate_keys: tuple[str, ...] | None = None,
    ) -> dict[str, Mock]:
        devices = devices or (("1-1@dev4", "HUB2"), ("1-1@dev4", PORT))
        records = records or {
            "HUB2": (("can0", 0, "1-1"), ("can1", 1, "1-1")),
            PORT: (("can3", 0, "1-1"),),
        }
        topology = (
            devices,
            tuple(
                (key, setup._VID, setup._PID, records[key]) for key in sorted(records)
            ),
        )
        candidates = SimpleNamespace(
            candidate_identities=tuple(
                (identity, key)
                for identity, key in devices
                if candidate_keys is None or key in candidate_keys
            ),
            candidate_count=len(devices),
            configured_profiles=frozenset(),
            validation_identity=(),
        )
        settled = SimpleNamespace(
            candidate_identities=(),
            candidate_count=0,
            configured_profiles=frozenset(),
            validation_identity=(),
        )
        strict = {"axol": strict_axol, "mantis": strict_mantis}
        singles = {setup.CAN_BASE: wheels, setup.CAN_CHEST: chest}
        calls = {
            "apply": Mock(),
            "mantis": Mock(),
            "rules": Mock(),
            "wait": Mock(return_value=True),
            "identify_single": Mock(side_effect=lambda key, **_kw: single[key]),
        }
        with (
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=devices
            ),
            patch.object(setup.driver, "ensure_driver", return_value=False),
            patch.object(setup, "_refresh_generated_can_scripts"),
            patch.object(setup, "_wait_for_dual_channel_serial", calls["wait"]),
            patch.object(setup, "_headless_topology_snapshot", return_value=topology),
            patch.object(setup, "_configured_profile_usb_serials", return_value=strict),
            patch.object(
                setup,
                "_configured_serial",
                side_effect=lambda profile=setup._AXOL_PROFILE: strict[
                    "mantis" if profile is setup._MANTIS_PROFILE else "axol"
                ],
            ),
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: singles[name],
            ),
            patch.object(setup, "_dual_channel_rule_serial", return_value=None),
            patch.object(
                setup, "attached_hub_state", side_effect=[candidates, settled]
            ),
            patch.object(
                setup,
                "_identify_dual_adapter",
                side_effect=lambda serial, **_kw: dual[serial],
            ),
            patch.object(setup, "_identify_adapter", calls["identify_single"]),
            patch.object(setup, "_apply_setup", calls["apply"]),
            patch.object(setup, "_configure_mantis", calls["mantis"]),
            patch.object(setup, "_write_udev_rules", calls["rules"]),
            patch.object(setup, "_reload_udev"),
            patch.object(setup, "_rename_interfaces"),
            patch.object(setup, "_remove_pre_mantis_config"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = setup._setup_detected_hubs_locked()
        calls["result"] = result  # type: ignore[assignment]
        return calls

    def test_rev2_hub_is_classified_as_arm_pair_plus_jelly_port(self) -> None:
        calls = self._run({"HUB2": "axol"}, {PORT: "wheels"})
        self.assertEqual(calls["result"].status, "configured")
        self.assertEqual(calls["result"].configured_count, 2)
        calls["apply"].assert_called_once_with("HUB2", PORT, None)
        calls["identify_single"].assert_called_once_with(PORT, recover_silence=False)
        # The port is waited for with its hub, never as a hub of its own.
        calls["wait"].assert_called_once_with("HUB2")

    def test_hub_set_up_before_its_head_had_a_name_is_applied_again(self) -> None:
        settled = {
            "records": {
                "HUB2": ((setup.CAN_LEFT, 0, "1-1"), (setup.CAN_RIGHT, 1, "1-1")),
                PORT: ((setup.CAN_BASE, 0, "1-1"),),
            },
            "strict_axol": "HUB2",
            "wheels": PORT,
            "candidate_keys": (),
        }
        for misnamed in (True, False):
            with (
                self.subTest(misnamed=misnamed),
                patch.object(setup, "_head_channel_misnamed", return_value=misnamed),
            ):
                calls = self._run({"HUB2": "axol"}, {PORT: "wheels"}, **settled)
                self.assertEqual(calls["apply"].call_count, int(misnamed))

    def test_rev2_mantis_pair_with_jelly_wheels(self) -> None:
        calls = self._run({"HUB2": "mantis"}, {PORT: "wheels"})
        calls["mantis"].assert_called_once_with("HUB2")
        calls["apply"].assert_called_once_with(None, PORT, None)

    def test_jelly_port_takes_wheels_from_a_separate_wheel_adapter(self) -> None:
        devices = (
            ("1-1@dev4", "HUB2"),
            ("1-1@dev4", PORT),
            ("1-2@dev5", "WHEEL"),
            ("1-3@dev6", "LIFT"),
        )
        records = {
            "HUB2": (("can0", 0, "1-1"), ("can1", 1, "1-1")),
            PORT: ((setup.CAN_BASE, 0, "1-1"),),
            "WHEEL": (("can4", 0, "1-2"),),
            "LIFT": (("can5", 0, "1-3"),),
        }
        calls = self._run(
            {"HUB2": "axol"},
            {PORT: "wheels", "WHEEL": "wheels", "LIFT": "chest"},
            records=records,
            devices=devices,
            strict_axol="HUB2",
            wheels="WHEEL",
        )
        calls["apply"].assert_called_once_with("HUB2", PORT, "LIFT")

    def test_incomplete_rev2_hub_is_ambiguous(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "incomplete or ambiguous"):
            self._run(
                {"HUB2": "axol"},
                {},
                records={"HUB2": (("can0", 0, None), ("can1", 1, None))},
            )


class AttachedStateRev2Test(unittest.TestCase):
    def _state(
        self, adapters: dict[str, dict], *, wheels: str | None = None
    ) -> setup.AttachedHubState:
        devices = (("1-1@dev4", "HUB2"), ("1-1@dev4", PORT))
        singles = {setup.CAN_BASE: wheels, setup.CAN_CHEST: None}
        with (
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=devices
            ),
            patch.object(
                setup,
                "_configured_profile_usb_serials",
                return_value={"axol": "HUB2", "mantis": None},
            ),
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: singles[name],
            ),
            patch.object(setup, "_scan_adapters", return_value=adapters),
        ):
            return setup.attached_hub_state()

    @staticmethod
    def _adapter(names: tuple[str, ...], dev_ids: tuple[int, ...]) -> dict:
        return {
            "vid": setup._VID,
            "pid": setup._PID,
            "dev_ids": set(dev_ids),
            "interfaces": list(zip(names, dev_ids, strict=True)),
            "physical_identities": [
                (name, dev_id, "1-1")
                for name, dev_id in zip(names, dev_ids, strict=True)
            ],
        }

    def test_configured_rev2_hub_and_jelly_port_are_settled(self) -> None:
        state = self._state(
            {
                "HUB2": self._adapter((setup.CAN_LEFT, setup.CAN_RIGHT), (0, 1)),
                PORT: self._adapter((setup.CAN_BASE,), (0,)),
            },
            wheels=PORT,
        )
        self.assertEqual(state.configured_profiles, frozenset({"axol"}))
        self.assertEqual(state.candidate_count, 0)

    def test_unpinned_jelly_port_starts_discovery_before_and_after_the_driver(
        self,
    ) -> None:
        before = self._state({})
        self.assertEqual(before.configured_profiles, frozenset({"axol"}))
        self.assertEqual(before.candidate_identities, (("1-1@dev4", PORT),))
        self.assertTrue(before.jelly_bus_unresolved)

        after = self._state(
            {
                "HUB2": self._adapter((setup.CAN_LEFT, setup.CAN_RIGHT), (0, 1)),
                PORT: self._adapter(("can3",), (0,)),
            }
        )
        self.assertEqual(after.candidate_identities, (("1-1@dev4", PORT),))
        self.assertTrue(after.jelly_bus_unresolved)


class RecoveryTest(unittest.TestCase):
    def test_rev2_arm_pair_is_cycled_never_usb_reset(self) -> None:
        with (
            patch.object(setup, "_hub_model_of_interface", return_value=CAN_HUB_REV2),
            patch.object(setup.Path, "exists", return_value=True),
            patch.object(setup, "run_root", side_effect=AssertionError),
            patch.object(setup, "bring_up_interfaces") as bring_up,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup._recover_hub_pair([setup.CAN_LEFT, setup.CAN_RIGHT])
        bring_up.assert_called_once_with(
            [setup.CAN_LEFT, setup.CAN_RIGHT], force_cycle=True
        )

    def test_rev1_arm_pair_is_still_usb_reset(self) -> None:
        with (
            patch.object(setup, "_hub_model_of_interface", return_value=AXOL_HUB),
            patch.object(setup.Path, "exists", return_value=True),
            patch.object(setup, "run_root") as run_root,
            patch.object(setup, "bring_up_interfaces", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup._recover_hub_pair([setup.CAN_LEFT, setup.CAN_RIGHT])
        run_root.assert_called_once_with(
            ["bash", str(setup.CAN_RESET_SCRIPT)], check=True
        )

    def test_direct_arm_search_skips_every_rev2_channel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            net_dir = Path(directory)
            for name in ("can0", "can1", "can2", "can3", "can9"):
                (net_dir / name).touch()
            with (
                patch.object(
                    setup,
                    "Path",
                    side_effect=lambda value, *rest: (
                        net_dir if value == "/sys/class/net" else Path(value, *rest)
                    ),
                ),
                patch.object(setup, "_enable_board_can_transceivers"),
                patch.object(setup, "_JETSON_RELEASE", net_dir / "missing"),
                patch.object(setup, "_is_can_interface", return_value=True),
                patch.object(
                    setup, "_interface_usb_device_identity", return_value=None
                ),
                patch.object(setup, "_configured_profile_usb_serials", return_value={}),
                patch.object(
                    setup,
                    "_hub_model_of_interface",
                    side_effect=lambda name: None if name == "can9" else CAN_HUB_REV2,
                ),
            ):
                self.assertEqual(setup._direct_arm_candidates(set()), ["can9"])


class ResetScriptTest(unittest.TestCase):
    def _run(self, product: str) -> tuple[list[str], list[str]]:
        """Run the reset script against a fake hub: (ip log, usbreset log)."""
        with tempfile.TemporaryDirectory(dir="/tmp") as scratch:
            root = Path(scratch)
            hub = root / "usb" / "1-1"
            interface = hub / "1-1:1.0"
            interface.mkdir(parents=True)
            hub.joinpath("product").write_text(f"{product}\n")
            hub.joinpath("busnum").write_text("1\n")
            hub.joinpath("devnum").write_text("4\n")
            net = root / "net"
            for name in (setup.CAN_LEFT, setup.CAN_RIGHT):
                (net / name).mkdir(parents=True)
                (net / name / "device").symlink_to(interface)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            ip_log, reset_log, bringup_log = (
                root / "ip.log",
                root / "usbreset.log",
                root / "bringup.log",
            )
            for tool, log in (("ip", ip_log), ("usbreset", reset_log)):
                stub = bin_dir / tool
                stub.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\nexit 0\n')
                stub.chmod(0o755)
            for tool in ("flock", "sleep"):
                stub = bin_dir / tool
                stub.write_text("#!/bin/bash\nexit 0\n")
                stub.chmod(0o755)
            bringup = root / "startup.sh"
            bringup.write_text(f'#!/bin/bash\necho "$*" >> "{bringup_log}"\n')
            lock = root / "lock"
            lock.write_text("")
            script = (
                setup._reset_script_text()
                .replace("/sys/class/net/", f"{net}/")
                .replace(str(setup._GLOBAL_LOCK_FILE), str(lock))
                .replace(str(setup._AXOL_PROFILE.cron_script), str(bringup))
            )
            path = root / "reset.sh"
            path.write_text(script)
            subprocess.run(
                ["bash", str(path)],
                check=True,
                env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": scratch},
                capture_output=True,
            )

            def read(log: Path) -> list[str]:
                return log.read_text().splitlines() if log.exists() else []

            self.assertEqual(read(bringup_log), [setup._ONLY_DOWN_ARG])
            # Neither board is reauthorized: usbreset succeeded or never ran.
            self.assertFalse(hub.joinpath("authorized").exists())
            return read(ip_log), read(reset_log)

    def test_rev2_hub_cycles_only_the_arm_channels(self) -> None:
        ip, usbreset = self._run(REV2)
        self.assertEqual(usbreset, [])
        self.assertEqual(
            ip,
            [
                f"link set {setup.CAN_LEFT} down",
                f"link set {setup.CAN_RIGHT} down",
            ],
        )

    def test_rev1_hub_is_still_usb_reset(self) -> None:
        ip, usbreset = self._run(REV1)
        self.assertEqual(usbreset, ["001/004"])
        # Only the readiness check after the reset; no link is cycled here.
        self.assertTrue(all(line.startswith("link show") for line in ip))

    def test_script_text_names_neither_jelly_bus(self) -> None:
        text = setup._reset_script_text()
        self.assertIn(f'if [ "${{PRODUCT}}" = "{REV2}" ]; then', text)
        self.assertNotIn(setup.CAN_BASE, text)
        self.assertNotIn(setup.CAN_CHEST, text)


if __name__ == "__main__":
    unittest.main()
