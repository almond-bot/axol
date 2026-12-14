"""The Almond CAN Hub rev 2 next to the Axol hub: identity, firmware, driver.

Both boards enumerate as gs_usb 1d50:606f; only their USB product strings
tell them apart, and each must only ever get its own firmware image. The
rev 2 hub has four channels, which mainline gs_usb refuses before 6.18.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from almond_axol.cli import build_parser
from almond_axol.cli import hub as hub_cli
from almond_axol.cli.can import driver
from almond_axol.constants import CAN_LEFT
from almond_axol.hub import firmware as hub_fw
from almond_axol.hub import models
from tests.test_hub_firmware import _FakeSysfs, _uf2_payload

_REV2 = "Almond CAN Hub rev 2"


class ModelTest(unittest.TestCase):
    def test_product_strings_pick_the_model(self) -> None:
        self.assertIs(models.model_for("Almond", "Axol CAN Bus"), models.AXOL_HUB)
        self.assertIs(models.model_for("Almond", _REV2), models.CAN_HUB_REV2)
        self.assertIsNone(models.model_for("bytewerk", _REV2))
        self.assertIsNone(models.model_for("Almond", "candleLight"))
        self.assertIs(models.model_by_key("rev2"), models.CAN_HUB_REV2)
        with self.assertRaises(KeyError):
            models.model_by_key("rev3")

    def test_sysfs_device_and_interface(self) -> None:
        sysfs = _FakeSysfs(Path(self.enterContext(tempfile.TemporaryDirectory())))
        device = sysfs.usb("1-3", product=_REV2, version=0x0301)
        sysfs.usb("1-4", vid=0x1209, pid=0x2323, product=_REV2)
        sysfs.netdev("can0", "1-3")
        self.assertIs(models.model_of_usb_device(device), models.CAN_HUB_REV2)
        self.assertIsNone(
            models.model_of_usb_device(sysfs.root / "bus" / "usb" / "devices" / "1-4")
        )
        self.assertIs(
            models.model_of_interface("can0", sysfs=sysfs.root), models.CAN_HUB_REV2
        )
        self.assertIsNone(models.model_of_interface("vcan0", sysfs=sysfs.root))


class BundledRev2ImageTest(unittest.TestCase):
    def test_image_reports_the_bundled_version(self) -> None:
        payload = _uf2_payload(hub_fw.REV2_FIRMWARE_PATH)
        descriptor = struct.pack(
            "<HHH", hub_fw.HUB_VID, hub_fw.HUB_PID, hub_fw.REV2_FIRMWARE_VERSION
        )
        self.assertIn(descriptor, payload)
        self.assertIn(_REV2.encode(), payload)

    def test_each_model_has_its_own_image(self) -> None:
        self.assertEqual(hub_fw.bundled_image(models.AXOL_HUB), hub_fw.FIRMWARE_PATH)
        self.assertEqual(
            hub_fw.bundled_image(models.CAN_HUB_REV2), hub_fw.REV2_FIRMWARE_PATH
        )
        self.assertNotIn(b"Axol CAN Bus", _uf2_payload(hub_fw.REV2_FIRMWARE_PATH))


class Rev2DiscoveryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sysfs = _FakeSysfs(Path(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(patch.object(hub_fw, "_warned", set()))
        self.enterContext(patch.dict(os.environ, {"AXOL_HUB_FLASH": "1"}))
        self.enterContext(patch.object(hub_fw, "_wait_for_channels"))
        self.enterContext(patch.object(hub_fw.os, "geteuid", return_value=0))

    def test_rev2_hub_is_compared_with_its_own_bundled_version(self) -> None:
        # 3.00 is outdated for a rev 2 hub although it is above the Axol
        # hub's 2.01.
        self.sysfs.usb("1-3", product=_REV2, version=0x0300, serial="E6633861")
        self.sysfs.usb("1-4", version=0x0201)
        hubs = hub_fw.attached_hubs(sysfs=self.sysfs.root)
        self.assertEqual(
            [(h.port, h.model.key, h.outdated) for h in hubs],
            [("1-3", "rev2", True), ("1-4", "axol", False)],
        )
        self.assertEqual(hubs[0].bundled_version, hub_fw.REV2_FIRMWARE_VERSION)

    def test_an_outdated_rev2_hub_is_flashed_as_rev2(self) -> None:
        self.sysfs.usb("1-3", product=_REV2, version=0x0300)
        self.sysfs.netdev(CAN_LEFT, "1-3")
        with patch.object(
            hub_fw, "flash", return_value=hub_fw.REV2_FIRMWARE_VERSION
        ) as flash:
            flashed = hub_fw.ensure_hub_firmware([CAN_LEFT], sysfs=self.sysfs.root)
        flash.assert_called_once_with(
            "1-3", model=models.CAN_HUB_REV2, sysfs=self.sysfs.root
        )
        self.assertEqual([h.model for h in flashed], [models.CAN_HUB_REV2])

    def test_a_current_rev2_hub_is_left_alone(self) -> None:
        self.sysfs.usb("1-3", product=_REV2, version=hub_fw.REV2_FIRMWARE_VERSION)
        self.sysfs.netdev(CAN_LEFT, "1-3")
        with patch.object(hub_fw, "flash", side_effect=AssertionError("flashed")):
            self.assertEqual(
                hub_fw.ensure_hub_firmware([CAN_LEFT], sysfs=self.sysfs.root), []
            )

    def test_bridged_interfaces_have_no_usb_hub(self) -> None:
        # A rev 2 hub's buses bridged over Ethernet are vcan interfaces.
        (self.sysfs.root / "class" / "net" / CAN_LEFT).mkdir(parents=True)
        with patch.object(hub_fw, "flash", side_effect=AssertionError("flashed")):
            self.assertEqual(
                hub_fw.ensure_hub_firmware([CAN_LEFT], sysfs=self.sysfs.root), []
            )


class Rev2FlashTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sysfs = _FakeSysfs(Path(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(patch.object(hub_fw.os, "geteuid", return_value=0))

    def _bootloader_then(self, device: Path, product: str, version: int):
        copied: list[Path] = []

        def reboot_to_bootloader(*_a, **_k) -> bytes:
            self.sysfs.usb("1-3", vid=hub_fw.BOOT_VID, pid=hub_fw.BOOT_PID)
            block = device / "1-3:1.0" / "host0" / "target0:0:0" / "0:0:0:0"
            (block / "block" / "sda" / "sda1").mkdir(parents=True)
            return b""

        def copy(_disk: str, image: Path) -> None:
            copied.append(image)
            self.sysfs.usb(
                "1-3",
                vid=hub_fw.HUB_VID,
                pid=hub_fw.HUB_PID,
                product=product,
                version=version,
            )

        return reboot_to_bootloader, copy, copied

    def test_a_running_rev2_hub_gets_the_rev2_image(self) -> None:
        device = self.sysfs.usb("1-3", product=_REV2, version=0x0300)
        reboot, copy, copied = self._bootloader_then(
            device, _REV2, hub_fw.REV2_FIRMWARE_VERSION
        )
        with (
            patch.object(hub_fw, "_control", side_effect=reboot),
            patch.object(hub_fw, "_copy_uf2", side_effect=copy),
        ):
            version = hub_fw.flash("1-3", sysfs=self.sysfs.root)
        self.assertEqual(copied, [hub_fw.REV2_FIRMWARE_PATH])
        self.assertEqual(version, hub_fw.REV2_FIRMWARE_VERSION)

    def test_a_model_that_does_not_match_the_running_hub_is_refused(self) -> None:
        self.sysfs.usb("1-3", version=0x0201)
        with (
            patch.object(hub_fw, "_control", side_effect=AssertionError("rebooted")),
            self.assertRaises(hub_fw.HubFirmwareError) as raised,
        ):
            hub_fw.flash("1-3", model=models.CAN_HUB_REV2, sysfs=self.sysfs.root)
        self.assertIn("is an Axol hub", str(raised.exception))

    def test_a_bootloader_comes_back_as_the_other_model(self) -> None:
        # The bootrom cannot say which board it is: flashing a rev 2 hub's
        # bootloader with the default (Axol hub) image is caught afterwards.
        device = self.sysfs.usb("1-3", vid=hub_fw.BOOT_VID, pid=hub_fw.BOOT_PID)
        _reboot, copy, copied = self._bootloader_then(
            device, "Axol CAN Bus", hub_fw.FIRMWARE_VERSION
        )
        (
            device
            / "1-3:1.0"
            / "host0"
            / "target0:0:0"
            / "0:0:0:0"
            / "block"
            / "sda"
            / "sda1"
        ).mkdir(parents=True)
        with (
            patch.object(hub_fw, "_copy_uf2", side_effect=copy),
            self.assertRaises(hub_fw.HubFirmwareError) as raised,
        ):
            hub_fw.flash("1-3", model=models.CAN_HUB_REV2, sysfs=self.sysfs.root)
        self.assertEqual(copied, [hub_fw.REV2_FIRMWARE_PATH])
        self.assertIn("--model axol", str(raised.exception))

    def test_sudo_flash_passes_the_model(self) -> None:
        self.sysfs.usb("1-3", product=_REV2, version=hub_fw.REV2_FIRMWARE_VERSION)
        done = SimpleNamespace(returncode=0, stderr="", stdout="")
        with (
            patch.object(hub_fw, "_SYSFS", self.sysfs.root),
            patch("almond_axol.utils.sudo.run_root", return_value=done) as run_root,
        ):
            hub_fw.flash_via_sudo(
                "1-3", model=models.CAN_HUB_REV2, sysfs=self.sysfs.root
            )
        self.assertEqual(run_root.call_args.args[0][-2:], ["--model", "rev2"])


class Rev2CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.bootloaders = self.enterContext(
            patch.object(hub_fw, "bootloader_ports", return_value=[])
        )
        self.flash = self.enterContext(
            patch.object(hub_fw, "flash", return_value=hub_fw.REV2_FIRMWARE_VERSION)
        )
        self.enterContext(patch.object(hub_cli.os, "geteuid", return_value=0))

    def _run(self, *argv: str) -> str:
        args = build_parser().parse_args(list(argv))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            args.func(args)
        return out.getvalue()

    def test_info_names_the_model_and_its_bundled_version(self) -> None:
        rev2 = hub_fw.Hub("1-3", "E663", 0x0300, models.CAN_HUB_REV2)
        with (
            patch.object(hub_fw, "attached_hubs", return_value=[rev2]),
            patch.object(hub_fw, "reset_info", return_value=None),
        ):
            out = self._run("hub.info")
        self.assertIn("Almond CAN Hub rev 2 E663 (USB 1-3)", out)
        self.assertIn("3.00 (outdated; bundled 3.01)", out)

    def test_a_bootloader_is_flashed_with_the_model_asked_for(self) -> None:
        with patch.object(hub_fw, "attached_hubs") as lookup:
            out = self._run("hub.flash", "--port", "1-5", "--model", "rev2")
        lookup.assert_not_called()
        self.flash.assert_called_once_with("1-5", model=models.CAN_HUB_REV2)
        self.assertIn("Almond CAN Hub rev 2 firmware 3.01", out)

    def test_running_hubs_pick_their_own_image(self) -> None:
        # --model only applies to bootloaders when no --port is given.
        old_axol = hub_fw.Hub("1-4", "BBB", 0x0100)
        with patch.object(hub_fw, "attached_hubs", return_value=[old_axol]):
            self._run("hub.flash", "--model", "rev2")
        self.flash.assert_called_once_with("1-4")


class FourChannelDriverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sysfs = _FakeSysfs(Path(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(
            patch.object(
                driver, "_USB_DEVICES", self.sysfs.root / "bus" / "usb" / "devices"
            )
        )
        self.enterContext(
            patch.object(driver, "_selected_driver_path", return_value="(builtin)")
        )

    def _kernel(self, release: str):
        return patch.object(
            driver.os, "uname", return_value=SimpleNamespace(release=release)
        )

    def test_native_driver_needs_6_18_while_a_rev2_hub_is_attached(self) -> None:
        self.sysfs.usb("1-3", product=_REV2)
        with self._kernel("6.17.9"):
            self.assertFalse(driver._selected_driver_has_hub_fixes())
        with self._kernel("6.18.50+rpt-rpi-2712"):
            self.assertTrue(driver._selected_driver_has_hub_fixes())

    def test_an_axol_hub_alone_keeps_the_6_13_boundary(self) -> None:
        self.sysfs.usb("1-3")
        with self._kernel("6.13.0"):
            self.assertTrue(driver._selected_driver_has_hub_fixes())

    def test_vendored_module_is_kept_for_a_rev2_hub(self) -> None:
        self.sysfs.usb("1-3", product=_REV2)
        with (
            patch.object(
                driver,
                "_selected_driver_path",
                return_value="/lib/modules/x/updates/gs_usb.ko",
            ),
            patch.object(driver, "_selected_driver_is_native", return_value=False),
            patch.object(
                driver, "_module_field", return_value=driver._VENDORED_MODULE_VERSION
            ),
            self._kernel("6.6.0"),
        ):
            self.assertTrue(driver._selected_driver_has_hub_fixes())

    def test_four_channels_are_an_expected_topology(self) -> None:
        self.assertIn((0, 1, 2, 3), driver._EXPECTED_USB_TOPOLOGIES[("1d50", "606f")])

    def test_vendored_module_takes_four_channels(self) -> None:
        source = (driver._SRC_DIR / "gs_usb.c").read_text()
        match = re.search(r"^#define GS_MAX_INTF (\d+)$", source, re.MULTILINE)
        self.assertIsNotNone(match)
        self.assertGreaterEqual(int(match.group(1)), models.CAN_HUB_REV2.channels)


if __name__ == "__main__":
    unittest.main()
