"""Keep the arm hubs on the firmware this package ships.

Two boards are supported (:mod:`almond_axol.hub.models`): the Axol hub, an
RP2350 that bridges the two arm CAN buses to USB as a gs_usb device, and the
Almond CAN Hub rev 2, which bridges four buses to USB and Ethernet. Each has
its own bundled image and version; a hub is only ever flashed with the image
for its own model. Its firmware decides what
happens to motor commands when the bus dies — whether a setpoint parked behind
an e-stop can still reach the motors when they are powered back on — so a
robot must not keep running an old build. :func:`ensure_hub_firmware` runs on
every bring-up (``Axol.connect()`` and the realtime ``enable()``): it reads
the hub's version from sysfs (its USB ``bcdDevice``, readable unprivileged)
and reflashes it over USB when it is older than the bundled version for its
model (:func:`bundled_version`). A rev 2 hub reached only over Ethernet is
not flashed (the bootloader needs USB).

Flashing needs root (usbfs control transfer, mounting the bootloader's disk).
The hosted ``axol serve`` is root; an interactive session (bring-up, or
``axol hub.flash`` itself) escalates through ``sudo`` like the CAN bring-up
does, and a bring-up that cannot escalate keeps running on the old firmware
with a warning naming ``axol hub.flash``.

Reflashing reboots the hub, so its buses go silent for a few seconds (all
four on a rev 2 hub, including the wheel bus on its Jelly port).
Motors keep executing their last command meanwhile (the arms set no CAN
timeout), and the reboot itself discards anything the old firmware had
queued. An Axol hub whose firmware predates the reflash request (before
2026-08-17) cannot be rebooted into its bootloader from the host; it needs one manual
flash (flip the BOOTSEL switch next to its USB port and replug it, then
``axol hub.flash``, then flip the switch back and replug it again).
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import glob
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .models import (
    AXOL_HUB,
    CAN_HUB_REV2,
    HUB_MANUFACTURER,  # noqa: F401  (re-exported)
    HUB_PID,  # noqa: F401  (re-exported)
    HUB_VID,  # noqa: F401  (re-exported)
    HubModel,
    model_of_usb_device,
)

_logger = logging.getLogger(__name__)

#: BCD firmware version of the bundled Axol hub image (0x0200 = 2.00): the
#: ``AXOL_HUB_FW_VERSION`` it was built with. The test suite checks the image
#: itself reports it.
FIRMWARE_VERSION = 0x0201

#: The bundled Axol hub image. The source lives in the circuits-py repository
#: (``designs/axol_hub/firmware``); this is its built ``firmware.uf2``, copied
#: here when the firmware changes, together with a :data:`FIRMWARE_VERSION`
#: bump to the new ``AXOL_HUB_FW_VERSION``.
FIRMWARE_PATH = Path(__file__).resolve().parent / "axol_hub.uf2"

#: The same pair for the Almond CAN Hub rev 2: circuits-py
#: ``designs/almond_can_hub/firmware_rev2``, its ``FW_VERSION`` file and the
#: UF2 ``make`` builds there.
REV2_FIRMWARE_VERSION = 0x0301
REV2_FIRMWARE_PATH = Path(__file__).resolve().parent / "almond_can_hub_rev2.uf2"

BOOT_VID, BOOT_PID = 0x2E8A, 0x000F  # RP2350 bootrom
HUB_PRODUCT = AXOL_HUB.product

_BUNDLED = {
    AXOL_HUB.key: (FIRMWARE_VERSION, FIRMWARE_PATH),
    CAN_HUB_REV2.key: (REV2_FIRMWARE_VERSION, REV2_FIRMWARE_PATH),
}


def bundled_version(model: HubModel) -> int:
    """The firmware version this package ships for ``model``."""
    return _BUNDLED[model.key][0]


def bundled_image(model: HubModel) -> Path:
    """The firmware image this package ships for ``model``."""
    return _BUNDLED[model.key][1]


# Vendor control requests (firmware.c). Device recipient, so they work while
# gs_usb has the interface claimed.
AXOL_BREQ_RESET_INFO = 0xFE
AXOL_BREQ_BOOTLOADER = 0xFF
_VENDOR_IN = 0xC0
_VENDOR_OUT = 0x40

_SYSFS = Path("/sys")

# Warn once per hub per process when an outdated hub cannot be flashed, not on
# every reconnect.
_warned: set[str] = set()


class HubFirmwareError(RuntimeError):
    """The hub could not be brought onto the bundled firmware."""


@dataclass(frozen=True)
class Hub:
    """An attached hub, located through sysfs."""

    port: str  # USB port path, e.g. "1-3" — stable across re-enumeration
    serial: str
    version: int  # bcdDevice
    model: HubModel = AXOL_HUB

    @property
    def bundled_version(self) -> int:
        return bundled_version(self.model)

    @property
    def outdated(self) -> bool:
        return self.version < self.bundled_version


def format_version(version: int) -> str:
    """``0x0200`` -> ``"2.00"`` (the BCD bcdDevice convention)."""
    return f"{version >> 8:x}.{version & 0xFF:02x}"


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _usb_ids(device: Path) -> tuple[int, int] | None:
    vid, pid = _read(device / "idVendor"), _read(device / "idProduct")
    if vid is None or pid is None:
        return None
    try:
        return int(vid, 16), int(pid, 16)
    except ValueError:
        return None


def _hub_at(device: Path) -> Hub | None:
    """The hub at USB device directory ``device``, or None if it is not one."""
    model = model_of_usb_device(device)
    if model is None:
        return None
    try:
        version = int(_read(device / "bcdDevice") or "", 16)
    except ValueError:
        return None
    return Hub(
        port=device.name,
        serial=_read(device / "serial") or "",
        version=version,
        model=model,
    )


def hubs_for_channels(channels: list[str], *, sysfs: Path = _SYSFS) -> list[Hub]:
    """The hubs behind the given CAN interfaces (deduplicated).

    Interfaces that are missing, or that sit on some other adapter (a bench
    candleLight, the Jetson's mttcan), are skipped.
    """
    hubs: dict[str, Hub] = {}
    for channel in channels:
        # /sys/class/net/<if>/device is the USB interface; its parent is the device.
        interface = sysfs / "class" / "net" / channel / "device"
        try:
            device = interface.resolve(strict=True).parent
        except OSError:
            continue
        hub = _hub_at(device)
        if hub is not None:
            hubs.setdefault(hub.port, hub)
    return list(hubs.values())


def _usb_devices(sysfs: Path) -> list[Path]:
    """Every USB device directory (interfaces like ``1-3:1.0`` excluded)."""
    root = sysfs / "bus" / "usb" / "devices"
    return [d for d in sorted(root.glob("*")) if ":" not in d.name]


def attached_hubs(*, sysfs: Path = _SYSFS) -> list[Hub]:
    """Every hub on USB, whether or not its CAN interfaces exist.

    The arm hub and the Mantis hub are the same board on the same firmware,
    so both are found, as is a hub whose interfaces never came up (no
    ``gs_usb``, not set up yet) that :func:`hubs_for_channels` cannot see.
    """
    hubs = (_hub_at(device) for device in _usb_devices(sysfs))
    return [hub for hub in hubs if hub is not None]


def bootloader_ports(*, sysfs: Path = _SYSFS) -> list[str]:
    """USB ports of RP2350s sitting in their bootrom.

    A hub is there after a replug with its BOOTSEL switch on, after an
    interrupted flash, or when it has no firmware. The bootrom carries no
    identity of its own, so this can be any RP2350 board.
    """
    return [
        device.name
        for device in _usb_devices(sysfs)
        if _usb_ids(device) == (BOOT_VID, BOOT_PID)
    ]


def _usb_device(port: str, sysfs: Path = _SYSFS) -> Path:
    return sysfs / "bus" / "usb" / "devices" / port


def _devnode(device: Path) -> str:
    bus, num = _read(device / "busnum"), _read(device / "devnum")
    if bus is None or num is None:
        raise HubFirmwareError(f"USB device {device.name} disappeared")
    return f"/dev/bus/usb/{int(bus):03d}/{int(num):03d}"


class _CtrlTransfer(ctypes.Structure):
    _fields_ = [
        ("bRequestType", ctypes.c_uint8),
        ("bRequest", ctypes.c_uint8),
        ("wValue", ctypes.c_uint16),
        ("wIndex", ctypes.c_uint16),
        ("wLength", ctypes.c_uint16),
        ("timeout", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
    ]


# _IOWR('U', 0, struct usbdevfs_ctrltransfer)
_USBDEVFS_CONTROL = (3 << 30) | (ctypes.sizeof(_CtrlTransfer) << 16) | (ord("U") << 8)


def _control(devnode: str, request_type: int, request: int, length: int = 0) -> bytes:
    """One usbfs control transfer (root). Raises OSError as the kernel reports it."""
    buf = ctypes.create_string_buffer(max(length, 1))
    xfer = _CtrlTransfer(
        request_type, request, 0, 0, length, 1000, ctypes.cast(buf, ctypes.c_void_p)
    )
    fd = os.open(devnode, os.O_RDWR)
    try:
        n = fcntl.ioctl(fd, _USBDEVFS_CONTROL, xfer)
    finally:
        os.close(fd)
    return buf.raw[:n]


def reset_info(hub: Hub, *, sysfs: Path = _SYSFS) -> dict[str, int] | None:
    """Why the hub last reset and how long it has been up (root), if it can say."""
    import struct

    try:
        raw = _control(
            _devnode(_usb_device(hub.port, sysfs)),
            _VENDOR_IN,
            AXOL_BREQ_RESET_INFO,
            64,
        )
        version, chip_reset, wd_reason, bod, uptime_us = struct.unpack_from(
            "<IIIIQ", raw
        )
    except (OSError, struct.error):
        return None
    return {
        "info_version": version,
        "chip_reset": chip_reset,
        "watchdog_reason": wd_reason,
        "bod": bod,
        "uptime_us": uptime_us,
    }


def _wait_for(predicate, timeout_s: float, what: str):
    deadline = time.monotonic() + timeout_s
    while True:
        result = predicate()
        if result:
            return result
        if time.monotonic() >= deadline:
            raise HubFirmwareError(f"timed out waiting for {what}")
        time.sleep(0.2)


def _in_bootloader(port: str, sysfs: Path) -> bool:
    return _usb_ids(_usb_device(port, sysfs)) == (BOOT_VID, BOOT_PID)


def _bootloader_disk(port: str, sysfs: Path, *, whole_disk: bool = False) -> str | None:
    """The FAT partition the bootrom at ``port`` exposes.

    The disk shows up in sysfs before the kernel has read its partition
    table, so a bare disk is not an answer yet: mounting ``/dev/sda`` in that
    window fails (no FAT at sector 0, it is the MBR) and strands the hub in
    its bootloader. ``whole_disk`` accepts the bare disk, for a bootrom that
    presents one without a partition table.
    """
    device = _usb_device(port, sysfs)
    for block in sorted(glob.glob(f"{device}/{port}:*/host*/target*/*/block/*")):
        name = os.path.basename(block)
        if (Path(block) / f"{name}1").exists():
            return f"/dev/{name}1"
        return f"/dev/{name}" if whole_disk else None
    return None


def _copy_uf2(disk: str, image: Path) -> None:
    """Write ``image`` to the bootloader's disk.

    The bootrom reboots the moment the last block lands, so the disk can
    vanish under the tail of the write, the fsync, or the close. An I/O error
    here therefore says nothing about whether the flash took; the caller
    decides that by waiting for the hub to come back (:func:`flash`).
    """
    mounted = subprocess.run(
        ["findmnt", "-n", "-o", "TARGET", "-S", disk], capture_output=True, text=True
    ).stdout.strip()
    own_mount = None
    if not mounted:
        own_mount = tempfile.mkdtemp(prefix="axol-hub-uf2-")
        # The device node can trail its sysfs entry by a moment, so a mount
        # that fails right as the disk appears is retried before giving up.
        deadline = time.monotonic() + 5
        while True:
            result = subprocess.run(
                ["mount", disk, own_mount], capture_output=True, text=True
            )
            if result.returncode == 0 or time.monotonic() >= deadline:
                break
            time.sleep(0.5)
        if result.returncode != 0:
            os.rmdir(own_mount)
            raise HubFirmwareError(
                f"could not mount the bootloader disk {disk}: "
                f"{(result.stderr or '').strip() or result.returncode}"
            )
        mounted = own_mount
    try:
        target = os.path.join(mounted, image.name)
        with open(image, "rb") as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
    except OSError as exc:
        _logger.debug("bootloader disk went away during the copy: %s", exc)
    finally:
        if own_mount:
            # The disk may already be gone; a lazy unmount cleans up either way.
            subprocess.run(["umount", "-l", own_mount], capture_output=True)
            try:
                os.rmdir(own_mount)
            except OSError:
                pass


def flash(
    port: str,
    *,
    image: Path | None = None,
    model: HubModel | None = None,
    sysfs: Path = _SYSFS,
) -> int:
    """Reflash the hub at USB port ``port`` (root). Returns its new version.

    Works from a running hub (it is asked to reboot into its bootloader) or
    from one already sitting in the bootloader — e.g. after an interrupted
    flash, or the manual BOOTSEL flash an old hub needs.

    A running hub says which model it is, and gets that model's bundled image;
    ``model`` must then match it. The bootrom does not say which board it
    belongs to, so for a hub already in its bootloader ``model`` picks the
    image (default: the Axol hub, the board that needs manual flashes).
    ``image`` overrides the bundled image.
    """
    if os.geteuid() != 0:
        raise HubFirmwareError("flashing a hub needs root")
    device = _usb_device(port, sysfs)
    running = None if _in_bootloader(port, sysfs) else _hub_at(device)
    if running is not None:
        if model is not None and model != running.model:
            raise HubFirmwareError(
                f"the hub at USB port {port} is an {running.model.label}, "
                f"not an {model.label}"
            )
        model = running.model
    model = model or AXOL_HUB
    image = image or bundled_image(model)
    if not image.is_file():
        raise HubFirmwareError(f"hub firmware image missing: {image}")
    if not _in_bootloader(port, sysfs):
        if running is None:
            raise HubFirmwareError(f"no hub at USB port {port}")
        try:
            _control(_devnode(device), _VENDOR_OUT, AXOL_BREQ_BOOTLOADER)
        except OSError as exc:
            if exc.errno == errno.EPIPE:
                # Stalled: the firmware does not know the request.
                raise HubFirmwareError(
                    f"the {model.label} at USB port {port} runs firmware too old to "
                    "update over USB. Flash it once by hand: flip the BOOTSEL "
                    "switch next to its USB port, replug the hub, then run "
                    "`axol hub.flash`"
                ) from exc
            # Otherwise the hub most likely rebooted before the status stage.
        _wait_for(lambda: _in_bootloader(port, sysfs), 10, "the hub's bootloader")
    try:
        disk = _wait_for(
            lambda: _bootloader_disk(port, sysfs), 15, "the bootloader's USB disk"
        )
    except HubFirmwareError:
        disk = _bootloader_disk(port, sysfs, whole_disk=True)
        if disk is None:
            raise
    _copy_uf2(disk, image)
    try:
        hub = _wait_for(lambda: _hub_at(device), 20, "the hub to restart")
    except HubFirmwareError:
        if _in_bootloader(port, sysfs):
            # The bootrom reboots once the image lands; with the BOOTSEL
            # switch still on (a manual flash) it comes straight back to the
            # bootloader, and the switch is only read at power-on.
            raise HubFirmwareError(
                f"the hub at USB port {port} restarted into its bootloader "
                "again. If its BOOTSEL switch is on, flip it back and replug "
                "the hub to start the new firmware. Otherwise run "
                "`axol hub.flash` again"
            ) from None
        raise
    if hub.model != model:
        # Only possible after a bootloader flash with the wrong --model.
        raise HubFirmwareError(
            f"the board at USB port {port} came back as an {hub.model.label} "
            f"after flashing the {model.label} image. Flash it again with "
            f"`axol hub.flash --port {port} --model {hub.model.key}`"
        )
    return hub.version


def _wait_for_channels(channels: list[str], timeout_s: float = 15.0) -> None:
    """After a hub restart, wait for its interfaces to be back up.

    The hotplug unit ``axol can.setup`` installs brings them up on
    re-enumeration; configure them directly if it has not within the timeout.
    """
    from ..cli.can.setup import bring_up_interfaces, iface_up

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(iface_up(ch) for ch in channels):
            return
        time.sleep(0.25)
    bring_up_interfaces(channels)


def ensure_hub_firmware(channels: list[str], *, sysfs: Path = _SYSFS) -> list[Hub]:
    """Reflash any hub behind ``channels`` that runs older firmware.

    Interfaces without a USB hub behind them (a rev 2 hub's buses bridged
    over Ethernet, another adapter) are skipped.

    Must run while nobody owns the interfaces (the same window as the stale
    queue purge): the hub reboots and its netdevs are recreated. Returns the
    hubs that were reflashed (as they were before the flash).

    Raises:
        HubFirmwareError: A flash started and the hub did not come back as a
            CAN adapter (stuck in its bootloader, or gone), so the buses are
            unusable. An outdated hub that is still running — it could not be
            flashed from here (no root, firmware too old to reboot itself) or
            came back on the old image — is logged instead, not retried in
            this process, and the bring-up continues on the old firmware.
    """
    if os.environ.get("AXOL_HUB_FLASH", "1") == "0":
        return []
    outdated = [
        hub
        for hub in hubs_for_channels(channels, sysfs=sysfs)
        # A hub that already failed to update in this process is not retried
        # on every reconnect (each attempt may prompt for sudo).
        if hub.outdated and hub.port not in _warned
    ]
    flashed: list[Hub] = []
    attempted = False
    for hub in outdated:
        _logger.warning(
            "%s %s (USB %s) runs firmware %s; updating to %s — its buses go "
            "quiet for a few seconds",
            hub.model.label,
            hub.serial,
            hub.port,
            format_version(hub.version),
            format_version(hub.bundled_version),
        )
        # From here the hub may have rebooted (and its netdevs been
        # recreated) whatever the outcome.
        attempted = True
        try:
            if os.geteuid() == 0:
                new_version = flash(hub.port, model=hub.model, sysfs=sysfs)
            else:
                new_version = flash_via_sudo(hub.port, model=hub.model, sysfs=sysfs)
        except HubFirmwareError as exc:
            if not _in_bootloader(hub.port, sysfs) and _hub_at(
                _usb_device(hub.port, sysfs)
            ):
                # Never left the old firmware: the buses still work.
                _warned.add(hub.port)
                _logger.error("%s firmware update skipped: %s", hub.model.label, exc)
                continue
            raise
        if new_version < hub.bundled_version:
            # Back up and working, just not on the new image (a wrong image,
            # an interrupted copy): carry on rather than refuse the robot.
            _warned.add(hub.port)
            _logger.error(
                "%s at USB %s came back on firmware %s after flashing %s",
                hub.model.label,
                hub.port,
                format_version(new_version),
                format_version(hub.bundled_version),
            )
            continue
        _logger.warning(
            "%s %s updated to firmware %s",
            hub.model.label,
            hub.serial,
            format_version(new_version),
        )
        flashed.append(hub)
    if attempted:
        _wait_for_channels(channels)
    return flashed


def flash_via_sudo(
    port: str, *, model: HubModel | None = None, sysfs: Path = _SYSFS
) -> int:
    """:func:`flash` run as root through ``sudo`` (prompts on a terminal)."""
    from ..utils.sudo import run_root

    command = [sys.executable, "-m", "almond_axol.hub", "flash", "--port", port]
    if model is not None:
        command += ["--model", model.key]
    proc = run_root(command)
    if proc.returncode != 0:
        # The flash reports its failure on stderr (``ERROR: ...``), as does
        # sudo when it cannot escalate; either way the last line says why.
        lines = [ln for ln in (proc.stderr or "").splitlines() if ln.strip()]
        detail = lines[-1].removeprefix("ERROR: ") if lines else ""
        raise HubFirmwareError(detail or f"the sudo flash exited {proc.returncode}")
    updated = _hub_at(_usb_device(port, sysfs))
    if updated is None:
        raise HubFirmwareError(f"the hub at USB {port} did not come back")
    return updated.version
