"""The CAN hub boards axol drives, told apart by their USB product string.

Both enumerate as the generic candleLight ``1d50:606f`` gs_usb device, so the
VID/PID alone says nothing; the manufacturer and product strings are ours.

- The Axol hub (rev 1): two channels, one per arm.
- The Almond CAN Hub rev 2: four channels. Channels 0 and 1 are the arm
  buses (the same roles as the Axol hub's two). Channel 2 is the head bus
  (the pan and tilt motors, named ``can_alm_axol_h``). Channel 3, the port marked "Jelly", is probed
  like a single-channel adapter for the wheel and lift buses. The board also
  bridges every bus over Ethernet (UDP); ``axol-rt hub-bridge`` presents
  those as local virtual CAN interfaces.

This module only reads sysfs; it imports nothing else from axol, so the CAN
setup, the driver installer and the firmware updater can all use it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

HUB_VID, HUB_PID = 0x1D50, 0x606F
HUB_MANUFACTURER = "Almond"


@dataclass(frozen=True)
class HubModel:
    """One hub board: how it identifies itself and how many buses it has."""

    key: str  # short name for CLI options and logs: "axol" or "rev2"
    label: str  # for messages
    product: str  # USB iProduct string
    channels: int  # gs_usb channels it enumerates


AXOL_HUB = HubModel(key="axol", label="Axol hub", product="Axol CAN Bus", channels=2)
CAN_HUB_REV2 = HubModel(
    key="rev2", label="Almond CAN Hub rev 2", product="Almond CAN Hub rev 2", channels=4
)
MODELS = (AXOL_HUB, CAN_HUB_REV2)

#: Rev 2 channel roles (gs_usb channel = netdev ``dev_id``).
REV2_ARM_CHANNELS = (0, 1)
REV2_HEAD_CHANNEL = 2
REV2_JELLY_CHANNEL = 3


def model_for(manufacturer: str | None, product: str | None) -> HubModel | None:
    """The hub model with these USB strings, or None for any other device."""
    if manufacturer != HUB_MANUFACTURER:
        return None
    return next((m for m in MODELS if m.product == product), None)


def model_by_key(key: str) -> HubModel:
    """``"axol"`` / ``"rev2"`` -> the model. Raises KeyError for anything else."""
    for model in MODELS:
        if model.key == key:
            return model
    raise KeyError(key)


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def model_of_usb_device(device: Path) -> HubModel | None:
    """The hub model of the USB device directory ``device`` (sysfs), if a hub."""
    try:
        ids = (
            int(_read(device / "idVendor") or "", 16),
            int(_read(device / "idProduct") or "", 16),
        )
    except ValueError:
        return None
    if ids != (HUB_VID, HUB_PID):
        return None
    return model_for(_read(device / "manufacturer"), _read(device / "product"))


def model_of_interface(iface: str, *, sysfs: Path = Path("/sys")) -> HubModel | None:
    """The hub model behind CAN netdev ``iface``, or None (other adapter, vcan)."""
    try:
        interface = (sysfs / "class" / "net" / iface / "device").resolve(strict=True)
    except OSError:
        return None
    return model_of_usb_device(interface.parent)
