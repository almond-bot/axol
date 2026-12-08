"""The CAN hubs: the Axol hub (both arms over USB) and the Almond CAN Hub rev 2.

Their firmware sources live in the circuits-py repository
(``designs/axol_hub/firmware`` and ``designs/almond_can_hub/firmware_rev2``);
the built images ship here (``axol_hub.uf2``, ``almond_can_hub_rev2.uf2``) and
:func:`ensure_hub_firmware` keeps attached hubs on them (see
:mod:`almond_axol.hub.firmware` and :mod:`almond_axol.hub.models`).
"""

from .firmware import (
    FIRMWARE_VERSION,
    REV2_FIRMWARE_VERSION,
    Hub,
    HubFirmwareError,
    bundled_version,
    ensure_hub_firmware,
    flash,
    format_version,
    hubs_for_channels,
)
from .models import AXOL_HUB, CAN_HUB_REV2, HubModel

__all__ = [
    "AXOL_HUB",
    "CAN_HUB_REV2",
    "FIRMWARE_VERSION",
    "REV2_FIRMWARE_VERSION",
    "Hub",
    "HubFirmwareError",
    "HubModel",
    "bundled_version",
    "ensure_hub_firmware",
    "flash",
    "format_version",
    "hubs_for_channels",
]
