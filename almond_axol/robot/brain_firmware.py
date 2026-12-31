"""
Axol Brain firmware update over CAN.

The board runs the jelly_legs update protocol on its own IDs: commands on
**0x480**, replies on **0x483**, image data on **0x484**. Its firmware README
(``hardware:circuits/designs/axol_brain/firmware``) is the spec. The shared
client lives in :mod:`almond_axol.robot.lift_firmware`.

The board drives only the lights, so nothing is locked during an update and it
never answers UPDATE_BEGIN as busy. The E-Stop cuts its power, which at worst
leaves it on the firmware it had.
"""

from __future__ import annotations

from ..constants import CAN_HEAD
from .lift_firmware import (
    BoardFirmwareUpdater,
    BoardSpec,
    FirmwareImage,
    FirmwareUpdateError,
)

__all__ = [
    "BRAIN",
    "CAN_HEAD",
    "BrainFirmwareUpdater",
    "FirmwareImage",
    "FirmwareUpdateError",
    "parse_image",
]

BRAIN = BoardSpec(
    name="axol_brain",
    board="the Axol Brain",
    file_kind="Axol Brain firmware file",
    ident_magic=b"axol_brain-fwid\0",
    min_version="0.1",
    id_cmd=0x480,
    id_reply=0x483,
    id_data=0x484,
    busy="busy",  # never sent: the board has nothing to wait for
    trial_lock="lights still running",
)


def parse_image(data: bytes) -> FirmwareImage:
    """Validate the board's ``firmware.bin``; raises :class:`FirmwareUpdateError`."""
    return FirmwareImage.parse(data, BRAIN)


class BrainFirmwareUpdater(BoardFirmwareUpdater):
    """Firmware updates for the Axol Brain, on the head's bus."""

    spec = BRAIN

    async def quiet_status(self) -> None:
        """No-op: the board has no status broadcast to turn off."""
