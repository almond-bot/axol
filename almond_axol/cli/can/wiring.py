"""Does each saved CAN adapter still carry the device it was set up for?

A separate (single-channel) adapter is pinned by USB serial, which says
nothing about the cable plugged into it. When the CAN cables move, an arm can
sit behind Jelly's interface name, or Jelly behind an arm's. This is the short
read-only check made before anything connects or runs: it asks each bus who is
there and reports only a positive contradiction. A silent bus is no evidence,
because an unpowered Jelly or a pressed E-stop looks the same.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from ...constants import CAN_BASE, CAN_CHEST, CAN_LEFT, CAN_RIGHT
from . import setup

BusDevice = Literal["arm", "jelly"]

# Shown to the operator when a connect or a run is refused for this.
CABLES_MOVED = (
    "A CAN cable was moved to a different adapter, so nothing was started. "
    "The hardware is being checked. Show which arm is which when the panel asks, "
    "then try again."
)
CABLES_MOVED_RUN_SETUP = (
    "A CAN cable was moved to a different adapter, so nothing was started. "
    "Run `axol can.setup` in a terminal, then try again."
)

_ATTEMPTS = 2
_WINDOW_S = 0.4

# SET_RATE 0 first: any frame wakes the lift controller's status broadcast.
_FRAMES: tuple[tuple[int, bytes], ...] = (
    (setup._JELLY_CMD_ID, setup._JELLY_SET_RATE_OFF),
    *(
        (setup._DAMIAO_CFG_ID, bytes([motor_id, 0, 0x33, 60, 0, 0, 0, 0]))
        for motor_id in setup._DAMIAO_WHEEL_IDS
    ),
    (setup._JELLY_CMD_ID, setup._JELLY_GET_STATUS),
    (setup._AXOL_SHOULDER_REQ_ID, bytes([setup._MYACTUATOR_STATUS1, *[0] * 7])),
)


def device_of_reply(can_id: int, data: bytes) -> BusDevice | None:
    """The device that sends this frame in answer to :data:`_FRAMES`."""
    if can_id == setup._JELLY_STATUS_ID:
        return "jelly"
    if (
        can_id == setup._AXOL_SHOULDER_RESP_ID
        and len(data) == 8
        and data[0] == setup._MYACTUATOR_STATUS1
    ):
        return "arm"
    if (
        len(data) == 8
        and data[0] in setup._DAMIAO_WHEEL_IDS
        and data[1:3] == b"\x00\x33"
        and can_id == setup._DAMIAO_FEEDBACK_BASE + data[0]
    ):
        return "jelly"
    return None


async def _devices_on(iface: str, expected: BusDevice | None) -> set[BusDevice]:
    """Everything that answers on ``iface``, returning early on ``expected``."""
    from ...motor import CanBus

    seen: set[BusDevice] = set()
    settled = asyncio.Event()

    def on_message(message) -> None:  # noqa: ANN001
        device = device_of_reply(message.arbitration_id, bytes(message.data))
        if device is None:
            return
        seen.add(device)
        if expected in (None, device):
            settled.set()

    bus = CanBus(iface, quiet=True)
    bus._add_listener(on_message)
    try:
        async with bus:
            for _ in range(_ATTEMPTS):
                for can_id, data in _FRAMES:
                    if not await bus._send(can_id, data):
                        return seen  # interface down or its queue is stuck
                try:
                    await asyncio.wait_for(settled.wait(), _WINDOW_S)
                except TimeoutError:
                    continue
                break
    except Exception:  # noqa: BLE001 - an unusable bus proves nothing
        pass
    return seen


def answering_devices(
    interfaces: Mapping[str, BusDevice | None],
) -> dict[str, set[BusDevice]]:
    """Who answers on each interface, asked in parallel (under a second).

    ``interfaces`` maps each name to the device expected there, or None when
    any answer will do. Safe to call from a running event loop's thread.
    """
    if not interfaces:
        return {}

    async def ask() -> dict[str, set[BusDevice]]:
        found = await asyncio.gather(
            *(_devices_on(iface, expected) for iface, expected in interfaces.items())
        )
        return dict(zip(interfaces, found, strict=True))

    with ThreadPoolExecutor(1) as pool:
        return pool.submit(lambda: asyncio.run(ask())).result()


def misplaced_interfaces(owned: Collection[str] = ()) -> list[str]:
    """Interfaces of separate adapters that carry the wrong kind of device.

    ``owned`` interfaces are in use by a link and are left alone, as is any
    interface that is down. Nothing is asked while an Axol Hub is plugged in: its channels
    say which arm is which.
    """
    arms = setup._configured_arm_adapters()
    saved: dict[str, tuple[str | None, BusDevice]] = {
        CAN_LEFT: (arms.left, "arm"),
        CAN_RIGHT: (arms.right, "arm"),
        CAN_BASE: (setup._rules_serial_for(CAN_BASE), "jelly"),
        CAN_CHEST: (setup._rules_serial_for(CAN_CHEST), "jelly"),
    }
    wanted = {
        name: (serial, device)
        for name, (serial, device) in saved.items()
        if serial is not None
        and not setup._is_hub_port_key(serial)
        and name not in owned
    }
    if not wanted or setup._hub_attached(setup._configured_serial()):
        return []
    live = {bus.name: bus.key for bus in setup._scan_bus_channels() if bus.resolved}
    expected: dict[str, BusDevice | None] = {
        name: device
        for name, (serial, device) in wanted.items()
        if live.get(name) == serial and setup.iface_up(name)
    }
    return [
        name
        for name, found in answering_devices(expected).items()
        if found and expected[name] not in found
    ]
