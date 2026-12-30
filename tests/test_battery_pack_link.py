"""A pack link that BlueZ still holds after its process has gone.

A connected pack does not advertise, so the next process would search for it
and never hear it. ``PackClient.connect`` drops a link nobody listens on
before it searches.
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from typing import Any
from unittest.mock import patch

from almond_axol.robot import battery_packs as bp
from almond_axol.robot.litime import NOTIFY_UUID, WRITE_UUID

ADDRESS = "C8:47:80:54:54:C3"
DEVICE = "/org/bluez/hci0/dev_C8_47_80_54_54_C3"


class _Variant:
    """dbus-fast hands every property over wrapped like this."""

    def __init__(self, value: Any) -> None:
        self.value = value


def _objects(
    *,
    connected: bool = True,
    resolved: bool = True,
    notifying: bool = False,
    address: str = ADDRESS,
    wrap: bool = True,
) -> dict[str, dict[str, dict[str, Any]]]:
    v = _Variant if wrap else (lambda value: value)
    return {
        "/org/bluez/hci0": {"org.bluez.Adapter1": {"Powered": v(True)}},
        DEVICE: {
            "org.bluez.Device1": {
                "Address": v(address),
                "Connected": v(connected),
                "ServicesResolved": v(resolved),
            }
        },
        f"{DEVICE}/service000e": {"org.bluez.GattService1": {}},
        f"{DEVICE}/service000e/char000f": {
            "org.bluez.GattCharacteristic1": {
                "UUID": v(NOTIFY_UUID),
                "Notifying": v(notifying),
            }
        },
        f"{DEVICE}/service000e/char0012": {
            "org.bluez.GattCharacteristic1": {"UUID": v(WRITE_UUID)}
        },
        # Another device's subscription says nothing about this pack.
        "/org/bluez/hci0/dev_AA_BB_CC_DD_EE_FF/service000e/char000f": {
            "org.bluez.GattCharacteristic1": {
                "UUID": v(NOTIFY_UUID),
                "Notifying": v(True),
            }
        },
    }


class OrphanLinkTest(unittest.TestCase):
    def test_a_connected_pack_nobody_listens_on_is_an_orphan(self) -> None:
        self.assertEqual(bp.orphan_link(_objects(), ADDRESS), DEVICE)
        self.assertEqual(bp.orphan_link(_objects(wrap=False), ADDRESS), DEVICE)
        self.assertEqual(bp.orphan_link(_objects(), ADDRESS.lower()), DEVICE)

    def test_a_link_someone_listens_on_is_left_alone(self) -> None:
        self.assertIsNone(bp.orphan_link(_objects(notifying=True), ADDRESS))

    def test_a_link_still_being_set_up_is_left_alone(self) -> None:
        self.assertIsNone(bp.orphan_link(_objects(resolved=False), ADDRESS))

    def test_a_pack_that_is_not_connected_has_no_link(self) -> None:
        self.assertIsNone(bp.orphan_link(_objects(connected=False), ADDRESS))

    def test_another_pack_is_not_touched(self) -> None:
        self.assertIsNone(
            bp.orphan_link(_objects(address="11:22:33:44:55:66"), ADDRESS)
        )
        self.assertIsNone(bp.orphan_link({}, ADDRESS))


class _Client:
    def __init__(self, device: Any, **_: Any) -> None:
        self.device = device
        self.is_connected = False

    async def connect(self) -> None:
        self.is_connected = True

    async def start_notify(self, *_: Any) -> None:
        return None

    async def disconnect(self) -> None:
        self.is_connected = False


class _Bleak:
    """bleak, with a pack that only answers a search once it is let go."""

    BleakClient = _Client

    def __init__(self, events: list[str], *, held: bool) -> None:
        self.events = events
        self.held = held
        scanner = self

        class BleakScanner:
            @staticmethod
            async def find_device_by_filter(_match: Any, timeout: float) -> Any:
                scanner.events.append("search")
                return None if scanner.held else "pack"

        self.BleakScanner = BleakScanner


class ConnectTest(unittest.IsolatedAsyncioTestCase):
    async def _connect(self, bleak: _Bleak, *, orphan: bool) -> bp.PackClient:
        async def drop(address: str) -> bool:
            bleak.events.append(f"check {address}")
            if orphan and bleak.held:
                bleak.held = False
                bleak.events.append("drop")
                return True
            return False

        async def no_wait(_seconds: float) -> None:
            return None

        client = bp.PackClient(ADDRESS.lower(), "pack")
        with (
            patch.object(bp, "_bleak", lambda: bleak),
            patch.object(bp, "drop_orphan_link", drop),
            patch.object(asyncio, "sleep", no_wait),
        ):
            await client.connect(timeout=0.01)
        return client

    async def test_an_orphan_link_is_dropped_before_the_search(self) -> None:
        events: list[str] = []
        client = await self._connect(_Bleak(events, held=True), orphan=True)
        self.assertTrue(client.connected)
        self.assertEqual(events, [f"check {ADDRESS}", "drop", "search"])

    async def test_a_scanned_device_is_searched_for_again_after_a_drop(self) -> None:
        events: list[str] = []
        bleak = _Bleak(events, held=True)

        async def drop(_address: str) -> bool:
            bleak.held = False
            return True

        client = bp.PackClient(ADDRESS)
        with (
            patch.object(bp, "_bleak", lambda: bleak),
            patch.object(bp, "drop_orphan_link", drop),
        ):
            await client.connect(timeout=0.01, device="stale device")
        self.assertEqual(events, ["search"])
        self.assertEqual(client._client.device, "pack")

    async def test_a_pack_someone_else_uses_is_still_reported_not_found(self) -> None:
        events: list[str] = []
        with self.assertRaisesRegex(TimeoutError, "not found"):
            await self._connect(_Bleak(events, held=True), orphan=False)
        self.assertNotIn("drop", events)
        self.assertEqual(events.count("search"), 3)

    async def test_a_free_pack_connects_as_before(self) -> None:
        events: list[str] = []
        client = await self._connect(_Bleak(events, held=False), orphan=False)
        self.assertTrue(client.connected)
        self.assertEqual(events, [f"check {ADDRESS}", "search"])


class DropOrphanLinkTest(unittest.IsolatedAsyncioTestCase):
    async def test_other_systems_have_nothing_to_drop(self) -> None:
        with patch.object(bp.sys, "platform", "darwin"):
            self.assertFalse(await bp.drop_orphan_link(ADDRESS))

    @unittest.skipUnless(sys.platform.startswith("linux"), "BlueZ is Linux only")
    async def test_a_bus_that_cannot_be_reached_is_not_an_error(self) -> None:
        import dbus_fast.aio as aio

        class _NoBus:
            def __init__(self, **_: Any) -> None:
                pass

            async def connect(self) -> Any:
                raise OSError("no system bus")

        with (
            patch.object(bp.sys, "platform", "linux"),
            patch.object(aio, "MessageBus", _NoBus),
        ):
            self.assertFalse(await bp.drop_orphan_link(ADDRESS))

    @unittest.skipUnless(sys.platform.startswith("linux"), "BlueZ is Linux only")
    async def test_the_orphan_is_disconnected_over_the_bus(self) -> None:
        import dbus_fast.aio as aio
        from dbus_fast import MessageType

        calls: list[tuple[str, str]] = []

        class _Reply:
            message_type = MessageType.METHOD_RETURN

            def __init__(self, body: list[Any]) -> None:
                self.body = body

        class _Bus:
            def __init__(self, **_: Any) -> None:
                self.closed = False

            async def connect(self) -> Any:
                return self

            async def call(self, message: Any) -> Any:
                calls.append((message.path, message.member))
                if message.member == "GetManagedObjects":
                    return _Reply([_objects()])
                return _Reply([])

            def disconnect(self) -> None:
                calls.append(("", "closed"))

        with (
            patch.object(bp.sys, "platform", "linux"),
            patch.object(aio, "MessageBus", _Bus),
        ):
            self.assertTrue(await bp.drop_orphan_link(ADDRESS.lower()))
        self.assertEqual(
            calls,
            [("/", "GetManagedObjects"), (DEVICE, "Disconnect"), ("", "closed")],
        )


if __name__ == "__main__":
    unittest.main()
