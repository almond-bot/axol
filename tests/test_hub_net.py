"""INFO discovery of Almond CAN Hub rev 2 boards on Ethernet.

The golden bytes come from the firmware repository's reference client
(circuits-py ``designs/almond_can_hub/firmware_rev2/tools/hubproto.py``).
"""

from __future__ import annotations

import socket
import threading
import unittest
from unittest.mock import patch

from almond_axol.hub import net

_REQUEST = bytes.fromhex("4148010100410000")
_REPLY = bytes.fromhex(
    "4148018100410000010302044fac7c7bf77cf6ab000000000000c0a84d02ffffff00"
    "00000000204e0403d20400000000000000000000"
)


class InfoCodecTest(unittest.TestCase):
    def test_request_matches_the_reference_client(self) -> None:
        self.assertEqual(net.info_request(0x4100), _REQUEST)

    def test_reply_is_parsed(self) -> None:
        info = net.parse_info_reply(_REPLY, "192.168.77.2", 0x4100)
        self.assertEqual(
            info,
            net.HubInfo(
                ip="192.168.77.2",
                serial="4FAC7C7BF77CF6AB",
                fw_version=0x0301,
                hw_revision=2,
                num_buses=4,
                configured_ip="192.168.77.2",
                netmask="255.255.255.0",
                eth_link=True,
                usb_connected=True,
            ),
        )
        self.assertTrue(info.is_rev2)

    def test_other_datagrams_are_ignored(self) -> None:
        self.assertIsNone(net.parse_info_reply(_REPLY, "x", 0x4101))  # other seq
        self.assertIsNone(net.parse_info_reply(_REPLY[:20], "x"))  # short
        self.assertIsNone(net.parse_info_reply(_REQUEST + _REPLY[8:], "x"))  # a request
        error = bytearray(_REPLY)
        error[7] = 5
        self.assertIsNone(net.parse_info_reply(bytes(error), "x"))
        other = bytearray(_REPLY)
        other[2] = 2  # protocol version
        self.assertIsNone(net.parse_info_reply(bytes(other), "x"))


class QueryTest(unittest.TestCase):
    def test_query_info_from_a_fake_hub(self) -> None:
        hub = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        hub.bind(("127.0.0.1", 0))
        self.addCleanup(hub.close)
        seen: list[bytes] = []

        def serve() -> None:
            data, peer = hub.recvfrom(512)
            seen.append(data)
            reply = bytearray(_REPLY)
            reply[4:6] = data[4:6]  # echo the sequence number
            hub.sendto(bytes(reply), peer)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        with patch.object(net, "CTRL_PORT", hub.getsockname()[1]):
            info = net.query_info("127.0.0.1", timeout=1.0, attempts=1)
        thread.join(1)
        self.assertEqual(seen[0][:4], _REQUEST[:4])
        self.assertIsNotNone(info)
        self.assertEqual((info.ip, info.serial), ("127.0.0.1", "4FAC7C7BF77CF6AB"))

    def test_silence_is_none(self) -> None:
        quiet = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        quiet.bind(("127.0.0.1", 0))
        self.addCleanup(quiet.close)
        with patch.object(net, "CTRL_PORT", quiet.getsockname()[1]):
            self.assertIsNone(net.query_info("127.0.0.1", timeout=0.05, attempts=2))

    def test_local_addresses_skip_loopback(self) -> None:
        out = (
            "1: lo    inet 127.0.0.1/8 scope host lo\n"
            "2: eth0    inet 192.168.77.1/24 brd 192.168.77.255 scope global eth0\n"
        )
        with patch.object(
            net.subprocess, "run", return_value=type("R", (), {"stdout": out})()
        ):
            self.assertEqual(net.local_ipv4(), ["192.168.77.1"])


if __name__ == "__main__":
    unittest.main()
