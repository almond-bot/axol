"""Find Almond CAN Hub rev 2 boards on Ethernet and read who they are.

Only the INFO request of the hub's control protocol lives here (UDP port
20100, the format is in circuits-py ``designs/almond_can_hub/firmware_rev2``:
``src/ctrl.h`` and ``tools/hubproto.py``). Opening buses, keep-alives and the
frames themselves belong to ``axol-rt hub-bridge``, which presents the hub's
buses as local virtual CAN interfaces.

A hub answers INFO sent to its address and to the limited broadcast address.
Linux sends a broadcast only out of the interface of the default route, so
:func:`discover` sends one from every local IPv4 address: a hub on a
dedicated port (no default route there) is found too.
"""

from __future__ import annotations

import select
import socket
import struct
import subprocess
import time
from dataclasses import dataclass

CTRL_PORT = 20100
PROTOCOL_VERSION = 1
DEFAULT_HUB_IP = "192.168.77.2"
REV2_HW_REVISION = 2

_OP_INFO = 0x01
_REPLY = 0x80
_STATUS_OK = 0
_HDR = struct.Struct("<2sBBHBB")
_INFO = struct.Struct("<HBB8s6s4s4s4sHBBIII")


@dataclass(frozen=True)
class HubInfo:
    """One hub's answer to INFO."""

    ip: str  # address the reply came from
    serial: str  # the same text as its USB serial
    fw_version: int  # BCD, as the USB bcdDevice
    hw_revision: int
    num_buses: int
    configured_ip: str
    netmask: str
    eth_link: bool
    usb_connected: bool

    @property
    def is_rev2(self) -> bool:
        return self.hw_revision == REV2_HW_REVISION


def info_request(seq: int) -> bytes:
    return _HDR.pack(b"AH", PROTOCOL_VERSION, _OP_INFO, seq & 0xFFFF, 0, 0)


def parse_info_reply(
    data: bytes, source_ip: str, seq: int | None = None
) -> HubInfo | None:
    """The hub's INFO reply, or None for anything else (another protocol, an error)."""
    if len(data) < _HDR.size + _INFO.size:
        return None
    magic, version, op, reply_seq, _bus, status = _HDR.unpack_from(data)
    if (
        magic != b"AH"
        or version != PROTOCOL_VERSION
        or op != _OP_INFO | _REPLY
        or status != _STATUS_OK
        or (seq is not None and reply_seq != seq & 0xFFFF)
    ):
        return None
    (fw, hw, buses, uid, _mac, ip, mask, _gw, _base, _usb, flags, *_rest) = (
        _INFO.unpack_from(data, _HDR.size)
    )
    return HubInfo(
        ip=source_ip,
        serial=uid.hex().upper(),
        fw_version=fw,
        hw_revision=hw,
        num_buses=buses,
        configured_ip=socket.inet_ntoa(ip),
        netmask=socket.inet_ntoa(mask),
        eth_link=bool(flags & 1),
        usb_connected=bool(flags & 2),
    )


def local_ipv4() -> list[str]:
    """This host's IPv4 addresses, loopback excluded."""
    try:
        out = subprocess.run(
            ["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True
        ).stdout
    except OSError:
        return []
    addrs = []
    for line in out.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[2] == "inet" and fields[1] != "lo":
            addrs.append(fields[3].split("/")[0])
    return addrs


def _collect(
    socks: list[socket.socket], seq: int, timeout: float, *, first_only: bool
) -> list[HubInfo]:
    found: dict[str, HubInfo] = {}
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        ready, _, _ = select.select(socks, [], [], remaining)
        for sock in ready:
            try:
                data, (source, _port) = sock.recvfrom(512)
            except OSError:
                continue
            info = parse_info_reply(data, source, seq)
            if info is not None:
                found.setdefault(info.serial, info)
        if first_only and found:
            break
    return list(found.values())


def query_info(ip: str, *, timeout: float = 0.5, attempts: int = 3) -> HubInfo | None:
    """Ask the hub at ``ip`` who it is; None if nothing answers."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for attempt in range(attempts):
            seq = 0x4100 + attempt
            try:
                sock.sendto(info_request(seq), (ip, CTRL_PORT))
            except OSError:
                return None
            found = _collect([sock], seq, timeout, first_only=True)
            if found:
                return found[0]
    return None


def discover(*, timeout: float = 1.0) -> list[HubInfo]:
    """Every hub that answers a broadcast INFO on any local network."""
    seq = 0x4200
    socks: list[socket.socket] = []
    try:
        for addr in ["", *local_ipv4()]:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            try:
                sock.bind((addr, 0))
                sock.sendto(info_request(seq), ("255.255.255.255", CTRL_PORT))
            except OSError:
                sock.close()
                continue
            socks.append(sock)
        if not socks:
            return []
        return sorted(
            _collect(socks, seq, timeout, first_only=False), key=lambda h: h.ip
        )
    finally:
        for sock in socks:
            sock.close()
