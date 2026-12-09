"""LiTime battery packs: the Bluetooth BMS protocol.

Jelly runs from one LiTime 24 V 50 Ah LiFePO4 pack or two in parallel,
and each pack's BMS speaks Bluetooth LE. This module is the pure protocol: how a pack
advertises, the one status request, and how to decode the reply. The BLE
transport (bleak) is in :mod:`almond_axol.robot.battery_packs`.

Advertising
    Each pack advertises as ``L-<model>-<unit>`` (e.g.
    ``L-24050BNNA70-C01952``; ``LT-``, ``S-`` and ``SS-`` prefixes are the
    same BMS under other LiTime brands) with the 16-bit service ``FFE0``
    and manufacturer data under company ID ``0x585A`` whose payload is the
    pack's own MAC address. The name arrives only in the scan response, so
    a passive scan sees the MAC but not the name. The advertisement carries
    no battery data: every reading needs a GATT connection, and a pack
    accepts one connection at a time (the LiTime phone app included).

GATT
    Service ``FFE0``: subscribe to ``FFE1`` (notify) and write requests to
    ``FFE2``. ``FFE3`` is the BLE module's AT port and the ``F000FFC0``
    service its firmware updater; neither is touched.

Status request and reply
    Every request is ``00 00 04 01 <op> 55 AA <sum>``. Only the status query
    (op ``0x13``) is ever sent. Other opcodes switch the pack's MOSFETs or
    shut its BMS down until a charger wakes it, so :func:`request` refuses
    anything but the read-only queries.

    The reply is 105 bytes, little-endian, possibly split across several
    notifications: an 8-byte header (``00 00 <len> 01 <op|0x80> 55 AA 00``),
    the payload decoded by :func:`decode_status`, and a trailing byte that is
    the sum of every byte before it.

Field layout cross-checked against patman15/aiobmsble (``redodo_bms.py``),
calledit/LiTime_BMS_bluetooth and mikedowney/litime-bms-monitor, and against
frames read from Jelly's own ``L-24050BNNA70`` packs (see
``tests/test_litime.py``). Reading resolution on those packs: current in
~44 mA steps, terminal voltage in ~11 mV steps, cell voltages in 1 mV.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field

SERVICE_UUID = "0000ffe0-0000-1000-8000-00805f9b34fb"
NOTIFY_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
WRITE_UUID = "0000ffe2-0000-1000-8000-00805f9b34fb"

# Company ID in the advertisement's manufacturer data; the payload's first six
# bytes are the pack's MAC address in display order.
MANUFACTURER_ID = 0x585A

# LiTime BMS names: L-12100BNNA70-A09683, L-24050BNNA70-C01952,
# LT-24100B-A00473, S-/SS- for the Starry Sea line. ``L-12V100AH-*`` is a
# Lithtech pack with a different BMS and is excluded.
_NAME_RE = re.compile(r"^(?:L|LT|S|SS)-(?!\d+V\d)([0-9A-Z]+)-([0-9A-Z]+)$")

OP_STATUS = 0x13
OP_FIRMWARE = 0x16
# Opcodes known to only read. Everything else (MOSFET switches, shutdown,
# "registration") changes the pack, and some packs wedged after unknown ones.
_READ_ONLY_OPS = frozenset({OP_STATUS, OP_FIRMWARE})

_HEADER_LEN = 8
_STATUS_LEN = 105
_SYNC = b"\x55\xaa"

# Bits of the protection word (offset 76), per calledit's reverse engineering
# of the LiTime app. None has been seen set on a real pack yet.
PROTECTION_BITS: dict[int, str] = {
    0x0004: "overcharge",
    0x0020: "over_discharge",
    0x0040: "charge_overcurrent",
    0x0080: "discharge_overcurrent",
    0x0100: "charge_high_temperature",
    0x0200: "discharge_high_temperature",
    0x0400: "charge_low_temperature",
    0x0800: "discharge_low_temperature",
    0x4000: "short_circuit",
}

# Battery state word (offset 88).
_STATE_NAMES = {0: "idle", 1: "charging", 2: "discharging", 4: "charge_disabled"}

# Switch-state word (offset 68): the discharge MOSFET was switched off from
# the LiTime app, so the pack delivers no power.
_SWITCH_DISCHARGE_OFF = 0x80


def checksum(data: bytes) -> int:
    """The protocol's checksum: the low byte of the sum of ``data``."""
    return sum(data) & 0xFF


def request(op: int = OP_STATUS) -> bytes:
    """The 8-byte request for ``op`` (status by default).

    Only read-only queries are built: the protocol's other opcodes switch the
    pack's outputs or shut its BMS down, and must never be sent to a pack
    that is powering a robot.
    """
    if op not in _READ_ONLY_OPS:
        raise ValueError(f"opcode 0x{op:02x} is not a read-only LiTime query")
    head = bytes([0x00, 0x00, 0x04, 0x01, op, 0x55, 0xAA])
    return head + bytes([checksum(head)])


STATUS_REQUEST = request(OP_STATUS)


def normalize_address(address: str) -> str:
    """``c8:47:80:54:5b:3b`` / ``c847-8054-5b3b`` -> ``C8:47:80:54:5B:3B``."""
    digits = re.sub(r"[^0-9A-Fa-f]", "", address)
    if len(digits) != 12:
        raise ValueError(f"not a Bluetooth address: {address!r}")
    return ":".join(digits[i : i + 2] for i in range(0, 12, 2)).upper()


def is_pack_name(name: str | None) -> bool:
    """Whether ``name`` is a LiTime BMS advertising name."""
    return bool(name) and _NAME_RE.match(name) is not None


def unit_code(name: str | None) -> str | None:
    """The per-unit suffix of a pack name (``C01952``), printed on its QR label."""
    if not name:
        return None
    match = _NAME_RE.match(name)
    return match.group(2) if match else None


@dataclass(frozen=True)
class PackAdvert:
    """One LiTime pack seen in a scan."""

    address: str  # MAC, ``C8:47:80:54:5B:3B``
    name: str | None  # ``L-24050BNNA70-C01952``; None before the scan response
    rssi: int | None  # dBm

    @property
    def unit(self) -> str | None:
        return unit_code(self.name)


def parse_advertisement(
    platform_address: str,
    name: str | None,
    manufacturer_data: dict[int, bytes],
    service_uuids: list[str] | tuple[str, ...] = (),
    rssi: int | None = None,
) -> PackAdvert | None:
    """A :class:`PackAdvert` when an advertisement is a LiTime pack, else None.

    The MAC comes from the manufacturer data when present (macOS hides the
    real address behind a UUID), else from ``platform_address``.
    """
    payload = manufacturer_data.get(MANUFACTURER_ID)
    uuids = {u.lower() for u in service_uuids}
    # Before the scan response there is no name: the company ID plus the FFE0
    # service is the pack's signature then.
    if not (is_pack_name(name) or (payload is not None and SERVICE_UUID in uuids)):
        return None
    address: str | None = None
    if payload is not None and len(payload) >= 6:
        address = ":".join(f"{b:02X}" for b in payload[:6])
    if address is None:
        try:
            address = normalize_address(platform_address)
        except ValueError:
            return None
    return PackAdvert(address=address, name=name or None, rssi=rssi)


class FrameAssembler:
    """Reassembles reply frames from notification chunks.

    A reply can arrive whole or split into MTU-sized notifications. Bytes
    before a frame header are dropped, as is any frame whose checksum fails.
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> list[bytes]:
        """Add one notification; return every complete, valid frame."""
        self._buf.extend(chunk)
        frames: list[bytes] = []
        while True:
            start = self._find_header()
            if start < 0:
                # Keep a possible header prefix split across chunks.
                del self._buf[: max(0, len(self._buf) - (_HEADER_LEN - 1))]
                return frames
            del self._buf[:start]
            if len(self._buf) < _HEADER_LEN:
                return frames
            total = self._buf[2] + 4
            if total < _HEADER_LEN + 1:
                del self._buf[:1]
                continue
            if len(self._buf) < total:
                return frames
            frame = bytes(self._buf[:total])
            if checksum(frame[:-1]) == frame[-1]:
                frames.append(frame)
                del self._buf[:total]
            else:
                del self._buf[:1]

    def reset(self) -> None:
        self._buf.clear()

    def _find_header(self) -> int:
        i = 0
        while True:
            i = self._buf.find(_SYNC, i)
            if i < 0:
                return -1
            start = i - 5
            if start >= 0 and self._buf[start] == 0 and self._buf[start + 1] == 0:
                return start
            i += 1


@dataclass(frozen=True)
class PackStatus:
    """One decoded status reply."""

    voltage: float  # V, sum of the cell voltages
    terminal_voltage: float  # V, at the pack terminals
    current: float  # A, positive charging, negative discharging
    cell_voltages: tuple[float, ...]  # V, one per series cell
    cell_temperature: int  # °C
    bms_temperature: int  # °C, the BMS MOSFETs
    extra_temperature: int  # °C, a third sensor (0 when absent)
    remaining_ah: float
    full_capacity_ah: float
    soc: int  # %, the BMS's own state of charge (coulomb counted)
    soh: int  # %, state of health
    cycles: int
    discharged_ah_total: int  # lifetime Ah delivered
    state: str  # idle | charging | discharging | charge_disabled | unknown
    switch_state: int  # raw word at offset 68
    balance_memory: int  # raw word at offset 72
    protection_mask: int  # raw word at offset 76
    failure_mask: int  # raw word at offset 80
    balancing_mask: int  # one bit per cell
    protections: tuple[str, ...] = field(default=())

    @property
    def power(self) -> float:
        """W, positive charging."""
        return self.voltage * self.current

    @property
    def charging(self) -> bool:
        return self.current > 0 or self.state == "charging"

    @property
    def discharge_off(self) -> bool:
        """The discharge output was switched off (from the LiTime app)."""
        return bool(self.switch_state & _SWITCH_DISCHARGE_OFF)

    @property
    def cell_spread(self) -> float:
        """V between the highest and lowest cell."""
        if not self.cell_voltages:
            return 0.0
        return max(self.cell_voltages) - min(self.cell_voltages)


def decode_status(frame: bytes) -> PackStatus:
    """Decode a 105-byte status reply (header, payload and checksum)."""
    if len(frame) < _STATUS_LEN:
        raise ValueError(
            f"LiTime status frame needs {_STATUS_LEN} bytes, got {len(frame)}"
        )
    if frame[5:7] != _SYNC or frame[4] != (OP_STATUS | 0x80):
        raise ValueError("not a LiTime status reply")
    if checksum(frame[: _STATUS_LEN - 1]) != frame[_STATUS_LEN - 1]:
        raise ValueError("LiTime status frame checksum mismatch")
    terminal_mv, pack_mv = struct.unpack_from("<II", frame, 8)
    cells = struct.unpack_from("<16H", frame, 16)
    (current_ma,) = struct.unpack_from("<i", frame, 48)
    t_cell, t_bms, t_extra = struct.unpack_from("<3h", frame, 52)
    remaining, full = struct.unpack_from("<HH", frame, 62)
    switch, balance_mem, protection, failure, balancing = struct.unpack_from(
        "<5I", frame, 68
    )
    state_word, soc = struct.unpack_from("<HH", frame, 88)
    soh, cycles, discharged = struct.unpack_from("<III", frame, 92)
    return PackStatus(
        voltage=pack_mv / 1000.0,
        terminal_voltage=terminal_mv / 1000.0,
        current=current_ma / 1000.0,
        cell_voltages=tuple(mv / 1000.0 for mv in cells if mv),
        cell_temperature=t_cell,
        bms_temperature=t_bms,
        extra_temperature=t_extra,
        remaining_ah=remaining / 100.0,
        full_capacity_ah=full / 100.0,
        soc=soc,
        soh=soh,
        cycles=cycles,
        discharged_ah_total=discharged,
        state=_STATE_NAMES.get(state_word, "unknown"),
        switch_state=switch,
        balance_memory=balance_mem,
        protection_mask=protection,
        failure_mask=failure,
        balancing_mask=balancing,
        protections=tuple(
            name for bit, name in PROTECTION_BITS.items() if protection & bit
        ),
    )
