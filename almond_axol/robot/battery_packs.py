"""Jelly's LiTime battery packs over Bluetooth, and which packs are this robot's.

:mod:`almond_axol.robot.litime` is the wire protocol; this module adds the
BLE transport (bleak, imported lazily so hosts without Bluetooth never load
it), the list of packs a robot is paired with, and the test that finds them.

Which packs are ours?
    Every LiTime pack in range advertises, and a room can hold many robots
    and spare packs. Nothing in an advertisement ties a pack to the robot it
    powers, so pairing is stored (:class:`PackPairing`, in
    ``~/.almond/battery_packs.json``) and found by a load test
    (:func:`run_load_test`): the robot raises its own power draw in a fixed
    on/off pattern (every CPU core busy at the lowest priority plus the
    Jetson's GPU, nothing moves) while it polls every candidate pack, and
    keeps the packs whose discharge current follows the pattern
    (:func:`score_load_response`). A spare pack reads a flat 0 A and a pack
    in another robot follows that robot's load, so neither matches. A robot
    runs on one pack or two in parallel; two share the extra draw between
    them.

    The packs' BMS reports 0 A for any current under about 1 A, so a quiet
    robot's own packs also read a flat 0 A until the load lifts them past
    that. A busy Thor does it with the CPU alone. An AGX Orin idles near
    20 W for the whole robot (about 0.4 A per pack across two packs), and
    its 12 cores add only ~14 W (+0.27 A per pack), which never crosses the
    threshold; the GPU adds another ~22 W, which does. A smaller Jetson (an
    Orin NX) may still fall short, so when no pack follows the load,
    :func:`suggest_by_signal` names the packs that are clearly closest to the
    robot for the operator to confirm.

Connections
    A pack takes one BLE connection at a time, so while the control panel
    holds its paired packs the LiTime phone app cannot connect to them (and
    other robots cannot see them in a scan). Status is read on request: the
    pack answers a status query in about 0.25 s.

    BlueZ keeps a connection up after the process that made it has gone (a
    restart, an update, a crash), and a connected pack does not advertise.
    The next process would search for the pack and never hear it, so
    :meth:`PackClient.connect` first drops a link that no process is
    listening on (:func:`drop_orphan_link`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import select
import signal
import subprocess
import sys
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..utils.paths import almond_path
from .litime import (
    MANUFACTURER_ID,
    NOTIFY_UUID,
    STATUS_REQUEST,
    WRITE_UUID,
    FrameAssembler,
    PackAdvert,
    PackStatus,
    decode_status,
    normalize_address,
    parse_advertisement,
)

if TYPE_CHECKING:
    from bleak import BleakClient

_logger = logging.getLogger(__name__)

PAIRING_FILE = "battery_packs.json"

# A robot runs on one pack or two in parallel. More matches than this means
# the test went wrong (another robot's load happened to line up), so they are
# never paired.
MAX_PACKS = 2

_CONNECT_TIMEOUT_S = 20.0
_READ_TIMEOUT_S = 3.0
# The packs' BLE module sometimes drops the link during service discovery
# right after connecting; a short pause before the retry lets it recover.
_CONNECT_ATTEMPTS = 3
_CONNECT_RETRY_S = 1.5


class BluetoothUnavailable(RuntimeError):
    """bleak is missing or the host has no usable Bluetooth adapter."""


def _bleak():
    try:
        import bleak
    except ImportError as exc:  # pragma: no cover - bleak is a core dependency
        raise BluetoothUnavailable(
            "Bluetooth support is not installed (the bleak package is missing)."
        ) from exc
    return bleak


def _bluetooth_error(exc: BaseException) -> BaseException:
    """Turn a BlueZ "no adapter" failure into :class:`BluetoothUnavailable`."""
    text = str(exc)
    if "No Bluetooth adapters found" in text:
        return BluetoothUnavailable("No Bluetooth adapter found on this computer.")
    if "org.bluez.Error.NotReady" in text or "No powered Bluetooth adapters" in text:
        return BluetoothUnavailable("Bluetooth is switched off on this computer.")
    if "org.freedesktop.DBus.Error.ServiceUnknown" in text and "bluez" in text:
        return BluetoothUnavailable(
            "The Bluetooth service (bluetoothd) is not running on this computer."
        )
    return exc


# -- a link nobody is using --------------------------------------------------

_BLUEZ = "org.bluez"
_DBUS_TIMEOUT_S = 5.0


def _plain(value: Any) -> Any:
    """A D-Bus property's value (dbus-fast wraps each one in a Variant)."""
    return getattr(value, "value", value)


def orphan_link(
    objects: Mapping[str, Mapping[str, Mapping[str, Any]]], address: str
) -> str | None:
    """The BlueZ device holding a link to ``address`` that no process uses.

    ``objects`` is BlueZ's ``GetManagedObjects`` reply. A link counts as
    unused when the device is connected with its services resolved and
    nobody is subscribed to the pack's notify characteristic: every
    :class:`PackClient` subscribes as soon as it connects, and BlueZ ends a
    subscription when its process leaves the bus. A link still being set up
    (services not resolved) is left alone. Returns the device's object path,
    or None.
    """
    address = address.upper()
    for path, interfaces in objects.items():
        device = interfaces.get("org.bluez.Device1")
        if device is None:
            continue
        if str(_plain(device.get("Address", ""))).upper() != address:
            continue
        if not _plain(device.get("Connected", False)):
            continue
        if not _plain(device.get("ServicesResolved", False)):
            continue
        prefix = f"{path}/"
        listening = any(
            str(_plain(char.get("UUID", ""))).lower() == NOTIFY_UUID
            and bool(_plain(char.get("Notifying", False)))
            for char_path, char_interfaces in objects.items()
            if char_path.startswith(prefix)
            for char in [char_interfaces.get("org.bluez.GattCharacteristic1")]
            if char is not None
        )
        if not listening:
            return path
    return None


async def drop_orphan_link(address: str) -> bool:
    """Disconnect a link to the pack at ``address`` that this computer's
    Bluetooth holds and no process uses (see :func:`orphan_link`).

    Returns True when a link was dropped; the pack advertises again a moment
    later. BlueZ only: False on other systems, and on any failure, so the
    caller carries on with its search.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        from dbus_fast import BusType, Message, MessageType
        from dbus_fast.aio import MessageBus
    except ImportError:
        return False
    bus = None
    try:
        bus = await asyncio.wait_for(
            MessageBus(bus_type=BusType.SYSTEM).connect(), _DBUS_TIMEOUT_S
        )
        reply = await asyncio.wait_for(
            bus.call(
                Message(
                    destination=_BLUEZ,
                    path="/",
                    interface="org.freedesktop.DBus.ObjectManager",
                    member="GetManagedObjects",
                )
            ),
            _DBUS_TIMEOUT_S,
        )
        if reply is None or reply.message_type != MessageType.METHOD_RETURN:
            return False
        path = orphan_link(reply.body[0], normalize_address(address))
        if path is None:
            return False
        reply = await asyncio.wait_for(
            bus.call(
                Message(
                    destination=_BLUEZ,
                    path=path,
                    interface="org.bluez.Device1",
                    member="Disconnect",
                )
            ),
            _DBUS_TIMEOUT_S,
        )
        return reply is not None and reply.message_type == MessageType.METHOD_RETURN
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - the search goes ahead regardless
        _logger.debug("looking for an unused link to %s: %s", address, exc)
        return False
    finally:
        if bus is not None:
            bus.disconnect()


# -- scanning --------------------------------------------------------------


async def scan(timeout: float = 8.0) -> list[PackAdvert]:
    """Every LiTime pack heard within ``timeout`` seconds, strongest first.

    A pack already connected to someone (this robot's link, another robot,
    the phone app) stops advertising and does not appear.
    """
    return [advert for advert, _device in await scan_devices(timeout)]


async def scan_devices(timeout: float = 8.0) -> list[tuple[PackAdvert, Any]]:
    """Like :func:`scan`, with each pack's bleak device for :meth:`PackClient.connect`."""
    bleak = _bleak()
    seen: dict[str, tuple[PackAdvert, Any]] = {}

    def on_advert(device: Any, adv: Any) -> None:
        pack = parse_advertisement(
            device.address,
            adv.local_name or device.name,
            dict(adv.manufacturer_data),
            list(adv.service_uuids or ()),
            adv.rssi,
        )
        if pack is None:
            return
        prev = seen.get(pack.address)
        if prev is not None:
            pack = PackAdvert(
                address=pack.address,
                name=pack.name or prev[0].name,
                rssi=_max_rssi(prev[0].rssi, pack.rssi),
            )
        seen[pack.address] = (pack, device)

    try:
        async with bleak.BleakScanner(on_advert):
            await asyncio.sleep(timeout)
    except Exception as exc:  # noqa: BLE001 - re-raised, maybe as unavailable
        raise _bluetooth_error(exc) from exc
    return sorted(
        seen.values(),
        key=lambda item: -(item[0].rssi if item[0].rssi is not None else -999),
    )


def _max_rssi(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


# -- one pack's connection -------------------------------------------------


class PackClient:
    """A GATT connection to one pack that answers status reads.

    Typical use::

        async with PackClient("C8:47:80:54:5B:3B") as pack:
            status = await pack.read_status()
    """

    def __init__(self, address: str, name: str | None = None) -> None:
        self.address = normalize_address(address)
        self.name = name
        self._client: BleakClient | None = None
        self._assembler = FrameAssembler()
        self._waiter: asyncio.Future[bytes] | None = None
        self._read_lock = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return self._client is not None and self._client.is_connected

    async def connect(
        self, timeout: float = _CONNECT_TIMEOUT_S, device: Any = None
    ) -> None:
        """Find the pack, connect and subscribe; retries a flaky first link.

        ``device`` is the pack's bleak device from :func:`scan_devices`; it
        skips the search on the first attempt. BlueZ runs one scan and one
        connection setup at a time, so connect packs one after another.

        A link to the pack that this computer still holds from a process
        that has gone is dropped first (:func:`drop_orphan_link`), since the
        pack does not advertise while it is connected.
        """
        bleak = _bleak()
        last: BaseException | None = None
        for attempt in range(_CONNECT_ATTEMPTS):
            if attempt:
                await asyncio.sleep(_CONNECT_RETRY_S)
            try:
                if await drop_orphan_link(self.address):
                    _logger.warning(
                        "battery pack %s: dropped a Bluetooth link nobody was "
                        "using, searching for the pack again",
                        self.label,
                    )
                    device = None
                if device is None or attempt:
                    device = await bleak.BleakScanner.find_device_by_filter(
                        self._matches, timeout=timeout
                    )
                if device is None:
                    raise TimeoutError(
                        f"battery pack {self.label} not found (out of range, "
                        "switched off, or connected to another device)"
                    )
                client = bleak.BleakClient(
                    device, timeout=timeout, disconnected_callback=self._on_disconnect
                )
                await client.connect()
                try:
                    await client.start_notify(NOTIFY_UUID, self._on_notify)
                except BaseException:
                    await client.disconnect()
                    raise
                self._client = client
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - retried, then re-raised
                last = _bluetooth_error(exc)
                if isinstance(last, BluetoothUnavailable):
                    raise last from exc
                _logger.debug("pack %s connect attempt failed: %s", self.label, exc)
        assert last is not None
        raise last

    async def disconnect(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.disconnect()
            except Exception as exc:  # noqa: BLE001 - already gone is fine
                _logger.debug("pack %s disconnect: %s", self.label, exc)

    async def read_status(self, timeout: float = _READ_TIMEOUT_S) -> PackStatus:
        """Send one status query and decode the reply."""
        async with self._read_lock:
            client = self._client
            if client is None or not client.is_connected:
                raise ConnectionError(f"battery pack {self.label} is not connected")
            loop = asyncio.get_running_loop()
            self._assembler.reset()
            self._waiter = loop.create_future()
            try:
                await client.write_gatt_char(WRITE_UUID, STATUS_REQUEST, response=False)
                frame = await asyncio.wait_for(self._waiter, timeout)
            finally:
                self._waiter = None
            return decode_status(frame)

    async def __aenter__(self) -> PackClient:
        await self.connect()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.disconnect()

    @property
    def label(self) -> str:
        return self.name or self.address

    def _matches(self, device: Any, adv: Any) -> bool:
        payload = adv.manufacturer_data.get(MANUFACTURER_ID)
        if payload is not None and len(payload) >= 6:
            return ":".join(f"{b:02X}" for b in payload[:6]) == self.address
        return device.address.upper() == self.address

    def _on_notify(self, _char: Any, data: bytearray) -> None:
        for frame in self._assembler.feed(bytes(data)):
            waiter = self._waiter
            if waiter is not None and not waiter.done() and len(frame) >= 105:
                waiter.set_result(frame)

    def _on_disconnect(self, _client: Any) -> None:
        waiter = self._waiter
        if waiter is not None and not waiter.done():
            waiter.set_exception(
                ConnectionError(f"battery pack {self.label} disconnected")
            )


async def read_pack(address: str, name: str | None = None) -> PackStatus:
    """Connect to one pack, read its status once, and disconnect."""
    async with PackClient(address, name) as pack:
        return await pack.read_status()


# -- pairing -----------------------------------------------------------------


@dataclass(frozen=True)
class PairedPack:
    address: str
    name: str | None = None

    @property
    def label(self) -> str:
        return self.name or self.address


@dataclass
class PackPairing:
    """The packs this robot is paired with, persisted as JSON.

    ``auto_find`` lets ``axol serve`` look for the packs by itself on a Jelly
    with nothing paired. Forgetting every pack switches it off, so the packs
    an operator released (for the LiTime app, say) are not paired again
    behind their back; finding packs again switches it back on.
    """

    packs: list[PairedPack] = field(default_factory=list)
    auto_find: bool = True

    @staticmethod
    def default_path() -> Path:
        return almond_path(PAIRING_FILE)

    @classmethod
    def load(cls, path: str | Path | None = None) -> PackPairing:
        target = Path(path) if path is not None else cls.default_path()
        try:
            from ..utils.state_files import secure_read_text

            raw = json.loads(secure_read_text(target))
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as exc:
            _logger.warning("ignoring unreadable %s: %s", target, exc)
            return cls()
        packs: list[PairedPack] = []
        auto_find = not (isinstance(raw, dict) and raw.get("auto_find") is False)
        for entry in raw.get("packs", []) if isinstance(raw, dict) else []:
            try:
                packs.append(
                    PairedPack(
                        address=normalize_address(str(entry["address"])),
                        name=entry.get("name") or None,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return cls(packs=packs, auto_find=auto_find)

    def save(self, path: str | Path | None = None) -> None:
        from ..utils.paths import adopt_state_file
        from ..utils.state_files import (
            secure_atomic_write_json,
            secure_ensure_directory,
        )

        target = Path(path) if path is not None else self.default_path()
        secure_ensure_directory(target.parent)
        secure_atomic_write_json(
            target,
            {
                "packs": [{"address": p.address, "name": p.name} for p in self.packs],
                "auto_find": self.auto_find,
            },
            mode=0o644,
        )
        adopt_state_file(target)

    @property
    def addresses(self) -> list[str]:
        return [p.address for p in self.packs]


# -- the load test -----------------------------------------------------------

# On/off seconds of the load pattern, starting with load off. Uneven lengths so
# that a periodic load on another robot cannot line up with it.
LOAD_PATTERN_S: tuple[float, ...] = (5.0, 5.0, 4.0, 3.0, 5.0, 6.0, 4.0, 4.0, 5.0)

# Skip readings this soon after the load switches: the Jetson's regulator and
# the BMS's current filter take a moment to settle.
_SETTLE_S = 1.5
# What counts as following the load. The extra draw of a busy Jetson splits
# over up to two packs: a few hundred mA each, against a ~44 mA reading step
# (above the BMS's ~1 A zero band; see the module docstring).
MIN_STEP_A = 0.12
MIN_SCORE = 6.0
MIN_CORRELATION = 0.6
# Floor for the reading noise (half a reading step), so a pack whose current
# never changes inside a window does not divide by zero.
_NOISE_FLOOR_A = 0.022

# The fallback when no pack follows the load (:func:`suggest_by_signal`). A
# robot's own packs sit inside its Jelly, a few tens of cm from the Jetson's
# antenna: around -30 dBm, against -80 to -90 dBm for packs in other robots
# across a room. Only a clear gap counts.
SUGGEST_MIN_RSSI = -60  # dBm, the weakest a suggested pack may be
SUGGEST_MARGIN_DB = 20  # every other pack at least this much weaker
# A suggested pack must read flat, as a robot's own pack under the BMS's
# zero band does: a pack showing current that did not follow is powering
# something else.
_SUGGEST_FLAT_A = 0.05


def load_windows(
    start: float, pattern: Sequence[float] = LOAD_PATTERN_S
) -> list[tuple[float, float]]:
    """``(on, off)`` times of each load-on window for a pattern started at ``start``."""
    windows: list[tuple[float, float]] = []
    t = start
    for i, length in enumerate(pattern):
        if i % 2 == 1:
            windows.append((t, t + length))
        t += length
    return windows


@dataclass(frozen=True)
class LoadResponse:
    """How one pack's current followed the load pattern."""

    address: str
    # Extra discharge current while the load was on, A. Positive when the
    # pack supplied the extra power.
    step: float
    score: float  # step over its standard error
    correlation: float  # of discharge current with the on/off pattern
    samples: int
    matched: bool
    mean_current: float  # A over the whole test, positive charging


def score_load_response(
    address: str,
    samples: Iterable[tuple[float, float]],
    windows: Sequence[tuple[float, float]],
    end: float,
    *,
    start: float | None = None,
    settle: float = _SETTLE_S,
) -> LoadResponse:
    """Score one pack's ``(time, current)`` readings against the load windows.

    Readings within ``settle`` seconds after any load switch are skipped; the
    rest are "on" or "off". A pack matches when its discharge rises by at
    least :data:`MIN_STEP_A` with the load, clearly above its noise.
    """
    on: list[float] = []
    off: list[float] = []
    begin = start if start is not None else (windows[0][0] if windows else 0.0)
    all_currents: list[float] = []
    for t, current in samples:
        if t < begin or t > end:
            continue
        all_currents.append(current)
        # Discharge positive, so "follows the load" reads as a positive step.
        discharge = -current
        state: bool | None = False
        for t_on, t_off in windows:
            if t_on <= t < t_off:
                state = True if t >= t_on + settle else None
                break
            if t_off <= t < t_off + settle:
                state = None
                break
        if t < begin + settle:
            state = None
        if state is True:
            on.append(discharge)
        elif state is False:
            off.append(discharge)
    mean_current = sum(all_currents) / len(all_currents) if all_currents else 0.0
    n = len(on) + len(off)
    if len(on) < 3 or len(off) < 3:
        return LoadResponse(address, 0.0, 0.0, 0.0, n, False, mean_current)
    mean_on = sum(on) / len(on)
    mean_off = sum(off) / len(off)
    step = mean_on - mean_off
    ss = sum((x - mean_on) ** 2 for x in on) + sum((x - mean_off) ** 2 for x in off)
    sd = max(math.sqrt(ss / max(1, n - 2)), _NOISE_FLOOR_A)
    score = step / (sd * math.sqrt(1 / len(on) + 1 / len(off)))
    # Point-biserial correlation of discharge with the on/off indicator.
    values = on + off
    mean_all = sum(values) / n
    var_all = sum((x - mean_all) ** 2 for x in values) / n
    p = len(on) / n
    correlation = (
        0.0 if var_all <= 0 else step * math.sqrt(p * (1 - p)) / math.sqrt(var_all)
    )
    matched = (
        step >= MIN_STEP_A and score >= MIN_SCORE and correlation >= MIN_CORRELATION
    )
    return LoadResponse(
        address=address,
        step=step,
        score=score,
        correlation=correlation,
        samples=n,
        matched=matched,
        mean_current=mean_current,
    )


def suggest_by_signal(
    responses: Iterable[LoadResponse], rssi: Mapping[str, int | None]
) -> list[str]:
    """The one or two packs that are probably this robot's, by Bluetooth signal.

    The fallback for a load test where no pack followed the load: on a robot
    whose load swing cannot lift its packs past the BMS's zero band (an Orin
    NX on two packs), its own packs read a flat 0 A like spares. They are
    still far closer to the robot than any other pack.

    ``rssi`` holds every pack the scan saw, including the ones the test could
    not read, so they count against a suggestion. Returns their addresses,
    strongest first, only when the strongest one or two packs are at least
    :data:`SUGGEST_MIN_RSSI`, read flat, and stand :data:`SUGGEST_MARGIN_DB`
    clear of every other pack; otherwise ``[]``. A suggestion is for the
    operator to confirm, never to pair automatically.
    """
    responses = list(responses)
    if any(r.matched for r in responses):
        return []
    # A pack already connected (paired) does not advertise, so its signal is
    # unknown and the comparison cannot be made. That holds whether it was
    # read or dropped out of the test (it then sits only in ``rssi``).
    if any(rssi.get(r.address) is None for r in responses) or any(
        level is None for level in rssi.values()
    ):
        return []
    flat = {r.address for r in responses if abs(r.mean_current) < _SUGGEST_FLAT_A}
    ranked = sorted(
        ((level, address) for address, level in rssi.items() if level is not None),
        reverse=True,
    )
    for count in range(MAX_PACKS, 0, -1):
        if len(ranked) < count:
            continue
        top = ranked[:count]
        if any(level < SUGGEST_MIN_RSSI or a not in flat for level, a in top):
            continue
        if len(ranked) > count and ranked[count][0] > top[-1][0] - SUGGEST_MARGIN_DB:
            continue
        return [address for _, address in top]
    return []


# A bare interpreter (no site, no almond_axol import) that spins one core.
_SPIN_SOURCE = (
    "import os\ntry:\n os.nice(19)\nexcept OSError:\n pass\nwhile True:\n pass\n"
)

# A GPU busy loop: independent FMA chains, compiled by the driver's JIT from
# PTX for the oldest Jetson target, so it runs on any Jetson from Orin to Thor.
# The store only happens if the sum is +inf (never), which keeps the loop from
# being optimized away.
_GPU_PTX = b"""
.version 6.0
.target sm_53
.address_size 64
.visible .entry spin(.param .u64 out, .param .u32 iters)
{
  .reg .f32 %f<9>;
  .reg .u32 %r<4>;
  .reg .pred %p<3>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd1, [out];
  ld.param.u32 %r1, [iters];
  mov.u32 %r2, %tid.x;
  cvt.rn.f32.u32 %f1, %r2;
  add.f32 %f2, %f1, 0f3F800000;
  add.f32 %f3, %f1, 0f40000000;
  add.f32 %f4, %f1, 0f40400000;
  mov.f32 %f7, 0f3F7FF972;
  mov.f32 %f8, 0f38D1B717;
  mov.u32 %r3, 0;
LOOP:
  fma.rn.f32 %f1, %f1, %f7, %f8;
  fma.rn.f32 %f2, %f2, %f7, %f8;
  fma.rn.f32 %f3, %f3, %f7, %f8;
  fma.rn.f32 %f4, %f4, %f7, %f8;
  fma.rn.f32 %f1, %f1, %f7, %f8;
  fma.rn.f32 %f2, %f2, %f7, %f8;
  fma.rn.f32 %f3, %f3, %f7, %f8;
  fma.rn.f32 %f4, %f4, %f7, %f8;
  add.u32 %r3, %r3, 1;
  setp.lt.u32 %p1, %r3, %r1;
  @%p1 bra LOOP;
  add.f32 %f1, %f1, %f2;
  add.f32 %f3, %f3, %f4;
  add.f32 %f1, %f1, %f3;
  setp.eq.f32 %p2, %f1, 0f7F800000;
  @!%p2 bra DONE;
  st.global.f32 [%rd1], %f1;
DONE:
  ret;
}
"""

# A bare interpreter that keeps the GPU busy through the CUDA driver API
# (ctypes on libcuda, so no CUDA-enabled Python package is needed). It prints
# "ready" once the kernel is loaded and exits quietly on a host without a
# usable GPU. Each launch is a few ms (about 5 ms on an AGX Orin), so a
# SIGSTOP idles the GPU almost at once.
_GPU_SPIN_SOURCE = f"""\
import ctypes, os, sys
try:
    os.nice(19)
except OSError:
    pass
try:
    cu = ctypes.CDLL("libcuda.so.1")
except OSError:
    sys.exit(0)
def ok(rc):
    if rc:
        sys.exit(0)
ok(cu.cuInit(0))
dev = ctypes.c_int()
ok(cu.cuDeviceGet(ctypes.byref(dev), 0))
ctx = ctypes.c_void_p()
ok(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev))
ok(cu.cuCtxSetCurrent(ctx))
mod = ctypes.c_void_p()
ok(cu.cuModuleLoadData(ctypes.byref(mod), {_GPU_PTX!r}))
fn = ctypes.c_void_p()
ok(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"spin"))
out = ctypes.c_uint64()
ok(cu.cuMemAlloc_v2(ctypes.byref(out), 64))
iters = ctypes.c_uint32(20000)
args = (ctypes.c_void_p * 2)(
    ctypes.cast(ctypes.byref(out), ctypes.c_void_p),
    ctypes.cast(ctypes.byref(iters), ctypes.c_void_p),
)
ok(cu.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, args, None))
ok(cu.cuCtxSynchronize())
sys.stdout.write("ready\\n")
sys.stdout.flush()
while True:
    ok(cu.cuLaunchKernel(fn, 256, 1, 1, 256, 1, 1, 0, None, args, None))
    ok(cu.cuCtxSynchronize())
"""
# How long the GPU worker may take to start CUDA and load its kernel.
_GPU_READY_TIMEOUT_S = 10.0


class LoadPulser:
    """Keeps every CPU core and the GPU busy, at the lowest priority, while on.

    Real work on the robot still runs first on the CPU (the workers are
    ``nice 19``). On an idle Jetson the load raises the draw from the battery
    by tens of watts: about 14 W from the CPU and 22 W more from the GPU on
    an AGX Orin. :meth:`open` starts one paused worker per core and, where
    ``libcuda`` and a GPU are present, one paused GPU worker; :meth:`start`
    and :meth:`stop` resume and pause them (``SIGCONT`` / ``SIGSTOP``), so
    the load switches at once; :meth:`close` kills them.
    """

    def __init__(self, processes: int | None = None, *, gpu: bool = True) -> None:
        self._count = processes or os.cpu_count() or 1
        self._gpu = gpu
        self._procs: list[subprocess.Popen[bytes]] = []
        self._gpu_active = False
        self._on = False

    @property
    def on(self) -> bool:
        return self._on

    @property
    def gpu_active(self) -> bool:
        """The GPU worker started and is part of the load."""
        return self._gpu_active

    def open(self) -> None:
        if self._procs:
            return
        if self._gpu:
            self._open_gpu()
        for _ in range(self._count):
            proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _SPIN_SOURCE],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.kill(proc.pid, signal.SIGSTOP)
            self._procs.append(proc)

    def _open_gpu(self) -> None:
        """Start the GPU worker, wait for its kernel to load, then pause it."""
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", _GPU_SPIN_SOURCE],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        ready, _, _ = select.select([proc.stdout], [], [], _GPU_READY_TIMEOUT_S)
        line = proc.stdout.readline() if ready else b""
        if line.strip() != b"ready":
            _logger.info("battery load test: no GPU load on this host (CPU only)")
            proc.kill()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            proc.stdout.close()
            return
        os.kill(proc.pid, signal.SIGSTOP)
        proc.stdout.close()
        self._procs.append(proc)
        self._gpu_active = True

    def _signal(self, sig: int) -> None:
        for proc in self._procs:
            try:
                os.kill(proc.pid, sig)
            except ProcessLookupError:
                pass

    def start(self) -> None:
        self.open()
        self._signal(signal.SIGCONT)
        self._on = True

    def stop(self) -> None:
        self._signal(signal.SIGSTOP)
        self._on = False

    def close(self) -> None:
        procs, self._procs = self._procs, []
        self._on = False
        self._gpu_active = False
        for proc in procs:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass

    def __del__(self) -> None:  # pragma: no cover - last-resort cleanup
        self.close()


@dataclass(frozen=True)
class LoadTestResult:
    responses: list[LoadResponse]
    names: dict[str, str | None]
    unreachable: dict[str, str]  # address -> why it could not be read

    @property
    def matched(self) -> list[LoadResponse]:
        return [r for r in self.responses if r.matched]


async def run_load_test(
    clients: dict[str, PackClient],
    *,
    pattern: Sequence[float] = LOAD_PATTERN_S,
    pulser: LoadPulser | None = None,
    poll_interval: float = 0.5,
    settle: float = _SETTLE_S,
    progress: Callable[[float], None] | None = None,
) -> LoadTestResult:
    """Pulse the robot's load and score every connected pack's response.

    ``clients`` must already be connected. Each is polled every
    ``poll_interval`` seconds for the length of the pattern.
    """
    pulser = pulser if pulser is not None else LoadPulser()
    await asyncio.to_thread(pulser.open)
    samples: dict[str, list[tuple[float, float]]] = {a: [] for a in clients}
    failures: dict[str, str] = {}
    total = sum(pattern)
    loop = asyncio.get_running_loop()
    start = loop.time()
    windows = load_windows(start, pattern)
    end = start + total

    async def poll(address: str, client: PackClient) -> None:
        misses = 0
        while loop.time() < end:
            t0 = loop.time()
            try:
                status = await client.read_status()
                samples[address].append((loop.time(), status.current))
                misses = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one miss is not fatal
                misses += 1
                if misses >= 5 or not client.connected:
                    failures[address] = str(exc) or type(exc).__name__
                    return
            await asyncio.sleep(max(0.0, poll_interval - (loop.time() - t0)))

    async def drive_load() -> None:
        for on, off in windows:
            await asyncio.sleep(max(0.0, on - loop.time()))
            pulser.start()
            await asyncio.sleep(max(0.0, off - loop.time()))
            pulser.stop()
            if progress is not None:
                progress(min(1.0, (loop.time() - start) / total))

    tasks = [asyncio.ensure_future(poll(a, c)) for a, c in clients.items()]
    try:
        await drive_load()
        await asyncio.sleep(max(0.0, end - loop.time()))
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.to_thread(pulser.close)
    if progress is not None:
        progress(1.0)
    responses = [
        score_load_response(a, samples[a], windows, end, start=start, settle=settle)
        for a in clients
        if a not in failures
    ]
    responses.sort(key=lambda r: -r.score)
    return LoadTestResult(
        responses=responses,
        names={a: c.name for a, c in clients.items()},
        unreachable=failures,
    )


def pack_status_dict(status: PackStatus) -> dict[str, Any]:
    """A pack reading as JSON for the API."""
    return {
        "voltage": round(status.voltage, 3),
        "terminalVoltage": round(status.terminal_voltage, 3),
        "current": round(status.current, 3),
        "power": round(status.power, 1),
        "soc": status.soc,
        "soh": status.soh,
        "remainingAh": round(status.remaining_ah, 2),
        "fullCapacityAh": round(status.full_capacity_ah, 2),
        "cycles": status.cycles,
        "dischargedAhTotal": status.discharged_ah_total,
        "cellTemperature": status.cell_temperature,
        "bmsTemperature": status.bms_temperature,
        "cellVoltages": [round(v, 3) for v in status.cell_voltages],
        "cellSpread": round(status.cell_spread, 3),
        "state": status.state,
        "charging": status.charging,
        "dischargeOff": status.discharge_off,
        "protections": list(status.protections),
        "protectionMask": status.protection_mask,
        "failureMask": status.failure_mask,
        "balancingMask": status.balancing_mask,
    }


def combine(statuses: Sequence[PackStatus]) -> dict[str, Any] | None:
    """Packs in parallel as one battery: summed charge and current."""
    if not statuses:
        return None
    remaining = sum(s.remaining_ah for s in statuses)
    full = sum(s.full_capacity_ah for s in statuses)
    current = sum(s.current for s in statuses)
    voltage = sum(s.voltage for s in statuses) / len(statuses)
    soc = (
        100.0 * remaining / full
        if full > 0
        else float(sum(s.soc for s in statuses) / len(statuses))
    )
    protections = sorted({p for s in statuses for p in s.protections})
    return {
        "soc": round(soc, 1),
        "remainingAh": round(remaining, 2),
        "fullCapacityAh": round(full, 2),
        "current": round(current, 3),
        "power": round(voltage * current, 1),
        "voltage": round(voltage, 3),
        "charging": current > 0.05 or any(s.state == "charging" for s in statuses),
        "maxTemperature": max(
            max(s.cell_temperature, s.bms_temperature) for s in statuses
        ),
        "minTemperature": min(s.cell_temperature for s in statuses),
        "protections": protections,
        "dischargeOff": any(s.discharge_off for s in statuses),
    }


# -- run time ------------------------------------------------------------------

# How far back the average draw looks. Long enough to cover the stop-and-go of
# teleop or driving, short enough that a change of task shows within minutes.
RUNTIME_WINDOW_S = 600.0
# No estimate until the samples span this long: one burst is not a draw.
RUNTIME_MIN_SPAN_S = 30.0
# A pack reading inside the BMS's zero band (it reports 0 A for anything under
# about 1 A) is still powering the robot: an idle AGX Orin robot draws about
# 0.4 A per pack across two packs. Count such a reading as the middle of the
# band rather than as nothing, so an idle robot gets a finite run time.
ZERO_BAND_DRAW_A = 0.5
# Below this a reading is in the zero band (the BMS steps in ~44 mA).
_ZERO_A = 0.05


def pack_draw(status: PackStatus) -> float:
    """Amps a pack supplies (positive), counting a zero-band reading as :data:`ZERO_BAND_DRAW_A`."""
    if status.current <= -_ZERO_A:
        return -status.current
    if status.current < _ZERO_A:
        return ZERO_BAND_DRAW_A
    return 0.0


class RuntimeEstimator:
    """Run time left from the packs' average draw over the last few minutes.

    :meth:`add` takes one reading of every paired pack (call it once per poll
    of the whole set). The draw is averaged over :data:`RUNTIME_WINDOW_S`, so
    a burst of driving or a still robot does not swing the estimate. Charging
    clears the history: the draw before a charge says little about after it.
    """

    def __init__(
        self,
        window_s: float = RUNTIME_WINDOW_S,
        min_span_s: float = RUNTIME_MIN_SPAN_S,
    ) -> None:
        self._window = window_s
        self._min_span = min_span_s
        self._samples: deque[tuple[float, float]] = deque()

    def add(self, statuses: Sequence[PackStatus], now: float) -> None:
        if not statuses:
            return
        if any(s.current >= _ZERO_A or s.state == "charging" for s in statuses):
            self._samples.clear()
            return
        self._samples.append((now, sum(pack_draw(s) for s in statuses)))
        while self._samples and now - self._samples[0][0] > self._window:
            self._samples.popleft()

    def reset(self) -> None:
        self._samples.clear()

    @property
    def span_s(self) -> float:
        """Seconds the samples in the window cover."""
        if len(self._samples) < 2:
            return 0.0
        return self._samples[-1][0] - self._samples[0][0]

    @property
    def average_draw(self) -> float | None:
        """Mean amps over the window, or None until it spans :data:`RUNTIME_MIN_SPAN_S`."""
        if self.span_s < self._min_span:
            return None
        return sum(d for _, d in self._samples) / len(self._samples)

    def hours_left(self, remaining_ah: float) -> float | None:
        """Hours until ``remaining_ah`` runs out at the average draw."""
        draw = self.average_draw
        if draw is None or draw <= 0 or remaining_ah <= 0:
            return None
        return remaining_ah / draw
