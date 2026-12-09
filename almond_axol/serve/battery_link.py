"""The control panel's link to Jelly's LiTime battery packs over Bluetooth.

The packs this robot is paired with (:class:`~almond_axol.robot.battery_packs.PackPairing`,
``~/.almond/battery_packs.json``) are held connected and read every
:data:`_POLL_INTERVAL_S`; the panel and ``/api/battery/status`` show each
pack's BMS reading and the packs combined. With nothing paired the link
sends nothing over the air.

Finding the packs (:meth:`BatteryLink.start_find`) scans for every LiTime
pack in range, connects to each one, and runs the load test from
:func:`~almond_axol.robot.battery_packs.run_load_test`: about 40 s in which
the robot's CPU load switches on and off and the packs whose current follows
are reported as this robot's. The test never moves anything, and it stops
early when an operation starts. Pairing the packs it found is a separate
call (:meth:`BatteryLink.pair`), so the operator confirms the result.

Like the Jelly link, the BLE work runs on its own asyncio loop in a daemon
thread so bleak's D-Bus traffic never touches uvicorn's loop. BLE is not a
CAN bus: operations do not borrow it, so the link keeps reading while
teleop or data collection runs.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..robot.battery_packs import (
    LOAD_PATTERN_S,
    MAX_PACKS,
    BluetoothUnavailable,
    PackClient,
    PackPairing,
    PairedPack,
    combine,
    pack_status_dict,
    run_load_test,
    scan_devices,
)
from ..robot.litime import PackStatus, normalize_address, unit_code

_logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 2.0
# A reading older than this is shown as stale.
_FRESH_S = 10.0
# Back-off between reconnect attempts to a paired pack that is not answering.
_RECONNECT_MIN_S = 5.0
_RECONNECT_MAX_S = 60.0
_SCAN_S = 8.0

FIND_IDLE = "idle"
FIND_SCANNING = "scanning"
FIND_CONNECTING = "connecting"
FIND_MEASURING = "measuring"
FIND_DONE = "done"
FIND_ERROR = "error"
_FIND_ACTIVE = {FIND_SCANNING, FIND_CONNECTING, FIND_MEASURING}


@dataclass
class _PackState:
    pack: PairedPack
    client: PackClient | None = None
    status: PackStatus | None = None
    read_at: float | None = None  # monotonic
    error: str | None = None
    next_attempt: float = 0.0
    backoff: float = _RECONNECT_MIN_S
    connecting: bool = False


class BatteryLink:
    """Owns the BLE connections to the paired packs and the find-packs test."""

    def __init__(
        self,
        *,
        pairing_path: str | Path | None = None,
        busy: Callable[[], bool] | None = None,
    ) -> None:
        self._pairing_path = pairing_path
        self._busy = busy or (lambda: False)
        self._lock = threading.Lock()
        self._pairing = PackPairing.load(pairing_path)
        self._packs: dict[str, _PackState] = {
            p.address: _PackState(p) for p in self._pairing.packs
        }
        self._unavailable: str | None = None
        self._find: dict[str, Any] = {"state": FIND_IDLE}
        self._find_task: asyncio.Task[Any] | None = None
        # Polling pauses while the find test owns the radio.
        self._paused = False
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="axol-battery-link", daemon=True
        )
        self._thread.start()
        self._poll_task = asyncio.run_coroutine_threadsafe(
            self._poll_loop(), self._loop
        )

    # -- public API (any thread) ----------------------------------------------

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            packs = [self._pack_entry(state, now) for state in self._packs.values()]
            live = [
                s.status
                for s in self._packs.values()
                if s.status is not None
                and s.read_at is not None
                and now - s.read_at <= _FRESH_S
            ]
            find = dict(self._find)
            unavailable = self._unavailable
        return {
            "available": unavailable is None,
            "unavailableReason": unavailable,
            "paired": bool(packs),
            "packs": packs,
            # Only packs read in the last few seconds; the panel shows the
            # combined battery only when every paired pack is live.
            "combined": combine(live),
            "allLive": bool(packs) and len(live) == len(packs),
            "find": find,
        }

    def scan(self) -> dict[str, Any]:
        """Every LiTime pack in range, with the paired ones marked."""
        future = asyncio.run_coroutine_threadsafe(self._scan(), self._loop)
        return future.result(timeout=_SCAN_S + 15.0)

    def start_find(self) -> dict[str, Any]:
        """Start the find-packs test; returns the status with its progress."""
        if self._busy():
            raise RuntimeError(
                "Stop the running operation before finding battery packs: the test "
                "needs the computer idle."
            )
        with self._lock:
            if self._find.get("state") in _FIND_ACTIVE:
                raise RuntimeError("Already finding battery packs.")
            self._find = {
                "state": FIND_SCANNING,
                "progress": 0.0,
                "startedAt": time.time(),
            }
        asyncio.run_coroutine_threadsafe(self._start_find_task(), self._loop).result(
            5.0
        )
        return self.status()

    def cancel_find(self) -> dict[str, Any]:
        task = self._find_task
        if task is not None and not task.done():
            self._loop.call_soon_threadsafe(task.cancel)
        return self.status()

    def pair(self, packs: list[dict[str, Any]]) -> dict[str, Any]:
        """Replace the paired packs with ``packs`` (``{"address", "name"?}`` each)."""
        entries: list[PairedPack] = []
        seen: set[str] = set()
        for entry in packs:
            address = normalize_address(str(entry["address"]))
            if address in seen:
                continue
            seen.add(address)
            name = entry.get("name") or self._known_name(address)
            entries.append(PairedPack(address, name))
        if len(entries) > MAX_PACKS:
            raise ValueError(
                f"A robot has one or two battery packs, not {len(entries)}."
            )
        asyncio.run_coroutine_threadsafe(self._set_pairing(entries), self._loop).result(
            30.0
        )
        return self.status()

    def unpair(self, address: str | None = None) -> dict[str, Any]:
        """Forget one pack, or every pack when ``address`` is None."""
        keep: list[PairedPack] = []
        if address is not None:
            target = normalize_address(address)
            with self._lock:
                keep = [
                    s.pack for s in self._packs.values() if s.pack.address != target
                ]
        asyncio.run_coroutine_threadsafe(self._set_pairing(keep), self._loop).result(
            30.0
        )
        return self.status()

    def shutdown(self) -> None:
        async def stop() -> None:
            self._poll_task.cancel()
            task = self._find_task
            if task is not None:
                task.cancel()
            for state in list(self._packs.values()):
                await self._drop(state)

        try:
            asyncio.run_coroutine_threadsafe(stop(), self._loop).result(15.0)
        except Exception as exc:  # noqa: BLE001 - shutting down regardless
            _logger.debug("battery link shutdown: %s", exc)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)

    # -- helpers ----------------------------------------------------------------

    def _known_name(self, address: str) -> str | None:
        with self._lock:
            state = self._packs.get(address)
            if state is not None and state.pack.name:
                return state.pack.name
            for result in self._find.get("results", []) or []:
                if result.get("address") == address:
                    return result.get("name")
        return None

    @staticmethod
    def _pack_entry(state: _PackState, now: float) -> dict[str, Any]:
        connected = state.client is not None and state.client.connected
        age = None if state.read_at is None else max(0.0, now - state.read_at)
        return {
            "address": state.pack.address,
            "name": state.pack.name,
            "unit": unit_code(state.pack.name),
            "connected": connected,
            "connecting": state.connecting,
            "live": connected and age is not None and age <= _FRESH_S,
            "ageSeconds": None if age is None else round(age, 1),
            "error": state.error,
            "status": None if state.status is None else pack_status_dict(state.status),
        }

    # -- loop side -----------------------------------------------------------------

    async def _poll_loop(self) -> None:
        while True:
            start = self._loop.time()
            if not self._paused:
                for state in list(self._packs.values()):
                    if self._paused:
                        break
                    await self._poll_one(state)
            await asyncio.sleep(
                max(0.2, _POLL_INTERVAL_S - (self._loop.time() - start))
            )

    async def _poll_one(self, state: _PackState) -> None:
        now = time.monotonic()
        client = state.client
        if client is None or not client.connected:
            if now < state.next_attempt:
                return
            await self._connect(state)
            return
        try:
            status = await client.read_status()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a missed read is retried
            with self._lock:
                state.error = _describe(exc)
            if not client.connected:
                await self._drop(state)
            return
        with self._lock:
            state.status = status
            state.read_at = time.monotonic()
            state.error = None
            state.backoff = _RECONNECT_MIN_S

    async def _connect(self, state: _PackState, device: Any = None) -> bool:
        client = PackClient(state.pack.address, state.pack.name)
        with self._lock:
            state.connecting = True
        try:
            await client.connect(device=device)
        except asyncio.CancelledError:
            raise
        except BluetoothUnavailable as exc:
            with self._lock:
                self._unavailable = str(exc)
                state.connecting = False
                state.error = str(exc)
                state.next_attempt = time.monotonic() + _RECONNECT_MAX_S
            return False
        except Exception as exc:  # noqa: BLE001 - retried with back-off
            with self._lock:
                state.connecting = False
                state.error = _describe(exc)
                state.next_attempt = time.monotonic() + state.backoff
                state.backoff = min(_RECONNECT_MAX_S, state.backoff * 2)
            return False
        with self._lock:
            self._unavailable = None
            state.client = client
            state.connecting = False
            state.error = None
        return True

    async def _drop(self, state: _PackState) -> None:
        client = state.client
        state.client = None
        if client is not None:
            await client.disconnect()

    async def _set_pairing(self, entries: list[PairedPack]) -> None:
        wanted = {p.address: p for p in entries}
        for address, state in list(self._packs.items()):
            if address not in wanted:
                await self._drop(state)
                with self._lock:
                    del self._packs[address]
        with self._lock:
            for address, pack in wanted.items():
                if address in self._packs:
                    self._packs[address].pack = pack
                else:
                    self._packs[address] = _PackState(pack)
            self._pairing = PackPairing(packs=list(wanted.values()))
        await asyncio.to_thread(self._pairing.save, self._pairing_path)

    async def _scan(self) -> dict[str, Any]:
        try:
            found = await scan_devices(_SCAN_S)
        except BluetoothUnavailable as exc:
            with self._lock:
                self._unavailable = str(exc)
            raise
        with self._lock:
            self._unavailable = None
            paired = dict(self._packs)
        packs = [
            {
                "address": advert.address,
                "name": advert.name,
                "unit": advert.unit,
                "rssi": advert.rssi,
                "paired": advert.address in paired,
            }
            for advert, _device in found
        ]
        # Connected packs stop advertising: list the paired ones regardless.
        listed = {p["address"] for p in packs}
        for address, state in paired.items():
            if address not in listed:
                packs.append(
                    {
                        "address": address,
                        "name": state.pack.name,
                        "unit": unit_code(state.pack.name),
                        "rssi": None,
                        "paired": True,
                    }
                )
        return {"packs": packs}

    async def _start_find_task(self) -> None:
        self._find_task = asyncio.ensure_future(self._find_packs())

    def _set_find(self, **fields: Any) -> None:
        with self._lock:
            self._find.update(fields)

    async def _find_packs(self) -> None:
        temporary: dict[str, PackClient] = {}
        self._paused = True
        try:
            self._set_find(state=FIND_SCANNING, progress=0.0)
            found = await scan_devices(_SCAN_S)
            self._set_find(state=FIND_CONNECTING)
            clients: dict[str, PackClient] = {}
            names: dict[str, str | None] = {}
            rssi: dict[str, int | None] = {}
            skipped: dict[str, str] = {}
            # Paired packs already connected take part through their link.
            for address, state in list(self._packs.items()):
                if state.client is not None and state.client.connected:
                    clients[address] = state.client
                    names[address] = state.pack.name
                    rssi[address] = None
            for advert, device in found:
                if advert.address in clients:
                    continue
                names[advert.address] = advert.name
                rssi[advert.address] = advert.rssi
                client = PackClient(advert.address, advert.name)
                try:
                    await client.connect(device=device)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - reported per pack
                    skipped[advert.address] = _describe(exc)
                    continue
                clients[advert.address] = client
                temporary[advert.address] = client
            if self._busy():
                raise RuntimeError("An operation started, so the test stopped.")
            if not clients:
                self._set_find(
                    state=FIND_DONE,
                    progress=1.0,
                    results=[],
                    skipped=_skipped_list(skipped, names),
                    finishedAt=time.time(),
                )
                return
            self._set_find(
                state=FIND_MEASURING, progress=0.0, seconds=sum(LOAD_PATTERN_S)
            )
            measure = asyncio.ensure_future(
                run_load_test(
                    clients, progress=lambda f: self._set_find(progress=round(f, 2))
                )
            )
            while not measure.done():
                if self._busy():
                    measure.cancel()
                    raise RuntimeError("An operation started, so the test stopped.")
                await asyncio.sleep(0.5)
            result = measure.result()
            for address, reason in result.unreachable.items():
                skipped[address] = reason
            results = [
                {
                    "address": r.address,
                    "name": names.get(r.address),
                    "unit": unit_code(names.get(r.address)),
                    "rssi": rssi.get(r.address),
                    "matched": r.matched,
                    "step": round(r.step, 3),
                    "score": round(r.score, 1),
                    "correlation": round(r.correlation, 2),
                    "meanCurrent": round(r.mean_current, 3),
                    "paired": r.address in self._packs,
                }
                for r in result.responses
            ]
            self._set_find(
                state=FIND_DONE,
                progress=1.0,
                results=results,
                skipped=_skipped_list(skipped, names),
                finishedAt=time.time(),
            )
        except asyncio.CancelledError:
            self._set_find(state=FIND_ERROR, error="Stopped.", finishedAt=time.time())
            raise
        except BluetoothUnavailable as exc:
            with self._lock:
                self._unavailable = str(exc)
            self._set_find(state=FIND_ERROR, error=str(exc), finishedAt=time.time())
        except Exception as exc:  # noqa: BLE001 - reported to the panel
            _logger.warning("finding battery packs failed: %s", exc)
            self._set_find(
                state=FIND_ERROR, error=_describe(exc), finishedAt=time.time()
            )
        finally:
            for client in temporary.values():
                await client.disconnect()
            self._paused = False


def _skipped_list(
    skipped: dict[str, str], names: dict[str, str | None]
) -> list[dict[str, Any]]:
    return [
        {"address": a, "name": names.get(a), "reason": reason}
        for a, reason in skipped.items()
    ]


def _describe(exc: BaseException) -> str:
    text = str(exc).strip()
    return text or type(exc).__name__
