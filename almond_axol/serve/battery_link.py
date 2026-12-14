"""The control panel's link to Jelly's LiTime battery packs over Bluetooth.

The packs this robot is paired with (:class:`~almond_axol.robot.battery_packs.PackPairing`,
``~/.almond/battery_packs.json``) are held connected and read every
:data:`_POLL_INTERVAL_S`; the panel and ``/api/battery/status`` show each
pack's BMS reading and the packs combined. With nothing paired the link
sends nothing over the air.

Run time left (``combined.hoursLeft``) is the packs' remaining charge over
their average draw in the last few minutes
(:class:`~almond_axol.robot.battery_packs.RuntimeEstimator`), taken from the
poll cycles in which every paired pack answered.

Finding the packs (:meth:`BatteryLink.start_find`) scans for every LiTime
pack in range, connects to each one, and runs the load test from
:func:`~almond_axol.robot.battery_packs.run_load_test`: about 40 s in which
the robot's CPU and GPU load switches on and off and the packs whose current follows
are reported as this robot's. The test never moves anything, and it stops
early when an operation starts. Pairing the packs it found is a separate
call (:meth:`BatteryLink.pair`), so the operator confirms the result.

Automatic pairing: on a Jelly (its wheel or lift bus present) with nothing
paired, the link runs the same test by itself a couple of minutes after the
server starts, once nothing is running, and pairs the result when it is one
or two packs. Each robot waits a random extra delay, so robots booted
together do not all test at once (a pack connected to one robot's test is
out of reach of the others). A run that could not reach every pack and
found fewer than two is retried later and adds what it finds. It gives up
after :data:`_AUTO_MAX_RUNS` measured runs per server start, and never runs
after the operator forgot the packs (``auto_find`` in the pairing file).

When no pack follows the load, the result marks the packs that are clearly
closest to the robot as ``suggested``
(:func:`~almond_axol.robot.battery_packs.suggest_by_signal`). Automatic
pairing never pairs them: the operator confirms them in the panel.

Like the Jelly link, the BLE work runs on its own asyncio loop in a daemon
thread so bleak's D-Bus traffic never touches uvicorn's loop. BLE is not a
CAN bus: operations do not borrow it, so the link keeps reading while
teleop or data collection runs.
"""

from __future__ import annotations

import asyncio
import logging
import random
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
    RuntimeEstimator,
    combine,
    pack_status_dict,
    run_load_test,
    scan_devices,
    suggest_by_signal,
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

# Automatic pairing (see the module docstring).
_AUTO_START_DELAY_S = 90.0
_AUTO_JITTER_S = 90.0
_AUTO_CHECK_S = 30.0
_AUTO_RETRY_S = 600.0
_AUTO_MAX_RUNS = 3

FIND_IDLE = "idle"
FIND_SCANNING = "scanning"
FIND_CONNECTING = "connecting"
FIND_MEASURING = "measuring"
FIND_DONE = "done"
FIND_ERROR = "error"
_FIND_ACTIVE = {FIND_SCANNING, FIND_CONNECTING, FIND_MEASURING}
_STOPPED_BY_OPERATION = "An operation started, so the test stopped."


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
    # Set when the pack is forgotten. The poll loop works through a snapshot
    # of the packs, so it can still reach a forgotten pack: it must not
    # reconnect it, or the pack is held with nothing to read or release it
    # and stops advertising (a new find no longer sees it).
    removed: bool = False


class BatteryLink:
    """Owns the BLE connections to the paired packs and the find-packs test."""

    def __init__(
        self,
        *,
        pairing_path: str | Path | None = None,
        busy: Callable[[], bool] | None = None,
        jelly_present: Callable[[], bool] | None = None,
        start: bool = True,
    ) -> None:
        self._pairing_path = pairing_path
        self._busy = busy or (lambda: False)
        # None disables automatic pairing (tests, and hosts without Jelly).
        self._jelly_present = jelly_present
        # The last automatic run could not reach every pack and found fewer
        # than two: a later run may find the rest.
        self._auto_incomplete = False
        self._lock = threading.Lock()
        self._pairing = PackPairing.load(pairing_path)
        self._packs: dict[str, _PackState] = {
            p.address: _PackState(p) for p in self._pairing.packs
        }
        self._unavailable: str | None = None
        self._find: dict[str, Any] = {"state": FIND_IDLE}
        self._find_task: asyncio.Task[Any] | None = None
        self._runtime = RuntimeEstimator()
        # Polling pauses while the find test owns the radio.
        self._paused = False
        # The loop thread starts with start(): at construction by default, or
        # from the app's startup (start=False), so an app that is built but
        # never served (tests) leaves no thread behind.
        self._start_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._poll_task: Any = None
        self._auto_task: Any = None
        self._stopped = False
        if start:
            self.start()

    def start(self) -> asyncio.AbstractEventLoop:
        """Start the loop thread, polling and automatic pairing (idempotent)."""
        with self._start_lock:
            if self._stopped:
                raise RuntimeError("The battery link has shut down.")
            if self._loop is not None:
                return self._loop
            loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=loop.run_forever, name="axol-battery-link", daemon=True
            )
            self._thread.start()
            self._poll_task = asyncio.run_coroutine_threadsafe(self._poll_loop(), loop)
            self._auto_task = (
                asyncio.run_coroutine_threadsafe(self._auto_loop(), loop)
                if self._jelly_present is not None
                else None
            )
            self._loop = loop
            return loop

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
            auto_find = self._pairing.auto_find
            all_live = bool(packs) and len(live) == len(packs)
            combined = combine(live)
            if combined is not None:
                draw = self._runtime.average_draw if all_live else None
                hours = (
                    self._runtime.hours_left(combined["remainingAh"])
                    if all_live and not combined["charging"]
                    else None
                )
                combined["averageDraw"] = None if draw is None else round(draw, 2)
                combined["averageSeconds"] = (
                    None if draw is None else round(self._runtime.span_s)
                )
                combined["hoursLeft"] = None if hours is None else round(hours, 1)
        return {
            "available": unavailable is None,
            "unavailableReason": unavailable,
            "paired": bool(packs),
            "packs": packs,
            # Only packs read in the last few seconds; the panel shows the
            # combined battery only when every paired pack is live.
            "combined": combined,
            "allLive": all_live,
            "find": find,
            "autoFind": auto_find,
        }

    def scan(self) -> dict[str, Any]:
        """Every LiTime pack in range, with the paired ones marked."""
        future = asyncio.run_coroutine_threadsafe(self._scan(), self.start())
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
        asyncio.run_coroutine_threadsafe(self._start_find_task(), self.start()).result(
            5.0
        )
        return self.status()

    def cancel_find(self) -> dict[str, Any]:
        task = self._find_task
        if task is not None and not task.done() and self._loop is not None:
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
        asyncio.run_coroutine_threadsafe(
            self._set_pairing(entries, auto_find=True), self.start()
        ).result(30.0)
        return self.status()

    def unpair(self, address: str | None = None) -> dict[str, Any]:
        """Forget one pack, or every pack when ``address`` is None.

        Forgetting every pack also stops automatic pairing until the operator
        finds or pairs packs again.
        """
        keep: list[PairedPack] = []
        auto_find: bool | None = False
        if address is not None:
            auto_find = None
            target = normalize_address(address)
            with self._lock:
                keep = [
                    s.pack for s in self._packs.values() if s.pack.address != target
                ]
        asyncio.run_coroutine_threadsafe(
            self._set_pairing(keep, auto_find=auto_find), self.start()
        ).result(30.0)
        return self.status()

    def shutdown(self) -> None:
        with self._start_lock:
            self._stopped = True
            loop = self._loop
        if loop is None:
            return

        async def stop() -> None:
            self._poll_task.cancel()
            if self._auto_task is not None:
                self._auto_task.cancel()
            task = self._find_task
            if task is not None:
                task.cancel()
            for state in list(self._packs.values()):
                await self._drop(state)

        try:
            asyncio.run_coroutine_threadsafe(stop(), loop).result(15.0)
        except Exception as exc:  # noqa: BLE001 - shutting down regardless
            _logger.debug("battery link shutdown: %s", exc)
        finally:
            loop.call_soon_threadsafe(loop.stop)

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
        loop = asyncio.get_running_loop()
        while True:
            start = loop.time()
            if not self._paused:
                cycle_start = time.monotonic()
                states = list(self._packs.values())
                for state in states:
                    if self._paused:
                        break
                    await self._poll_one(state)
                self._sample_runtime(states, cycle_start)
            await asyncio.sleep(max(0.2, _POLL_INTERVAL_S - (loop.time() - start)))

    def _sample_runtime(self, states: list[_PackState], cycle_start: float) -> None:
        """Feed the run-time estimate when every paired pack answered this cycle."""
        if self._paused or not states:
            return
        with self._lock:
            if [id(s) for s in states] != [id(s) for s in self._packs.values()]:
                return  # the pairing changed mid-cycle
            statuses = [
                s.status
                for s in states
                if s.status is not None
                and s.read_at is not None
                and s.read_at >= cycle_start
            ]
            if len(statuses) == len(states):
                self._runtime.add(statuses, time.monotonic())

    async def _poll_one(self, state: _PackState) -> None:
        if state.removed:
            return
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
        if state.removed:
            # Forgotten while connecting: let the pack go.
            await client.disconnect()
            with self._lock:
                state.connecting = False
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

    async def _set_pairing(
        self,
        entries: list[PairedPack],
        *,
        auto_find: bool | None = None,
        find_fields: dict[str, Any] | None = None,
    ) -> None:
        """Replace the paired packs; ``auto_find`` None keeps the current switch.

        ``find_fields`` update the find-test status under the same lock, so
        no status shows the new packs without them.
        """
        wanted = {p.address: p for p in entries}
        for address, state in list(self._packs.items()):
            if address not in wanted:
                state.removed = True
                await self._drop(state)
                with self._lock:
                    del self._packs[address]
        with self._lock:
            for address, pack in wanted.items():
                if address in self._packs:
                    self._packs[address].pack = pack
                else:
                    self._packs[address] = _PackState(pack)
            self._runtime.reset()
            self._pairing = PackPairing(
                packs=list(wanted.values()),
                auto_find=self._pairing.auto_find if auto_find is None else auto_find,
            )
            if find_fields:
                self._find.update(find_fields)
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

    # -- automatic pairing ---------------------------------------------------------

    def _auto_wanted(self) -> bool:
        """Whether an automatic run should start now."""
        with self._lock:
            if not self._pairing.auto_find or self._unavailable is not None:
                return False
            if self._find.get("state") in _FIND_ACTIVE:
                return False
            paired = len(self._packs)
        if paired >= MAX_PACKS or (paired == 1 and not self._auto_incomplete):
            return False
        try:
            if self._jelly_present is None or not self._jelly_present():
                return False
        except Exception:  # noqa: BLE001 - presence unknown: wait
            return False
        return not self._busy()

    async def _auto_loop(self) -> None:
        await asyncio.sleep(_AUTO_START_DELAY_S + random.uniform(0, _AUTO_JITTER_S))
        runs = 0
        while runs < _AUTO_MAX_RUNS:
            if not self._auto_wanted():
                await asyncio.sleep(_AUTO_CHECK_S)
                continue
            _logger.info("Jelly battery packs: none paired; looking for them")
            with self._lock:
                self._find = {
                    "state": FIND_SCANNING,
                    "progress": 0.0,
                    "startedAt": time.time(),
                    "auto": True,
                }
            task = asyncio.ensure_future(self._find_packs())
            self._find_task = task
            try:
                await task
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
                # The operator stopped this run from the panel.
            with self._lock:
                find = dict(self._find)
            stopped_by_operation = find.get("error") == _STOPPED_BY_OPERATION
            if find.get("state") == FIND_DONE:
                runs += 1
                await self._auto_pair(find)
            elif not stopped_by_operation and find.get("state") == FIND_ERROR:
                runs += 1
            if stopped_by_operation:
                await asyncio.sleep(_AUTO_CHECK_S)
            else:
                await asyncio.sleep(_AUTO_RETRY_S + random.uniform(0, _AUTO_JITTER_S))

    async def _auto_pair(self, find: dict[str, Any]) -> None:
        """Pair what an automatic run found, when the result is believable."""
        matched = [r for r in find.get("results", []) if r.get("matched")]
        with self._lock:
            current = list(self._pairing.packs)
        known = {p.address for p in current}
        union = current + [
            PairedPack(r["address"], r.get("name"))
            for r in matched
            if r["address"] not in known
        ]
        if matched and len(matched) <= MAX_PACKS and len(union) <= MAX_PACKS:
            if len(union) > len(current):
                await self._set_pairing(union, find_fields={"autoPaired": True})
                _logger.info(
                    "Jelly battery packs: paired %s",
                    ", ".join(p.label for p in union),
                )
        elif matched:
            _logger.warning(
                "Jelly battery packs: %d packs followed the load; pairing none. "
                "Use Find packs in the control panel.",
                len(matched),
            )
        else:
            suggested = [r for r in find.get("results", []) if r.get("suggested")]
            if suggested:
                _logger.info(
                    "Jelly battery packs: no pack followed the load. Closest to "
                    "Axol: %s. Pair from Find packs in the control panel.",
                    " and ".join(r.get("unit") or r["address"] for r in suggested),
                )
            else:
                _logger.info("Jelly battery packs: no pack followed the load")
        self._auto_incomplete = bool(find.get("skipped")) and len(union) < MAX_PACKS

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
                raise RuntimeError(_STOPPED_BY_OPERATION)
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
                    raise RuntimeError(_STOPPED_BY_OPERATION)
                await asyncio.sleep(0.5)
            result = measure.result()
            for address, reason in result.unreachable.items():
                skipped[address] = reason
            suggested = set(suggest_by_signal(result.responses, rssi))
            results = [
                {
                    "address": r.address,
                    "name": names.get(r.address),
                    "unit": unit_code(names.get(r.address)),
                    "rssi": rssi.get(r.address),
                    "matched": r.matched,
                    "suggested": r.address in suggested,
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
