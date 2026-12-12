"""
axol battery.scan / battery.find / battery.pair / battery.status

Jelly's LiTime battery packs over Bluetooth (see
:mod:`almond_axol.robot.battery_packs`).

    axol battery.scan              # every LiTime pack in range
    axol battery.find              # which packs power this robot (about 50 s)
    axol battery.find --pair       # ... and pair this robot with them
    axol battery.pair C8:47:80:54:54:C3 C8:47:80:54:5B:3B
    axol battery.pair --clear
    axol battery.status            # read the paired packs once

A pack takes one Bluetooth connection at a time. While ``axol serve`` holds
the paired packs, read them from the control panel (or
``GET /api/battery/status``) instead; ``battery.find`` and ``battery.status``
cannot reach them.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``battery.*`` subcommands."""
    scan = subparsers.add_parser(
        "battery.scan", help="List the LiTime battery packs in Bluetooth range."
    )
    scan.add_argument("--seconds", type=float, default=8.0, help="Scan time.")
    scan.set_defaults(func=run_scan)

    find = subparsers.add_parser(
        "battery.find",
        help="Find the battery packs powering this robot (loads the computer, never moves).",
    )
    find.add_argument(
        "--pair", action="store_true", help="Pair this robot with the packs found."
    )
    find.set_defaults(func=run_find)

    pair = subparsers.add_parser(
        "battery.pair", help="Pair this robot with battery packs by MAC address."
    )
    pair.add_argument("addresses", nargs="*", help="Pack MAC addresses.")
    pair.add_argument("--clear", action="store_true", help="Forget every pack.")
    pair.set_defaults(func=run_pair)

    status = subparsers.add_parser(
        "battery.status", help="Read the paired battery packs once."
    )
    status.set_defaults(func=run_status)


def _fail(message: str) -> None:
    sys.stdout.flush()  # keep the table above the message when piped
    print(message, file=sys.stderr)
    raise SystemExit(1)


def run_scan(args: argparse.Namespace) -> None:
    from ..robot.battery_packs import BluetoothUnavailable, PackPairing, scan

    paired = set(PackPairing.load().addresses)
    try:
        packs = asyncio.run(scan(args.seconds))
    except BluetoothUnavailable as exc:
        _fail(str(exc))
    if not packs and not paired:
        print("No LiTime battery packs in range.")
        return
    print(f"{'Pack':<24} {'MAC address':<18} {'Signal':>7}  ")
    for pack in packs:
        signal = f"{pack.rssi} dBm" if pack.rssi is not None else "?"
        mark = "paired" if pack.address in paired else ""
        print(
            f"{pack.name or '(no name yet)':<24} {pack.address:<18} {signal:>7}  {mark}"
        )
    missing = paired - {p.address for p in packs}
    for address in sorted(missing):
        print(f"{'(paired, not heard)':<24} {address:<18} {'':>7}  paired")
    if missing:
        print(
            "\nA pack connected to another device (the control panel, the LiTime "
            "app) does not show up in a scan."
        )


async def _find() -> Any:
    from ..robot.battery_packs import PackClient, run_load_test, scan_devices

    print("Scanning for battery packs...")
    found = await scan_devices(8.0)
    if not found:
        return None, {}, {}, {}
    clients: dict[str, PackClient] = {}
    skipped: dict[str, str] = {}
    rssi = {advert.address: advert.rssi for advert, _ in found}
    for advert, device in found:
        client = PackClient(advert.address, advert.name)
        print(f"Connecting to {client.label}...")
        try:
            await client.connect(device=device)
        except Exception as exc:  # noqa: BLE001 - reported below
            skipped[advert.address] = str(exc) or type(exc).__name__
            continue
        clients[advert.address] = client
    try:
        if not clients:
            return None, {}, skipped, rssi
        print("Switching the computer's load on and off for about 40 s. Nothing moves.")

        def progress(fraction: float) -> None:
            print(f"\r  {round(100 * fraction):3d}%", end="", flush=True)

        result = await run_load_test(clients, progress=progress)
        print()
        return result, {a: c.name for a, c in clients.items()}, skipped, rssi
    finally:
        for client in clients.values():
            await client.disconnect()


def run_find(args: argparse.Namespace) -> None:
    from ..robot.battery_packs import (
        MAX_PACKS,
        BluetoothUnavailable,
        PackPairing,
        PairedPack,
        suggest_by_signal,
    )

    try:
        result, names, skipped, rssi = asyncio.run(_find())
    except BluetoothUnavailable as exc:
        _fail(str(exc))
    for address, reason in skipped.items():
        print(f"Could not read {address}: {reason}")
    if result is None:
        _fail(
            "No battery packs to test. Check that Jelly is switched on, and that "
            "no phone or other computer is connected to its packs."
        )
    suggested = suggest_by_signal(result.responses, rssi)
    print(f"\n{'Pack':<24} {'Signal':>8} {'Draw':>8} {'Follows load':>13}  Result")
    for r in result.responses:
        label = names.get(r.address) or r.address
        level = rssi.get(r.address)
        signal = f"{level} dBm" if level is not None else "-"
        if r.matched:
            verdict = "this robot"
        elif r.address in suggested:
            verdict = "probably this robot"
        else:
            verdict = "-"
        print(
            f"{label:<24} {signal:>8} {-r.mean_current:>6.2f} A "
            f"{r.step:>+10.2f} A  {verdict}"
        )
    matched = result.matched
    if not matched and suggested:
        _fail(
            "\nNo pack followed this robot's load. The packs marked 'probably "
            "this robot' are closest to Axol. To pair them, run:\n"
            f"  axol battery.pair {' '.join(suggested)}"
        )
    if not matched:
        _fail(
            "\nNo pack followed this robot's load. Stop anything running on the "
            "robot, unplug the charger, and try again."
        )
    if len(matched) > MAX_PACKS:
        _fail(
            f"\n{len(matched)} packs followed the load, but a robot has one or two. "
            "Stop anything running on the other robots nearby, then try again."
        )
    if args.pair:
        PackPairing(
            [PairedPack(r.address, names.get(r.address)) for r in matched]
        ).save()
        print(
            f"Paired with {', '.join(names.get(r.address) or r.address for r in matched)}."
        )
    else:
        print("\nRun again with --pair to pair this robot with these packs.")


def run_pair(args: argparse.Namespace) -> None:
    from ..robot.battery_packs import PackPairing, PairedPack
    from ..robot.litime import normalize_address

    if args.clear:
        PackPairing(auto_find=False).save()
        print(
            "Forgot every battery pack. The control panel won't look for packs "
            "again until you run `axol battery.find --pair`."
        )
        return
    if not args.addresses:
        pairing = PackPairing.load()
        if not pairing.packs:
            print("No battery packs paired. Run `axol battery.find --pair`.")
        for pack in pairing.packs:
            print(f"{pack.label:<24} {pack.address}")
        return
    try:
        packs = [PairedPack(normalize_address(a)) for a in args.addresses]
    except ValueError as exc:
        _fail(str(exc))
    PackPairing(packs).save()
    print(f"Paired with {', '.join(p.address for p in packs)}.")


def run_status(args: argparse.Namespace) -> None:
    from ..robot.battery_packs import BluetoothUnavailable, PackPairing, read_pack

    pairing = PackPairing.load()
    if not pairing.packs:
        _fail("No battery packs paired. Run `axol battery.find --pair`.")

    async def read_all() -> list[tuple[Any, Any]]:
        out = []
        for pack in pairing.packs:
            try:
                out.append((pack, await read_pack(pack.address, pack.name)))
            except BluetoothUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001 - reported per pack
                out.append((pack, exc))
        return out

    try:
        readings = asyncio.run(read_all())
    except BluetoothUnavailable as exc:
        _fail(str(exc))
    for pack, reading in readings:
        if isinstance(reading, Exception):
            print(
                f"{pack.label}: not reachable ({reading}). If the control panel is "
                "running, it holds the connection: read the pack there."
            )
            continue
        s = reading
        print(
            f"{pack.label}: {s.soc}% ({s.remaining_ah:.1f} of {s.full_capacity_ah:.1f} Ah), "
            f"{s.voltage:.2f} V, {s.current:+.2f} A, {s.cell_temperature} °C, "
            f"{s.cycles} cycles, health {s.soh}%"
            + (f", protection: {', '.join(s.protections)}" if s.protections else "")
        )
