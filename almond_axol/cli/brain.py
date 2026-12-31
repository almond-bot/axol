"""
axol brain.status / brain.set / brain.config / brain.update

The Axol Brain's LED strip from the command line, through the
:class:`~almond_axol.robot.brain.Brain` driver.

- ``brain.status`` prints what the strip shows and the board's settings.
- ``brain.set`` shows a state or a color until Ctrl-C. ``axol serve`` leaves
  the strip alone meanwhile.
- ``brain.config`` changes the strip's length, type or brightness. The board
  saves them.
- ``brain.update`` installs a firmware file over CAN, or without one prints
  the running version. The new firmware starts on trial, and the board goes
  back to the old one unless this command confirms it within 15 s.

Usage:
    axol brain.status
    axol brain.set recording
    axol brain.set --color 255 80 0
    axol brain.config --leds 40 --brightness 200
    axol brain.update --firmware firmware.bin
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import can

from ..constants import CAN_HEAD
from ..motor import CanBus
from ..robot.brain import (
    HOST_LIGHTS,
    MAX_LEDS,
    REPEAT_S,
    STRIP_TYPES,
    Brain,
    BrainConfig,
    BrainError,
    BrainStatus,
    Light,
    light_name,
)
from ..robot.brain_firmware import (
    BrainFirmwareUpdater,
    FirmwareUpdateError,
    parse_image,
)
from .lift import interrupt_event


def fmt_status(st: BrainStatus) -> str:
    """One human-readable status line."""
    line = (
        f"lights: {light_name(st.light)} | supply {st.supply_volts:.1f} V, "
        f"strip about {st.strip_amps:.1f} A | firmware {st.firmware_version}"
    )
    if not st.supply_ok:
        return line + " | no 24 V, so the strip is dark"
    if not st.led_rail_ok:
        return line + " | the strip's 5 V is off, check its wiring for a short"
    return line


def fmt_config(cfg: BrainConfig) -> str:
    """The strip settings in one line."""
    return (
        f"strip: {cfg.leds} LEDs, {cfg.strip.upper()}, brightness "
        f"{cfg.brightness} of 255{'' if cfg.saved else ' (defaults)'}"
    )


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``brain.*`` subcommands."""

    def command(name: str, help_text: str, func) -> argparse.ArgumentParser:  # noqa: ANN001
        p = subparsers.add_parser(name, help=help_text)
        p.add_argument(
            "--channel",
            default=CAN_HEAD,
            help="CAN interface of the Axol Brain (default: the head's bus, "
            "%(default)s)",
        )
        p.set_defaults(func=lambda args: _main(func, args))
        return p

    command("brain.status", "Show what the Axol Brain's lights are doing.", _status)

    p = command("brain.set", "Show a state or a color on the lights.", _set)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("state", nargs="?", choices=[light_name(s) for s in HOST_LIGHTS])
    what.add_argument(
        "--color", type=int, nargs=3, metavar=("R", "G", "B"), help="0 to 255 each"
    )

    p = command("brain.config", "Change the LED strip's settings.", _config)
    p.add_argument("--leds", type=int, help=f"Number of LEDs, 1 to {MAX_LEDS}.")
    p.add_argument("--strip", choices=STRIP_TYPES, help="LED type.")
    p.add_argument("--brightness", type=int, help="1 to 255.")

    p = command("brain.update", "Update the Axol Brain's firmware over CAN.", _update)
    p.add_argument(
        "--firmware",
        type=Path,
        default=None,
        metavar="FIRMWARE_BIN",
        help="The Axol Brain firmware file (firmware.bin). Omit it to only "
        "report the installed firmware version.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Reinstall even when the board already runs this build.",
    )


def _main(func, args: argparse.Namespace) -> None:  # noqa: ANN001
    try:
        asyncio.run(func(args))
    except (BrainError, FirmwareUpdateError, ValueError) as exc:
        raise SystemExit(f"ERROR: {str(exc).rstrip('.')}.") from None
    except (can.CanError, RuntimeError, OSError) as exc:
        raise SystemExit(
            f"ERROR: {exc}\nRun `axol can.setup` once to name and bring up the "
            "head's bus, or pass --channel."
        ) from None
    except KeyboardInterrupt:
        pass


async def _status(args: argparse.Namespace) -> None:
    async with Brain(args.channel) as brain:
        print(fmt_status(await brain.request_status()))
        print(fmt_config(await brain.read_config()))


async def _set(args: argparse.Namespace) -> None:
    if args.color is not None and not all(0 <= c <= 255 for c in args.color):
        raise ValueError("each color must be 0 to 255")
    async with Brain(args.channel) as brain:
        await brain.request_status()  # fail here if there is no board
        print("Showing it until Ctrl-C.")
        while True:
            if args.color is not None:
                await brain.set_color(*args.color)
            else:
                await brain.set_light(Light[args.state.upper()])
            await asyncio.sleep(REPEAT_S)


async def _config(args: argparse.Namespace) -> None:
    async with Brain(args.channel) as brain:
        if args.leds is None and args.strip is None and args.brightness is None:
            print(fmt_config(await brain.read_config()))
            return
        cfg = await brain.write_config(
            leds=args.leds, strip=args.strip, brightness=args.brightness
        )
        print(fmt_config(cfg))


async def _update(args: argparse.Namespace) -> None:
    image = None
    if args.firmware is not None:
        try:
            image = parse_image(args.firmware.read_bytes())
        except OSError as exc:
            raise SystemExit(f"ERROR: cannot read {args.firmware}: {exc}") from exc
        print(f"image: {image.describe()}")

    from .can.setup import bring_up_interfaces, iface_up

    if not iface_up(args.channel):
        bring_up_interfaces([args.channel])
    bus = CanBus(args.channel, publishes_stall=False)
    updater = BrainFirmwareUpdater(bus)
    await bus.start()
    try:
        if image is None:
            info = await updater.info()
            if info is None:
                raise BrainError(
                    f"The Axol Brain is not answering on {args.channel}. Check "
                    "that the robot has power and the E-Stop is released"
                )
            print(info.describe())
            return

        next_pct = 0

        def progress(done: int, total: int) -> None:
            nonlocal next_pct
            pct = 100 * done // total
            if pct >= next_pct or done == total:
                print(f"  sent {pct:3d}%", flush=True)
                next_pct = pct + 10

        print(f"Updating the Axol Brain on {args.channel} (Ctrl-C aborts)...")
        with interrupt_event() as interrupted:
            try:
                info = await updater.flash(
                    image,
                    force=args.force,
                    progress=progress,
                    cancelled=interrupted.is_set,
                )
            except asyncio.CancelledError:
                if not interrupted.is_set():
                    raise
                raise SystemExit(
                    "\nInterrupted. The board keeps its current firmware."
                ) from None
        if info is not None:
            print(f"Axol Brain firmware updated to {info.version}.")
    finally:
        await bus.close()
