"""
axol motor.info

Read and print status information from one or all motors on a bus.
Useful for verifying that a motor is reachable at a given CAN ID. A Damiao
motor also prints its hardware ID, made from its factory calibration.
The motor type is inferred automatically from the CAN ID.
If ``--id`` is omitted, every motor on the bus (IDs 1-8) is queried.

Examples:
    axol motor.info --l --id 0x01
    axol motor.info --r --id 0x06
    axol motor.info --l
"""

import argparse
import asyncio
import math

from ...motor.bus import CanBus
from ...motor.motor import make_driver
from . import add_side_and_channel_arguments, resolve_channel


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``motor.info`` subcommand."""
    p = subparsers.add_parser(
        "motor.info",
        help="Read status from a motor to verify it is reachable.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    add_side_and_channel_arguments(p)
    p.add_argument(
        "--id",
        default=None,
        type=lambda x: int(x, 0),
        metavar="ID",
        help="Motor CAN ID (hex or decimal, e.g. 0x01 or 1). "
        "If omitted, all motors on the bus (IDs 1-8) are queried.",
    )
    p.add_argument(
        "--type",
        choices=["myactuator", "damiao"],
        default=None,
        help="Motor driver type (inferred from ID if omitted)",
    )
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> None:
    """Read and print one motor's status."""
    asyncio.run(_run(args))


async def _print_motor(
    bus: CanBus, motor_id: int, channel: str, motor_type_arg: str | None
) -> None:
    """Read and print one motor's status."""
    try:
        motor = make_driver(bus, motor_id, kt=1.0, motor_type=motor_type_arg)
    except ValueError as e:
        print(f"\nmotor-info — {channel}  id={motor_id:#04x}\n")
        print(f"  ERROR: {e}")
        print("  Pass --type myactuator|damiao to query an ID outside the known range.")
        return

    motor_type = type(motor).__name__.removesuffix("Motor").lower()
    print(f"\nmotor-info — {channel}  type={motor_type}  id={motor_id:#04x}\n")

    try:
        position = await motor.get_position()
        velocity = await motor.get_velocity()
        torque = await motor.get_torque()
        temperature = await motor.get_temperature()
        voltage = await motor.get_voltage()
        status = await motor.get_error_code()
        control_mode = await motor.get_control_mode()
        firmware = await motor.get_firmware_version()
        model = await motor.get_model()
    except Exception as e:
        print(f"  ERROR: could not read motor — {e}")
        print("  Check that the motor is powered and the CAN ID is correct.")
        return

    if model is not None:
        print(f"  model       {model}")
    if firmware is not None:
        print(f"  firmware    {firmware}")
    if motor_type == "damiao":
        from ...robot.hardware_ids import read_damiao

        identity = await read_damiao(motor)
        print(f"  hardware ID {identity.get('id') or 'none'}")
        if identity.get("firmware"):
            print(f"  firmware    {identity['firmware']}")
        registers = identity.get("registers", {})
        if registers:
            print(
                "  ID from     "
                + ", ".join(
                    f"{name}={registers.get(name)}"
                    for name in ("rs", "ls", "flux", "k1", "k2")
                )
            )
    print(f"  status      {status.value}")
    if control_mode is not None:
        print(f"  mode        {control_mode.name}")
    else:
        print("  mode        N/A (determined per-command)")
    print(
        f"  position    {position:.4f} rad  ({math.degrees(position):.2f}°)  ({position / (2 * math.pi):.4f} rev)"
    )
    print(f"  velocity    {velocity:.4f} rad/s  ({math.degrees(velocity):.2f}°/s)")
    print(f"  torque      {torque:.4f} Nm")
    print(f"  temperature {temperature:.1f} °C")
    print(f"  voltage     {voltage:.1f} V")


async def _run(args: argparse.Namespace) -> None:
    channel = resolve_channel(args)
    motor_ids = (
        [args.id]
        if args.id is not None
        else ([8] if args.target == "mantis" else list(range(1, 9)))
    )
    async with CanBus(channel) as bus:
        for motor_id in motor_ids:
            await _print_motor(bus, motor_id, channel, args.type)
