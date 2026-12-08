"""
rom.disable

Release the item gripped by ``rom.enable`` and power the robot down.

``rom.enable`` finishes (or is Ctrl-C'd) with the arms at home, the grippers
still clamped on the item, and every motor left enabled. This script attaches
to that already-enabled robot, opens each gripper one at a time (right first,
then left) so an operator can catch the item, and finally disables all motors.

Each bus is probed first (read-only status reads), and only the motors that
answer are brought up, so a partial bench arm or an arm without a gripper
releases cleanly. Only grippers on the bus are opened. The motors are
disabled only once every one of them is open: if a gripper fails to open, or
the run is stopped part-way, the motors stay enabled so no gripper still
holding an item drops it, and the run exits with an error.

It deliberately does NOT bring the realtime core up or call ``Axol.enable()``:
that would recalibrate the grippers (forcing them open and dropping the item)
and reset the arm motors. Instead it only opens the maintenance CAN proxies and
talks to the gripper motors directly in raw motor radians, leaving the arms
holding the last command the core left them with. The arms never move here.

Run (right after rom.enable, while the motors are still enabled):
    uv run -m almond_axol.diagnostics.rom.disable
    uv run -m almond_axol.diagnostics.rom.disable --no-left
"""

import argparse
import asyncio
import math
import sys
import time

from ...constants import (
    CAN_LEFT,
    CAN_MANTIS_LEFT,
    CAN_MANTIS_RIGHT,
    CAN_RIGHT,
    Joint,
)
from ...motor import ControlMode
from ...robot.axol import AxolArm, AxolHardware
from .enable import probe_bus_joints

# Marker prefix a --web-prompts step prints before blocking on stdin, matching
# rom.enable; the dashboard turns it into a Continue button.
PROMPT_MARKER = "[prompt]"

RATE_HZ = 100.0  # Hz
OPEN_SPEED = 0.2 * 2 * math.pi  # rad/s — gradual, so the operator can catch the item
OPEN_MAX_SPEED = 10.0  # rad/s — POSITION_FORCE velocity cap (smoothstep paces it)
OPEN_TORQUE = 2.0  # Nm — POSITION_FORCE output cap while opening


async def open_gripper(arm: AxolArm, side: str) -> None:
    """Open one gripper to its open hard-stop, gradually, in raw motor frame.

    The robot is assumed already enabled (by ``rom.enable``), so the gripper is
    still holding its grasp in POSITION_FORCE mode. We re-assert ``enable`` on
    just this motor — which only clears errors and reads the motor's
    position/torque limits so scaling is correct, sending no motion — then
    smoothstep the position-force setpoint from the current shaft position to
    the open stop. The stop comes from the end-stop calibration ``rom.enable``
    persisted (which side of the closed stop it lies on differs between the
    mirrored grippers), validated against the current shaft position; the
    torque cap keeps the jaw gentle against it.
    """
    motor = arm.motors[Joint.GRIPPER]
    await motor.enable()
    await motor.set_control_mode(ControlMode.POSITION_FORCE)
    await arm._restore_gripper_calibration()

    start = await motor.get_position()  # raw motor rad
    target = arm._gripper_open

    duration = max(abs(target - start) / OPEN_SPEED, 0.1)  # seconds
    dt = 1.0 / RATE_HZ  # seconds
    t0 = time.monotonic()
    print(f"Opening {side} gripper ...")
    while True:
        alpha = min((time.monotonic() - t0) / duration, 1.0)
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        pos = start + (target - start) * smooth
        await motor.set_position_force(pos, OPEN_MAX_SPEED, OPEN_TORQUE)
        if alpha >= 1.0:
            break
        await asyncio.sleep(dt)
    print(f"  {side} gripper open.")


async def run(
    no_left: bool,
    no_right: bool,
    web_prompts: bool = False,
    left_channel: str = CAN_LEFT,
    right_channel: str = CAN_RIGHT,
) -> None:
    """Open each gripper sequentially, then disable every motor.

    Raises:
        SystemExit: A gripper failed to open (the motors are left enabled),
            or an arm has no motor answering on its bus.
    """
    # Bring up only the motors on each bus (see the module docstring), the
    # same probe rom.enable runs.
    arm_joints: dict[str, set[Joint] | None] = {"left": None, "right": None}
    for side, channel, skip in (
        ("left", left_channel, no_left),
        ("right", right_channel, no_right),
    ):
        if skip:
            continue
        on_bus = await probe_bus_joints(channel, set(Joint))
        if not on_bus:
            raise SystemExit(
                f"No motor answers on {channel} for the {side} arm. Check power "
                f"and the CAN cable, or pass --no-{side}."
            )
        arm_joints[side] = on_bus

    axol = AxolHardware(
        left_channel=None if no_left else left_channel,
        right_channel=None if no_right else right_channel,
        left_joints=arm_joints["left"],
        right_joints=arm_joints["right"],
    )

    # The motors are already enabled and holding (rom.enable detached its
    # realtime core with them up); only open the maintenance proxies so we can
    # command them. Do NOT call enable().
    await axol.connect()

    released = False
    failed: list[str] = []
    try:
        targets: list[tuple[str, AxolArm]] = [
            (side, arm)
            for side, arm in (("RIGHT", axol.right), ("LEFT", axol.left))
            if arm is not None and Joint.GRIPPER in arm.motors
        ]
        if not targets:
            print("No gripper on the bus, so there is nothing to release.")

        for side, arm in targets:
            instruction = f"Get ready to catch the item, then open the {side} gripper."
            if web_prompts:
                # The dashboard turns this marker into a Continue button and
                # writes a line to our stdin when the operator clicks.
                print(f"{PROMPT_MARKER} {instruction}", flush=True)
                await asyncio.to_thread(sys.stdin.readline)
            else:
                await asyncio.to_thread(
                    input, f"{instruction} Press Enter to continue ..."
                )
            try:
                await open_gripper(arm, side)
            except Exception as exc:  # noqa: BLE001 - keep the other grips safe
                print(f"  {side} gripper did not open: {exc}")
                failed.append(side.lower())

        if targets and not failed:
            print("\nGrippers open — item released.")
        released = not failed
    finally:
        if released:
            print("Disabling motors ...")
            await axol.disable()
            print("Motors disabled.")
        else:
            # Torque-off would drop anything a gripper still holds.
            await axol.disconnect()
            print("Motors left enabled, so no gripper drops its item.")

    if failed:
        raise SystemExit(
            f"The {' and '.join(failed)} gripper did not open. Check its power "
            "and CAN cable, then run diag.arm-cycle-release again."
        )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-left", action="store_true", help="Skip the left arm.")
    parser.add_argument("--no-right", action="store_true", help="Skip the right arm.")
    parser.add_argument(
        "--target",
        choices=["axol", "mantis"],
        default="axol",
        help="Release the Axol or Mantis grippers (default: %(default)s).",
    )
    parser.add_argument(
        "--left-channel",
        default=None,
        metavar="IFACE",
        help="SocketCAN interface for the left arm, for setups without the "
        "selected hardware's default bus.",
    )
    parser.add_argument(
        "--right-channel",
        default=None,
        metavar="IFACE",
        help="SocketCAN interface for the right arm, for setups without the "
        "selected hardware's default bus.",
    )
    parser.add_argument(
        "--web-prompts",
        action="store_true",
        help="Emit '[prompt] ...' markers and block on stdin for the "
        "gripper-open steps, so the web dashboard can drive them with a "
        "Continue button (set automatically by the dashboard).",
    )


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``diag.arm-cycle-release`` subcommand."""
    p = subparsers.add_parser(
        "diag.arm-cycle-release",
        help="Open the grippers left closed by the arm cycle and power down.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    _add_arguments(p)
    p.set_defaults(func=run_cli)


def run_cli(args: argparse.Namespace) -> None:
    """Run the gripper release routine from parsed arguments."""
    if args.no_left and args.no_right:
        raise SystemExit("Cannot disable both arms.")
    defaults = (
        (CAN_MANTIS_LEFT, CAN_MANTIS_RIGHT)
        if args.target == "mantis"
        else (CAN_LEFT, CAN_RIGHT)
    )
    asyncio.run(
        run(
            no_left=args.no_left,
            no_right=args.no_right,
            web_prompts=args.web_prompts,
            left_channel=args.left_channel or defaults[0],
            right_channel=args.right_channel or defaults[1],
        )
    )


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and run the gripper release routine."""
    parser = argparse.ArgumentParser(
        description="Open the grippers from rom.enable and disable the robot."
    )
    _add_arguments(parser)
    run_cli(parser.parse_args(argv))


if __name__ == "__main__":
    main()
