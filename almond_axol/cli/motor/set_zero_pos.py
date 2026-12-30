"""
axol motor.set-zero-pos

Set the zero position of a single motor, or use ``--guided`` to zero every
arm joint against an end stop. Guided mode first captures an in-range start
reference for all joints at once, then walks each joint to its end stop and
zeros it. The current mechanical position becomes the new zero reference
(persisted to flash).

Most joints are zeroed at one specific end stop (the closer one). WRIST_2 and
WRIST_3 accept EITHER end stop — their stops are not laser-aligned, so per
unit one may be better placed than the other; move to whichever you trust and
the runtime detects the side automatically from the encoder reading.

Note: each motor's encoder zero is calibrated at one of the joint's
mechanical END STOPS, not at the robot's rest position. ``AxolArm`` adds a
per-joint offset so the public API stays in joint frame (``0`` = rest).

MyActuator motors that need Change Motor Direction get it turned on before
they are zeroed, because turning it on moves the zero.

``--head`` zeroes the motorized head instead: pan at its left end stop and
tilt at its lower one. Use ``--guided`` the first time, because it also finds
out which way each motor turns.

Examples:
    axol motor.set-zero-pos --l --id 0x01
    axol motor.set-zero-pos --r --id 0x06
    axol motor.set-zero-pos --l --guided
    axol motor.set-zero-pos --l --guided --joints wrist_2,wrist_3
    axol motor.set-zero-pos --head --guided
"""

import argparse
import asyncio
import math
import sys
from typing import Any

from ...constants import ARM_JOINTS, CAN_LEFT, CAN_RIGHT, Joint
from ...motor.bus import CanBus
from ...motor.damiao import DamiaoMotor
from ...motor.errors import MotorError
from ...motor.motor import Motor, make_driver
from ...robot import joint_zero
from ...robot.axol import EITHER_STOP_JOINTS, closer_end_stop
from ...robot.safety import SafetyBoard, SafetyError, resolve_safety_channel
from .. import web_prompt
from . import add_side_and_channel_arguments, resolve_channel

# Marker prefix a --web-prompts step prints before blocking on stdin (same
# convention as the ROM diagnostics); the dashboard shows a Continue button.
PROMPT_MARKER = "[prompt]"
# Appended to a prompt to name its web button: "[prompt] text [button: Label]".
BUTTON_MARKER = "[button:"


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``motor.set-zero-pos`` subcommand."""
    p = subparsers.add_parser(
        "motor.set-zero-pos",
        help="Set the zero position of a motor to its current position.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    # Mantis grippers self-calibrate against their hard stops when enabled and
    # have no operator-set joint zero.
    add_side_and_channel_arguments(p, supports_mantis=False, channel_replaces_side=True)
    p.add_argument(
        "--id",
        type=lambda x: int(x, 0),
        default=None,
        metavar="ID",
        help="CAN ID (hex or decimal).  Required unless --guided.",
    )
    p.add_argument(
        "--type",
        choices=["myactuator", "damiao"],
        default=None,
        help="Motor driver type (inferred from ID if omitted)",
    )
    p.add_argument(
        "--guided",
        action="store_true",
        help="Walk the joints, zeroing each at an end stop "
        "(wrist_2/wrist_3 accept either side).",
    )
    p.add_argument(
        "--joints",
        default=None,
        help="Comma-separated subset of arm joints to walk in --guided mode "
        "(e.g. wrist_2,wrist_3). Default: all seven. One of: "
        f"{', '.join(j.value for j in ARM_JOINTS)}. With --head: pan, tilt.",
    )
    p.add_argument(
        "--head",
        action="store_true",
        help="Zero the motorized head instead of an arm.",
    )
    p.add_argument(
        "--web-prompts",
        action="store_true",
        help="Emit '[prompt] ...' markers and block on stdin for the guided "
        "steps, so the web dashboard can drive them with a Continue button "
        "(set automatically by the dashboard).",
    )
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> None:
    """Set a motor's zero position (single ``--id`` or ``--guided`` mode)."""
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        print("\nstopped.")
        sys.exit(130)


async def _run(args: argparse.Namespace) -> None:
    if getattr(args, "head", False):
        from . import head_zero

        if args.guided:
            await head_zero.run_guided(args)
        elif args.id is None:
            raise SystemExit("error: --id is required (or use --guided).")
        else:
            await head_zero.run_single(args)
        return
    if args.guided:
        if args.id is not None:
            print("note: --id is ignored in --guided mode.")
        await _run_guided(args)
        return

    if args.joints is not None:
        raise SystemExit("error: --joints only applies to --guided mode.")
    if args.id is None:
        raise SystemExit("error: --id is required (or use --guided).")
    await _run_single(args)


def _parse_arm_joints(spec: str | None) -> list[Joint]:
    """Parse a ``--joints`` spec into an ordered subset of :data:`ARM_JOINTS`.

    ``None`` or empty selects all seven arm joints. Names match the joint enum
    values (e.g. ``shoulder_1``, ``elbow``). The gripper has no zero to set
    (it self-calibrates against its hard stops at enable time), so it is not
    a valid choice here.
    """
    if not spec:
        return list(ARM_JOINTS)
    by_value = {j.value: j for j in ARM_JOINTS}
    selected: set[Joint] = set()
    for raw in spec.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name == Joint.GRIPPER.value:
            raise SystemExit(
                "The gripper has no zero to set — it self-calibrates against "
                "its hard stops when enabled."
            )
        if name not in by_value:
            valid = ", ".join(by_value)
            raise SystemExit(f"Unknown joint '{name}'. Valid joints: {valid}")
        selected.add(by_value[name])
    return [j for j in ARM_JOINTS if j in selected] or list(ARM_JOINTS)


def _arm_side(args: argparse.Namespace, channel: str) -> str | None:
    """The arm a single-motor zero is on, or ``None`` for a motor outside an
    arm (a test stand on another bus)."""
    if getattr(args, "l", False) or channel == CAN_LEFT:
        return "left"
    if getattr(args, "r", False) or channel == CAN_RIGHT:
        return "right"
    return None


def _joint_for_id(motor_id: int) -> Joint | None:
    """The joint an arm's CAN ID drives (``0x01`` is shoulder_1, ``0x08`` the gripper)."""
    joints = list(Joint)
    return joints[motor_id - 1] if 1 <= motor_id <= len(joints) else None


def _record(side: str | None, joints: dict[str, dict], method: str) -> None:
    """Add this zeroing to the robot's joint zeroing record."""
    if side is None or not joints:
        return
    event = joint_zero.record_quietly(side, joints, method)
    if event is not None:
        print(f"\n  {joint_zero.summary_line(event)}")


async def _run_single(args: argparse.Namespace) -> None:
    channel = resolve_channel(args)
    print(f"\nset-zero-pos — {channel}  id={args.id:#04x}")

    async with CanBus(channel) as bus:
        motor = make_driver(bus, args.id, kt=1.0, motor_type=args.type)

        before = await motor.get_position()
        print(f"  before: {before:+.4f} rad")

        await motor.set_zero_position()

        after = await motor.get_position()
        print(f"  after:  {after:+.4f} rad")
        print("  done")

        joint = _joint_for_id(args.id)
        if joint is not None:
            _record(
                _arm_side(args, channel),
                {
                    joint.value: {
                        "motor_id": args.id,
                        "end_stop_deg": None,
                        "reading_before_rad": round(before, 6),
                    }
                },
                joint_zero.METHOD_SINGLE,
            )

        if isinstance(motor, DamiaoMotor):
            print("\n  ⚠  Damiao motor — power-cycle required to apply.")


# ---------------------------------------------------------------------------
# Guided mode
# ---------------------------------------------------------------------------

# Motion tolerances used to validate each end-stop press (rad).
_MIN_MOTION_RAD = math.radians(3.0)
_MAGNITUDE_WARN_RAD = math.radians(20.0)


def _prompt(instruction: str, web_prompts: bool, button: str | None = None) -> bool:
    """Block until the operator confirms a hands-on step.

    ``--web-prompts``: emit a ``[prompt]`` marker the dashboard turns into a
    button (Continue, or ``button`` when given), then block until it writes a
    line to our stdin. Otherwise an ordinary tty Enter prompt. Returns
    ``False`` on EOF, and on Ctrl-C at a tty prompt (skip this step). The
    panel's Stop (SIGINT during a web prompt) raises ``KeyboardInterrupt``
    instead, so the run ends rather than moving on to the next step.
    """
    if web_prompts:
        label = f" {BUTTON_MARKER} {button}]" if button else ""
        if web_prompt.ask(f"{PROMPT_MARKER} {instruction}{label}") == "":
            print("\n    skipped.")
            return False
        return True
    try:
        if button:
            action = button[0].lower() + button[1:]
            input(f"  {instruction}\n  Press Enter to {action}, or Ctrl-C to skip: ")
        else:
            input(f"  {instruction} — press Enter: ")
        return True
    except (EOFError, KeyboardInterrupt):
        print("\n    skipped.")
        return False


def _fmt(rad: float) -> str:
    """Format an angle as ``+1.5708 rad (+90.0°)``."""
    return f"{rad:+.4f} rad ({math.degrees(rad):+.1f}°)"


async def _calibrate_joint_either_stop(
    motor: Motor,
    joint: Joint,
    p_start: float,
    magnitude_rad: float,
    web_prompts: bool,
) -> dict | None:
    """Zero one joint at whichever of its two end stops the operator chose.

    For :data:`EITHER_STOP_JOINTS` (symmetric limits ±``magnitude_rad``):
    the operator moves from the in-range start reference ``p_start`` to
    either stop; the direction of travel identifies which one, and the
    runtime later re-detects the side from the encoder reading, so no side
    needs to be recorded. Returns what the zeroing record keeps on success,
    ``None`` when skipped.
    """
    mag_deg = math.degrees(magnitude_rad)
    print(f"\n— {joint.name}  →  EITHER end stop (±{mag_deg:.1f}°) —")
    print(f"     start: {_fmt(p_start)}")

    while True:
        if not _prompt(
            f"{joint.name}: move to EITHER end stop (+{mag_deg:.1f}° or "
            f"-{mag_deg:.1f}° — whichever is better placed)",
            web_prompts,
        ):
            return None
        p_end = await motor.get_position()
        print(f"     end:   {_fmt(p_end)}")

        delta = p_end - p_start
        print(f"     moved: {_fmt(delta)}")

        if abs(delta) < _MIN_MOTION_RAD:
            print("    ✗ no motion — retry.")
            continue

        mag_diff = abs(abs(delta) - magnitude_rad)
        if mag_diff > _MAGNITUDE_WARN_RAD:
            print(
                f"    ⚠  moved {math.degrees(abs(delta)):.1f}°, expected"
                f" ~{mag_deg:.1f}° — make sure you're against the stop."
            )

        chosen_deg = math.copysign(mag_deg, delta)
        await motor.set_zero_position()
        print(
            f"    ✓ zeroed at the {chosen_deg:+.1f}° end stop at {_fmt(p_end)} "
            f"(side is auto-detected at runtime)."
        )
        return {
            "motor_id": getattr(motor, "motor_id", None),
            "end_stop_deg": round(chosen_deg, 2),
            "reading_before_rad": round(p_end, 6),
        }


async def _calibrate_joint(
    motor: Motor,
    joint: Joint,
    p_start: float,
    target_rad: float,
    expected_sign: int,
    web_prompts: bool,
) -> dict | None:
    """Zero one joint at its closer end stop, measured from ``p_start``.

    Returns what the zeroing record keeps on success, ``None`` when skipped.
    """
    target_deg = math.degrees(target_rad)
    direction = "−" if expected_sign < 0 else "+"
    print(f"\n— {joint.name}  →  end stop {target_deg:+.1f}° ({direction} motion) —")
    print(f"     start: {_fmt(p_start)}")

    # Prompts are self-contained (they name the joint) since the dashboard
    # shows them on a Continue button without the surrounding log context.
    instruction = f"{joint.name}: move to the END STOP at {target_deg:+.1f}°"
    while True:
        if not _prompt(instruction, web_prompts):
            return None
        p_end = await motor.get_position()
        print(f"     end:   {_fmt(p_end)}")

        delta = p_end - p_start
        print(f"     moved: {_fmt(delta)}")

        if abs(delta) < _MIN_MOTION_RAD:
            print("    ✗ no motion — retry.")
            continue

        if (1 if delta > 0 else -1) != expected_sign:
            # Either the joint went to the other end stop or its motor turns
            # the wrong way, and the reading can't tell which. Only ever zero
            # on a move in the expected direction, so a reversed motor is
            # never zeroed at the wrong stop.
            print(f"    ✗ moved the wrong way (expected {direction} motion).")
            instruction = (
                f"{joint.name} moved the wrong way. Move it to the END STOP at "
                f"{target_deg:+.1f}°. If it is already there, its motor turns "
                "the wrong way, so skip this joint and contact Almond support"
            )
            continue

        mag_diff = abs(abs(delta) - abs(target_rad))
        if mag_diff > _MAGNITUDE_WARN_RAD:
            print(
                f"    ⚠  moved {math.degrees(abs(delta)):.1f}°, expected"
                f" ~{abs(target_deg):.1f}° — make sure you're against the stop."
            )

        # Right direction → zero immediately, no extra confirmation.
        await motor.set_zero_position()
        print(f"    ✓ zeroed at {_fmt(p_end)}.")
        return {
            "motor_id": getattr(motor, "motor_id", None),
            "end_stop_deg": round(target_deg, 2),
            "reading_before_rad": round(p_end, 6),
        }


async def _run_guided(args: argparse.Namespace) -> None:
    if not (args.l or args.r):
        raise SystemExit("error: --guided zeroes a whole arm. Pick it with --l or --r.")
    is_left = args.l
    channel = resolve_channel(args)
    side = "LEFT" if is_left else "RIGHT"
    joints = _parse_arm_joints(args.joints)
    joints_desc = (
        "all joints"
        if len(joints) == len(ARM_JOINTS)
        else ", ".join(j.value for j in joints)
    )
    print(f"\nset-zero-pos --guided — {side} arm  ({channel})  |  {joints_desc}")

    async with CanBus(channel) as bus:
        motors = {joint: Motor(bus, joint) for joint in joints}

        # Motors that turn the wrong way get their direction flag before the
        # start reference: the flag moves the reading, and the direction
        # check below relies on it.
        for joint in joints:
            if await motors[joint].set_direction_flag():
                print(f"  {joint.name:<12} turned Change Motor Direction on")

        # Capture an in-range start reference for every selected joint up
        # front, so the operator positions the arm once rather than once per
        # joint.
        hold_what = (
            "EVERY joint somewhere inside its range"
            if len(joints) == len(ARM_JOINTS)
            else f"the selected joints ({joints_desc}) somewhere inside their range"
        )
        if not _prompt(
            f"hold {hold_what} (away from the end stops)",
            args.web_prompts,
        ):
            print("\naborted.")
            return
        starts = dict(
            zip(
                joints,
                await asyncio.gather(*[motors[j].get_position() for j in joints]),
            )
        )
        for joint in joints:
            print(f"  {joint.name:<12} start: {_fmt(starts[joint])}")

        results: list[tuple[Joint, bool]] = []
        zeroed: dict[str, dict] = {}
        zeroed_damiao: list[Joint] = []
        stopped = False
        failed: tuple[Joint, MotorError] | None = None
        for joint in joints:
            target, sign = closer_end_stop(joint, is_left)
            motor = motors[joint]
            try:
                if joint in EITHER_STOP_JOINTS:
                    info = await _calibrate_joint_either_stop(
                        motor, joint, starts[joint], abs(target), args.web_prompts
                    )
                else:
                    info = await _calibrate_joint(
                        motor, joint, starts[joint], target, sign, args.web_prompts
                    )
            except KeyboardInterrupt:
                print("\naborted.")
                # The panel's Stop ends the run. Ctrl-C at a terminal still
                # goes on to the summary and the Damiao power cycle.
                stopped = args.web_prompts
                break
            except MotorError as exc:
                # The joints before this one are zeroed in their motors, so
                # the run still ends with the summary and the record.
                failed = (joint, exc)
                break
            ok = bool(info)
            results.append((joint, ok))
            if ok:
                zeroed[joint.value] = info if isinstance(info, dict) else {}
            if ok and isinstance(motor._driver, DamiaoMotor):
                zeroed_damiao.append(joint)

        print("\n— summary —")
        for joint, ok in results:
            print(f"  {joint.name:<12} {'zeroed' if ok else 'skipped'}")
        if failed is not None:
            print(f"  {failed[0].name:<12} failed")
        # Every zero already saved in a motor is recorded, even after a stop
        # or a motor error.
        _record("left" if is_left else "right", zeroed, joint_zero.METHOD_GUIDED)

        if failed is not None:
            joint, exc = failed
            print(f"\n✗ {joint.name}: {exc}")
            if zeroed_damiao:
                names = ", ".join(j.name for j in zeroed_damiao)
                print(f"\n⚠  Damiao motors zeroed ({names}) — power-cycle required.")
            raise SystemExit(
                f"{joint.name} did not save its zero. Power-cycle Axol, then run "
                f"Set zero position again with Joints set to {joint.value} and "
                "the joints after it."
            )

        if stopped:
            if zeroed_damiao:
                names = ", ".join(j.name for j in zeroed_damiao)
                print(f"\n⚠  Damiao motors zeroed ({names}) — power-cycle required.")
            raise KeyboardInterrupt

        if zeroed_damiao:
            await _apply_damiao_zeros(
                [motors[j] for j in zeroed_damiao], args.web_prompts
            )


async def _apply_damiao_zeros(motors: list[Any], web_prompts: bool) -> bool:
    """Power-cycle Axol through Jelly's safety board so new Damiao zeros apply.

    A Damiao only takes a new zero after a reset. With a safety board on the
    lift bus this cuts power for a few seconds and restores it, once the
    operator has the arms supported. Without one (or if the operator
    declines), it falls back to asking for a manual power cycle. Returns
    whether it cycled the power.
    """
    names = ", ".join(m.joint.name for m in motors)
    manual = f"\n⚠  Damiao motors zeroed ({names}) — power-cycle required."
    channel = resolve_safety_channel()
    from ..can.setup import iface_up

    if not iface_up(channel):
        print(manual)
        return False
    board = SafetyBoard(channel)
    try:
        await board.start(bring_up=False)
        await board.request_status()
    except (OSError, SafetyError):
        # No safety board on this robot.
        await board.close()
        print(manual)
        return False
    try:
        if not _prompt(
            f"Zeroing is done. To apply the new zeros on {names}, Axol's power "
            "goes off for a few seconds and comes back on. The arms drop while "
            "power is off, so support both arms first.",
            web_prompts,
            button="Power-cycle Axol",
        ):
            print(manual)
            return False
        print("\n  power-cycling Axol through the safety board...", flush=True)
        try:
            await board.power_cycle()
        except SafetyError as exc:
            print(f"\n⚠  power cycle failed: {exc}")
            print(manual)
            return False
    finally:
        await board.close()
    print("  ✓ power is back on.")
    for motor in motors:
        try:
            print(f"  {motor.joint.name:<12} now: {_fmt(await motor.get_position())}")
        except Exception as exc:  # noqa: BLE001 - reported, zero already saved
            print(f"  {motor.joint.name:<12} not answering yet ({exc})")
    print("  Damiao zeros applied.")
    return True
