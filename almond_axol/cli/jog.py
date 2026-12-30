"""
axol jog: runs Teleop.

The Jog page and teleoperation are one operation, Teleop: drive Axol from the
control panel's Teleop page, from a VR headset, or both (see
:mod:`almond_axol.cli.teleop`). ``axol jog`` stays so saved commands and
scripts keep working. It runs ``axol teleop`` with the same flags, moving
Jog's planning and jog speeds (``--arm_speed``, ``--min_duration``,
``--gripper_speed``, ``--gripper_turn_speed``, ``--joint_speed``) onto
Teleop's ``--page.*`` and dropping the flags Teleop has no use for
(``--rate_hz``, ``--kd``).
"""

from __future__ import annotations

import logging

_logger = logging.getLogger(__name__)

JOG_RUNS_TELEOP = (
    "`axol jog` runs Teleop, so the arms move to rest when it starts. Keep clear "
    "of them. Use `axol teleop`."
)

# Jog's flags that are Teleop's page.* now, and the ones Teleop drops.
PAGE_FLAGS = (
    "arm_speed",
    "min_duration",
    "gripper_speed",
    "gripper_turn_speed",
    "joint_speed",
)
DROPPED_FLAGS = ("rate_hz", "kd")


def teleop_argv(argv: list[str]) -> list[str]:
    """``axol jog`` flags as the ``axol teleop`` flags that do the same."""
    out: list[str] = []
    skip_value = False
    for arg in argv:
        if skip_value:
            skip_value = False
            if not arg.startswith("--"):
                continue
        if not arg.startswith("--"):
            out.append(arg)
            continue
        name, eq, value = arg[2:].partition("=")
        if name in DROPPED_FLAGS:
            skip_value = not eq
            continue
        if name in PAGE_FLAGS:
            out.append(f"--page.{name}{eq}{value}")
            continue
        out.append(arg)
    return out


def dropped_flags(argv: list[str]) -> list[str]:
    """The flags in ``argv`` that Teleop has no use for, as typed."""
    names = (a[2:].partition("=")[0] for a in argv if a.startswith("--"))
    return [f"--{name}" for name in names if name in DROPPED_FLAGS]


def teleop_args(args: dict[str, object]) -> dict[str, object]:
    """Saved ``jog`` operation args as the ``teleop`` args that do the same."""
    out: dict[str, object] = {}
    for key, value in args.items():
        if key in DROPPED_FLAGS:
            continue
        out[f"page.{key}" if key in PAGE_FLAGS else key] = value
    return out


def main(argv: list[str]) -> None:
    from . import teleop

    logging.basicConfig(level=logging.INFO)
    _logger.warning(JOG_RUNS_TELEOP)
    if ignored := dropped_flags(argv):
        _logger.warning("Teleop doesn't use %s.", " or ".join(ignored))
    teleop.main(teleop_argv(argv))
