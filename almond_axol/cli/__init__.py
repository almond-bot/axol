"""CLI entry point for the axol command registered via pyproject.toml."""

import argparse
import importlib
import sys

from ..rt import install as rt_install
from ..teleop import warm as ik_warm
from ..utils.dotenv import load_local_env
from . import agent_script as agent_script_cmd
from . import battery as battery_cmd
from . import brain as brain_cmd
from . import calibration as calibration_cmd
from . import hub as hub_cmd
from . import (
    mantis_latency,
    mantis_session,
    mantis_update,
    tracker_bridge,
    tracker_identify,
    tracker_install,
    tracker_lighthouse,
    tracker_lighthouse_calibrate,
    tracker_pair,
)
from . import mcap_check as mcap_check_cmd
from . import mcap_synthetic as mcap_synthetic_cmd
from . import migrate_dataset as migrate_dataset_cmd
from . import provision as provision_cmd
from . import realsim as realsim_cmd
from . import safety as safety_cmd
from . import safety_update as safety_update_cmd
from . import serve as serve_cmd
from . import station_marker as station_marker_cmd
from . import web_install as web_install_cmd
from .can import driver as can_driver
from .can import enable as can_enable
from .can import ethernet as can_ethernet
from .can import setup as can_setup
from .gst import build_zed as gst_build_zed
from .gst import install as gst_install
from .jetson import setup as jetson_setup
from .lidar import align as lidar_align
from .lidar import info as lidar_info
from .lidar import record as lidar_record
from .lidar import setup as lidar_setup
from .lidar import view as lidar_view
from .lift import goto as lift_goto
from .lift import home as lift_home
from .lift import update as lift_update
from .motion import add_parser as motion_add_parser
from .motor import burn_in as motor_burn_in
from .motor import dump_config as motor_dump_config
from .motor import flash as motor_flash
from .motor import health as motor_health
from .motor import info as motor_info
from .motor import restore_config as motor_restore_config
from .motor import set_can_id, set_zero_pos
from .motor import set_config as motor_set_config
from .nav import history as nav_history
from .nav import map as nav_map
from .nav import run as nav_run
from .nav import waypoint as nav_waypoint
from .tune import a4 as tune_a4
from .tune import breakaway, friction, pid, repeatability
from .tune import factory as tune_factory
from .tune import filter as tune_filter
from .tune import gravity as tune_gravity
from .tune import gravity_refit as tune_gravity_refit
from .tune import motion as tune_motion
from .tune import motor as tune_motor
from .tune import tf as tune_tf
from .zed import depth_model as zed_depth_model
from .zed import driver as zed_driver
from .zed import install as zed_install
from .zed import sdk as zed_sdk

# Commands that parse their config with draccus instead of argparse. Their
# dotted ``--section.field`` overrides aren't compatible with argparse
# subparsers, so we intercept them before argparse runs and hand the raw
# argv tail to the module's ``main(argv)``. They're imported lazily so that
# e.g. ``axol teleop --sim`` never pulls in the lerobot/camera stack
# that ``collect-data`` / ``run-policy`` import at module load.
# Diagnostics scripts under ``almond_axol.diagnostics``. Like the draccus
# commands they are dispatched lazily, before argparse: their modules import
# the full robot stack (numpy, mujoco via the gravity compensator), which
# would slow every ``axol`` invocation if imported here for registration.
# Each module's ``main(argv)`` owns its own argparse parser.
_DIAG_COMMANDS: dict[str, tuple[str, str]] = {
    "diag.arm-cycle": (
        "almond_axol.diagnostics.rom.enable",
        "Arm cycle: sweep every joint through its range in a loop.",
    ),
    "diag.arm-cycle-release": (
        "almond_axol.diagnostics.rom.disable",
        "Open the grippers left closed by the arm cycle and power down.",
    ),
    "diag.lift-cycle": (
        "almond_axol.diagnostics.lift.cycle",
        "Lift cycle: raise the arms for clearance, then run the lift down and up.",
    ),
    "diag.base-cycle": (
        "almond_axol.diagnostics.base.cycle",
        "Base cycle: drive Jelly a short way each direction, turn it, and cycle "
        "the lift.",
    ),
    "diag.zed-cable": (
        "almond_axol.diagnostics.zed.cable",
        "Verify a ZED camera cable by validating captured frames.",
    ),
    "diag.teleop-jitter": (
        "almond_axol.diagnostics.teleop_jitter",
        "Attribute teleop jitter to a pipeline stage from a flight-recorder "
        "capture (axol teleop --teleop.record PREFIX).",
    ),
    "diag.sensor-align": (
        "almond_axol.diagnostics.sensor_align",
        "Measure how far apart the lidar and the cameras put the same surfaces.",
    ),
    "diag.offline": (
        "almond_axol.diagnostics.offline_suites",
        "Offline wifi/filtering/kinematics analysis of a flight-recorder "
        "capture, persisted as tuning runs for the diagnostics UI.",
    ),
}

# Earlier names of renamed diagnostics, still accepted on the command line so
# scripts and muscle memory keep working. Not listed in ``axol --help``.
_DIAG_ALIASES: dict[str, str] = {
    "diag.rom-enable": "diag.arm-cycle",
    "diag.rom-disable": "diag.arm-cycle-release",
}

_DRACCUS_COMMANDS: dict[str, tuple[str, str]] = {
    "teleop": (
        "teleop",
        "Drive Axol from the control panel, the agent page or a VR headset.",
    ),
    "gravity-comp": ("gravity_comp", "Hold the Axol in gravity-compensation mode."),
    "calibration.cameras": (
        "calibration_cameras",
        "Measure where the head and wrist cameras sit, for MCAP recordings.",
    ),
    "calibration.cameras-recalculate": (
        "calibration_cameras_recalculate",
        "Calculate the camera calibration again from its saved recordings, "
        "without the robot moving.",
    ),
    "waypoints": (
        "waypoints",
        "Teach waypoints by hand, then replay them as straight-line moves.",
    ),
    "jog": ("jog", "Run Teleop (use `axol teleop`)."),
    "sensors": ("sensors", "Stream the cameras."),
    "collect-data": ("collect_data", "Record teleoperation episodes."),
    "collect-dagger": (
        "collect_dagger",
        "DAgger collection: a policy drives, the operator intervenes from VR.",
    ),
    "replay-dataset": (
        "replay_dataset",
        "Replay a recorded dataset episode on the robot.",
    ),
    "run-policy": ("run_policy", "Run a trained policy on the robot."),
    "mantis.train": (
        "mantis_train",
        "lerobot-train with Mantis chunk-relative EE actions (any policy type).",
    ),
    "inference-server": (
        "inference_server",
        "Serve policy inference for run-policy --server_host.",
    ),
    "policy.check": (
        "policy_check",
        "Exercise a custom policy endpoint without a robot.",
    ),
}


def _dispatch_draccus(command: str, argv: list[str]) -> None:
    module_name, _ = _DRACCUS_COMMANDS[command]
    try:
        module = importlib.import_module(f".{module_name}", __name__)
        module.main(argv)
    except ModuleNotFoundError as exc:
        if exc.name == "lerobot" or (exc.name or "").startswith("lerobot."):
            raise SystemExit(
                f"axol {command} requires the LeRobot dependencies. "
                "Install them with: pip install 'almond-axol[lerobot]'"
            ) from None
        raise


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse tree for every non-draccus ``axol`` subcommand.

    Kept separate from :func:`main` so the parser can be constructed (and
    documentation examples parsed against it) without dispatching anything.
    """
    parser = argparse.ArgumentParser(prog="axol")
    subparsers = parser.add_subparsers(dest="command", required=True)

    can_setup.add_parser(subparsers)
    can_enable.add_parser(subparsers)
    can_driver.add_parser(subparsers)
    can_ethernet.add_parser(subparsers)
    hub_cmd.add_parser(subparsers)
    mantis_session.add_parser(subparsers)
    mantis_latency.add_parser(subparsers)
    tracker_bridge.add_parser(subparsers)
    tracker_identify.add_parser(subparsers)
    tracker_install.add_parser(subparsers)
    tracker_lighthouse.add_parser(subparsers)
    tracker_lighthouse_calibrate.add_parser(subparsers)
    tracker_pair.add_parser(subparsers)
    lift_home.add_parser(subparsers)
    lift_goto.add_parser(subparsers)
    lift_update.add_parser(subparsers)
    lidar_setup.add_parser(subparsers)
    lidar_align.add_parser(subparsers)
    lidar_info.add_parser(subparsers)
    lidar_view.add_parser(subparsers)
    lidar_record.add_parser(subparsers)
    nav_map.add_parser(subparsers)
    nav_history.add_parser(subparsers)
    nav_run.add_parser(subparsers)
    nav_waypoint.add_parser(subparsers)
    station_marker_cmd.add_parser(subparsers)
    safety_cmd.add_parser(subparsers)
    battery_cmd.add_parser(subparsers)
    safety_update_cmd.add_parser(subparsers)
    mantis_update.add_parser(subparsers)
    brain_cmd.add_parser(subparsers)
    set_can_id.add_parser(subparsers)
    set_zero_pos.add_parser(subparsers)
    motor_info.add_parser(subparsers)
    motor_health.add_parser(subparsers)
    motor_flash.add_parser(subparsers)
    motor_dump_config.add_parser(subparsers)
    motor_set_config.add_parser(subparsers)
    motor_restore_config.add_parser(subparsers)
    motor_burn_in.add_parser(subparsers)
    zed_install.add_parser(subparsers)
    zed_driver.add_parser(subparsers)
    zed_sdk.add_parser(subparsers)
    zed_depth_model.add_parser(subparsers)
    gst_install.add_parser(subparsers)
    gst_build_zed.add_parser(subparsers)
    rt_install.add_parser(subparsers)
    web_install_cmd.add_parser(subparsers)
    provision_cmd.add_parser(subparsers)
    ik_warm.add_parser(subparsers)
    jetson_setup.add_parser(subparsers)
    pid.add_parser(subparsers)
    friction.add_parser(subparsers)
    breakaway.add_parser(subparsers)
    tune_a4.add_parser(subparsers)
    tune_gravity.add_parser(subparsers)
    tune_factory.add_parser(subparsers)
    tune_gravity_refit.add_parser(subparsers)
    tune_motor.add_parser(subparsers)
    calibration_cmd.add_parser(subparsers)
    realsim_cmd.add_parser(subparsers)
    agent_script_cmd.add_parser(subparsers)
    repeatability.add_parser(subparsers)
    tune_motion.add_parser(subparsers)
    tune_tf.add_parser(subparsers)
    tune_filter.add_parser(subparsers)
    motion_add_parser(subparsers)
    migrate_dataset_cmd.add_parser(subparsers)
    mcap_check_cmd.add_parser(subparsers)
    mcap_synthetic_cmd.add_parser(subparsers)
    serve_cmd.add_parser(subparsers)

    # Register the draccus + diagnostics commands as bare subparsers purely so
    # they show up in ``axol --help``; their real parsing happens in the
    # interceptors above (``axol <cmd> --help`` is handled by the command's
    # own parser).
    for name, (_, help_text) in (*_DRACCUS_COMMANDS.items(), *_DIAG_COMMANDS.items()):
        subparsers.add_parser(name, help=help_text, add_help=False)
    return parser


def main() -> None:
    """Dispatch ``axol <command>`` to the matching CLI handler."""
    # Load .env / .env.local (TURN credentials, etc.) before any command runs so
    # the values are in os.environ for in-process ops and child subprocesses.
    load_local_env()

    argv = sys.argv[1:]
    if argv and argv[0] in _DIAG_ALIASES:
        argv = [_DIAG_ALIASES[argv[0]], *argv[1:]]
    if argv and argv[0] in _DRACCUS_COMMANDS:
        _dispatch_draccus(argv[0], argv[1:])
        return
    if argv and argv[0] in _DIAG_COMMANDS:
        module_name, _ = _DIAG_COMMANDS[argv[0]]
        importlib.import_module(module_name).main(argv[1:])
        return

    args = build_parser().parse_args()
    args.func(args)
