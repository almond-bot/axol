"""Public re-exports for almond_axol.robot."""

# The robot objects live with the realtime core they drive. ``almond_axol.rt``
# imports this package's *submodules* (never these re-exports), so the cycle
# resolves whichever package is imported first.
from ..rt.mantis import Mantis
from ..rt.robot import Axol
from .axol import (
    EITHER_STOP_JOINTS,
    AxolArm,
    arm_limits,
    closer_end_stop,
    end_stop_offset_from_position,
)
from .base import RobotBase
from .battery import BatteryStatus, battery_percent, estimate_battery
from .config import (
    ArmConfig,
    AxolConfig,
    FirmwareGains,
    FrictionParams,
    JointConfig,
    PositionForceConfig,
)
from .head import Head, HeadConfig, detect_head
from .jelly import Jelly, JellyConfig, detect_jelly
from .lift import PowerStatus, read_battery, read_power
from .mantis import MantisGripperArm
from .safety import SafetyBoard, SafetyError, SafetyStatus, read_safety_status
from .sim import Sim

__all__ = [
    "RobotBase",
    "Axol",
    "AxolArm",
    "arm_limits",
    "closer_end_stop",
    "EITHER_STOP_JOINTS",
    "end_stop_offset_from_position",
    "ArmConfig",
    "AxolConfig",
    "Head",
    "HeadConfig",
    "detect_head",
    "Jelly",
    "JellyConfig",
    "detect_jelly",
    "FirmwareGains",
    "BatteryStatus",
    "battery_percent",
    "estimate_battery",
    "PowerStatus",
    "read_battery",
    "read_power",
    "SafetyBoard",
    "SafetyError",
    "SafetyStatus",
    "read_safety_status",
    "FrictionParams",
    "JointConfig",
    "PositionForceConfig",
    "Sim",
    "Mantis",
    "MantisGripperArm",
]
