"""
axol calibration.cameras-recalculate

Calculate the camera calibration again from the recordings an earlier
``axol calibration.cameras`` saved, with the software as it is now. Nothing
moves and nothing is recorded. Use it after an update that changes how the
calibration is calculated.

    axol calibration.cameras-recalculate
    axol calibration.cameras-recalculate --calibration E66138528F2B3F2A-20261219-01

The board comes from the saved calibration. A result that fails its checks
doesn't replace a passing calibration.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..camera_calibration.checks import ProcedureLimits
from ..camera_calibration.file import DEFAULT_PATH, REPORTS_DIR
from ..kinematics.config import KinematicsConfig
from ..robot.config import AxolConfig
from .config import LogLevel, parse

_logger = logging.getLogger(__name__)
# Shared settings this command reads (from teleop's): which robot model to use.
_SETTINGS_KEYS = ("axol", "kinematics")


@dataclass
class RecalculateCmdConfig:
    """Config for ``axol calibration.cameras-recalculate``."""

    axol: AxolConfig = field(default_factory=AxolConfig)
    kinematics: KinematicsConfig = field(default_factory=KinematicsConfig)
    calibration: str = ""
    """ID of the calibration to calculate again. Empty: the last one
    measured."""
    checks: ProcedureLimits = field(default_factory=ProcedureLimits)
    """The procedure's pass/fail limits."""
    packages: str = str(REPORTS_DIR)
    """Folder of the evidence packages (one per calibration ID)."""
    output: str = str(DEFAULT_PATH)
    """Where to save the camera calibration file."""
    log_level: LogLevel = "INFO"


def _settings_overlay() -> dict[str, Any]:
    try:
        from ..settings import shared_overlay

        overlay = shared_overlay("teleop")
    except Exception as exc:  # noqa: BLE001 - settings are a convenience
        _logger.debug("shared settings unavailable: %s", exc)
        return {}
    return {k: v for k, v in overlay.items() if k in _SETTINGS_KEYS}


def _run(cfg: RecalculateCmdConfig) -> None:
    from ..camera_calibration.board import Board
    from ..camera_calibration.procedure import report
    from ..camera_calibration.robot import StopRun, solve_recordings
    from ..camera_calibration.saved import NoSavedCalibration, find
    from ..robot.identity import hub_serial

    try:
        source = find(Path(cfg.packages), hub_serial() or "", cfg.calibration.strip())
    except NoSavedCalibration as exc:
        raise SystemExit(str(exc)) from None
    if source.expired():
        raise SystemExit(
            f"Calibration {source.calibration_id} expired on {source.due_at}. "
            "Run Calibrate cameras again."
        )
    board = Board(source.board)
    print(
        f"Calculating calibration {source.calibration_id} again "
        f"({source.describe()}). Nothing moves."
    )
    try:
        result = solve_recordings(cfg, board, source.folder, source=source)
    except StopRun as exc:
        raise SystemExit(str(exc)) from None
    for line in report(result):
        print(line)


def main(argv: list[str]) -> None:
    cfg = parse(RecalculateCmdConfig, argv, fallback_overlay=_settings_overlay())
    logging.basicConfig(level=getattr(logging, cfg.log_level), force=True)
    try:
        _run(cfg)
    except KeyboardInterrupt:
        print("\nStopped. The calibration in use didn't change.")
