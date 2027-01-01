"""The saved calibrations a robot can calculate again, without recording.

Every finished run keeps its two recordings in its evidence package
(``package.py``), so a change to how the calibration is calculated can be
applied to them later. :func:`listed` finds the packages that still hold both
recordings, and what the run knew that isn't in the recordings: the board, the
robot, and when they were made.

Calculating one again makes another package that shares its recordings, so
packages are grouped by the recordings they hold: each pair is listed once, as
its newest package, dated by when it was measured.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .board import BoardConfig
from .file import parse_time
from .package import PACKAGE_FORMAT

_logger = logging.getLogger(__name__)

_NEVER = datetime.min.replace(tzinfo=UTC)


class NoSavedCalibration(LookupError):
    """There is no such calibration to calculate again; the text is for the
    operator."""


@dataclass(frozen=True)
class SavedCalibration:
    """An evidence package that still holds both recordings."""

    folder: Path
    calibration_id: str
    robot_serial: str
    # When the robot was measured, not when it was last calculated.
    calibrated_at: str
    due_at: str
    board: BoardConfig
    passed: bool
    # The recording settings the run was made with.
    image_mode_setting: str
    # Which recordings it holds: the SHA-256 of A and of B.
    recordings: tuple[str, str]

    def expired(self, now: datetime | None = None) -> bool:
        due = parse_time(self.due_at) if self.due_at else None
        return due is not None and (now or datetime.now(UTC)) >= due

    def describe(self) -> str:
        """``"Dec 19, 2026 at 14:02, board CB-1, passed"``"""
        when = parse_time(self.calibrated_at)
        parts = []
        if when is not None:
            local = when.astimezone()
            parts.append(f"{local:%b} {local.day}, {local.year} at {local:%H:%M}")
        if self.board.id:
            parts.append(f"board {self.board.id}")
        parts.append("passed" if self.passed else "failed")
        return ", ".join(parts)


def _read(folder: Path) -> SavedCalibration | None:
    """The package in ``folder`` (``None``: not one, or a recording is gone)."""
    if not all((folder / f"recording_{label}.mcap").is_file() for label in "AB"):
        return None
    try:
        package: dict[str, Any] = json.loads((folder / "package.json").read_text())
        if package["format"] != PACKAGE_FORMAT:
            return None
        identity = package["identity"]
        board = identity["board"]
        squares_x, squares_y = board["squares"]
        return SavedCalibration(
            folder=folder,
            calibration_id=str(identity["calibration_id"]),
            robot_serial=str(identity.get("robot_serial") or ""),
            calibrated_at=str(identity.get("calibrated_at") or ""),
            due_at=str(identity.get("due_at") or ""),
            board=BoardConfig(
                squares_x=int(squares_x),
                squares_y=int(squares_y),
                square_mm=float(board["square_mm"]),
                marker_mm=float(board["marker_mm"]),
                dictionary=str(board["dictionary"]),
                id=str(board.get("id") or ""),
            ),
            passed=package.get("result") == "PASS",
            image_mode_setting=str(identity.get("image_mode_setting") or ""),
            recordings=(
                str(package["recordings"]["A"]["sha256"]),
                str(package["recordings"]["B"]["sha256"]),
            ),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _logger.debug("skipping %s: %s", folder, exc)
        return None


def _packages(packages: Path, robot_serial: str) -> list[SavedCalibration]:
    """Every usable package of this robot, the last made first. A package or a
    robot without a serial can't be told apart, so it is kept."""
    packages = Path(packages).expanduser()
    if not packages.is_dir():
        return []
    found = []
    for folder in packages.iterdir():
        item = _read(folder) if folder.is_dir() else None
        if item is None:
            continue
        if robot_serial and item.robot_serial and item.robot_serial != robot_serial:
            continue
        try:
            made = (folder / "package.json").stat().st_mtime
        except OSError:
            continue
        found.append((made, item.calibration_id, item))
    found.sort(key=lambda row: row[:2], reverse=True)
    items = [item for _, _, item in found]
    # Packages with the same recordings are one measurement: the first of them
    # says when it was made and when it expires.
    first: dict[tuple[str, str], SavedCalibration] = {}
    for item in items:
        before = first.get(item.recordings)
        # Made last first, so on the same date the earlier package wins.
        if before is None or _when(item.calibrated_at) <= _when(before.calibrated_at):
            first[item.recordings] = item
    return [
        replace(
            item,
            calibrated_at=first[item.recordings].calibrated_at,
            due_at=first[item.recordings].due_at,
        )
        for item in items
    ]


def _when(text: str) -> datetime:
    return parse_time(text) or _NEVER


def listed(packages: Path, robot_serial: str = "") -> list[SavedCalibration]:
    """The calibrations to choose from, the last measured first."""
    newest: dict[tuple[str, str], SavedCalibration] = {}
    for item in _packages(packages, robot_serial):
        newest.setdefault(item.recordings, item)
    return sorted(newest.values(), key=lambda s: _when(s.calibrated_at), reverse=True)


def find(
    packages: Path, robot_serial: str = "", calibration_id: str = ""
) -> SavedCalibration:
    """The calibration named ``calibration_id``, or the last one measured.

    Raises:
        NoSavedCalibration: There is none.
    """
    if calibration_id:
        for item in _packages(packages, robot_serial):
            if item.calibration_id == calibration_id:
                return item
        raise NoSavedCalibration(
            f"No saved recordings of calibration {calibration_id} were found for "
            "this robot. Pick another calibration, or run Calibrate cameras."
        )
    found = listed(packages, robot_serial)
    if not found:
        raise NoSavedCalibration(
            "No saved recordings were found for this robot. Run Calibrate cameras "
            "first."
        )
    return found[0]
