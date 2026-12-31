"""Continuing a robot calibration run from the recordings it saved.

Each robot run records into ``<packages>/recordings/<YYYYmmddTHHMMSS>/`` and
keeps a ``session.json`` there: what the recordings depend on (the robot, its
cameras and image mode, the arms' joint zeroing, the board) and which of
Recording A and B are saved, in which file. A run that stops after Recording
A was saved leaves that folder behind. ``--resume true`` then records only
Recording B into it, or, when both are saved, only checks them, once the
folder still matches this robot (:func:`problems`).

Each recording is about 16 GB, so session folders don't pile up:

- a run that ends without saving a recording deletes its folder;
- a run whose recordings went into an evidence package deletes its folder;
- when a run saves its Recording A, every other run folder is deleted
  (:func:`prune`). Only the newest run can be continued, and until the new
  Recording A is saved, the one before stays and can still be continued.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

SESSION_FILE = "session.json"
SESSION_FORMAT = "almond-camera-calibration-session"
# How long after Recording A is saved a run can continue from it (hours).
RESUME_WITHIN_H = 24.0
# Run folders are named by their start time; nothing else under
# ``recordings/`` is touched.
_FOLDER_RE = re.compile(r"^\d{8}T\d{6}$")
# The control panel's camera slots, as the operator knows them.
_CAMERA_NAMES = {
    "overhead": "head camera",
    "left_arm": "left wrist camera",
    "right_arm": "right wrist camera",
}


def recordings_root(packages: str | Path) -> Path:
    """Where robot runs record: ``<packages>/recordings``."""
    return Path(packages).expanduser() / "recordings"


def _utc_text(when: datetime) -> str:
    return when.astimezone(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(text: str) -> datetime | None:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return None


def board_identity(board: Any) -> dict[str, Any]:
    """The board settings both recordings must share."""
    c = board.config
    return {
        "id": c.id,
        "squares": [c.squares_x, c.squares_y],
        "square_mm": c.square_mm,
        "marker_mm": c.marker_mm,
        "dictionary": c.dictionary,
        "text": board.describe(),
    }


def joint_zero_ids(robot_serial: str, path: Path | None = None) -> dict[str, str]:
    """``{"left shoulder_1": zero ID, ...}``: the zeroing each arm joint is on
    (empty without a zeroing record)."""
    from ..robot import joint_zero

    zero = joint_zero.state(robot_serial, path)
    return {
        f"{side} {name}": str(event.get("zero_id", ""))
        for side, joints in zero.joints.items()
        for name, event in joints.items()
    }


def identity(collect: Any, board: Any, robot_serial: str) -> dict[str, Any]:
    """What a run's recordings depend on, from Collect data's config (the
    cameras and image mode the run records with), the board and the robot."""
    cameras = {
        name: int(getattr(cfg, "serial", 0) or 0)
        for name, cfg in sorted(collect.robot_config.cameras.items())
    }
    from ..robot.head_presence import attached

    return {
        "robot_serial": robot_serial,
        "motorized_head": attached(),
        "cameras": cameras,
        "image_mode": (
            f"{collect.dataset_resolution} {collect.fps} fps {collect.mcap_video_codec}"
        ),
        "joint_zero": joint_zero_ids(robot_serial),
        "board": board_identity(board),
    }


def start(
    folder: Path,
    ident: Mapping[str, Any],
    *,
    software_version: str = "",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Write a new run's ``session.json``; returns it."""
    manifest = {
        "format": SESSION_FORMAT,
        "version": 1,
        "created_at": _utc_text(now or datetime.now(UTC)),
        "software_version": software_version,
        **dict(ident),
        "recordings": {},
    }
    _write(folder, manifest)
    return manifest


def _write(folder: Path, manifest: Mapping[str, Any]) -> None:
    path = folder / SESSION_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(path)


def load(folder: Path) -> dict[str, Any] | None:
    """A run folder's ``session.json`` (``None``: none, or unreadable)."""
    try:
        manifest = json.loads((Path(folder) / SESSION_FILE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("format") != SESSION_FORMAT:
        return None
    return manifest


def mark_saved(
    folder: Path, label: str, file: str, now: datetime | None = None
) -> None:
    """Note in ``session.json`` that recording ``label`` is saved as
    ``file``. A folder without one is left alone."""
    manifest = load(folder)
    if manifest is None:
        return
    manifest.setdefault("recordings", {})[label] = {
        "file": file,
        "saved_at": _utc_text(now or datetime.now(UTC)),
    }
    _write(folder, manifest)


def update(folder: Path, **values: Any) -> None:
    """Change what ``session.json`` says of the run. A folder without one is
    left alone."""
    manifest = load(folder)
    if manifest is not None:
        _write(folder, {**manifest, **values})


def saved(folder: Path, manifest: Mapping[str, Any] | None = None) -> dict[str, Path]:
    """``{label: file}`` for each recording the run saved whose file is still
    there."""
    manifest = manifest if manifest is not None else load(folder)
    if manifest is None:
        return {}
    out = {}
    for label, entry in (manifest.get("recordings") or {}).items():
        path = Path(folder) / str((entry or {}).get("file", ""))
        if path.name and path.is_file():
            out[label] = path
    return out


def _run_folders(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        (p for p in root.iterdir() if p.is_dir() and _FOLDER_RE.match(p.name)),
        key=lambda p: p.name,
        reverse=True,
    )


def newest(root: Path) -> Path | None:
    """The newest run folder with Recording A saved: the run a resume
    continues (``None``: there is none)."""
    for folder in _run_folders(root):
        if "A" in saved(folder):
            return folder
    return None


def age_h(manifest: Mapping[str, Any], now: datetime | None = None) -> float | None:
    """Hours since Recording A was saved (``None``: unknown)."""
    entry = (manifest.get("recordings") or {}).get("A") or {}
    when = _parse_utc(str(entry.get("saved_at", "")))
    if when is None:
        return None
    return ((now or datetime.now(UTC)) - when).total_seconds() / 3600.0


def problems(
    manifest: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    max_age_h: float = RESUME_WITHIN_H,
    now: datetime | None = None,
) -> list[str]:
    """Why a run can't continue from ``manifest`` on this robot as it is now
    (``current``, from :func:`identity`). Empty: it can."""
    out: list[str] = []
    if manifest.get("robot_serial", "") != current.get("robot_serial", ""):
        out.append(
            f"Recording A was made on another robot (Axol hub "
            f"{manifest.get('robot_serial') or 'unknown'}). This robot's hub is "
            f"{current.get('robot_serial') or 'unknown'}."
        )
    # A run saved before this was noted had the fixed head.
    before_head = bool(manifest.get("motorized_head", False))
    if before_head != bool(current.get("motorized_head", False)):
        out.append(
            "Recording A was made with the motorized head, and it doesn't answer "
            "now. Check the head's power and cable."
            if before_head
            else "The motorized head was added after Recording A."
        )
    then_cams = manifest.get("cameras") or {}
    now_cams = current.get("cameras") or {}
    for slot in sorted(set(then_cams) | set(now_cams)):
        before, after = then_cams.get(slot), now_cams.get(slot)
        if before != after:
            name = _CAMERA_NAMES.get(slot, slot)
            out.append(
                f"The {name} changed: it was serial {before or 'none'}, and is now "
                f"{after or 'none'}."
            )
    if manifest.get("image_mode") != current.get("image_mode"):
        out.append(
            f"The image mode changed: it was {manifest.get('image_mode')}, and is "
            f"now {current.get('image_mode')}."
        )
    then_zero = manifest.get("joint_zero") or {}
    now_zero = current.get("joint_zero") or {}
    rezeroed = sorted(
        {
            key.split(" ", 1)[0]
            for key in set(then_zero) | set(now_zero)
            if then_zero.get(key) != now_zero.get(key)
        }
    )
    for side in rezeroed:
        out.append(f"The {side} arm was zeroed again after Recording A.")
    then_board = dict(manifest.get("board") or {})
    now_board = dict(current.get("board") or {})
    if {k: v for k, v in then_board.items() if k != "text"} != {
        k: v for k, v in now_board.items() if k != "text"
    }:
        out.append(
            f"The board settings changed: Recording A used {then_board.get('text')}, "
            f"and this run has {now_board.get('text')}."
        )
    # With both recorded, nothing new is recorded against Recording A, so
    # its age doesn't matter.
    age = age_h(manifest, now)
    if "B" not in (manifest.get("recordings") or {}) and (
        age is None or age > max_age_h
    ):
        shown = "of unknown age" if age is None else f"{age:.0f} hours old"
        out.append(
            f"Recording A is {shown}. A run can continue only within "
            f"{max_age_h:g} hours."
        )
    return out


def describe(folder: Path, manifest: Mapping[str, Any] | None = None) -> str:
    """What a run folder holds, for the control panel: ``"Saved: Recording
    A, Dec 19 at 14:02."``"""
    manifest = manifest if manifest is not None else load(folder) or {}
    labels = sorted(saved(folder, manifest))
    entry = (manifest.get("recordings") or {}).get(labels[-1] if labels else "A")
    when = _parse_utc(str((entry or {}).get("saved_at", "")))
    names = " and ".join(f"Recording {label}" for label in labels) or "nothing"
    if when is None:
        return f"Saved: {names}."
    local = when.astimezone()
    return f"Saved: {names}, {local:%b} {local.day} at {local:%H:%M}."


def resumable(
    root: Path, max_age_h: float = RESUME_WITHIN_H, now: datetime | None = None
) -> Path | None:
    """The newest run folder, when it has both recordings or its Recording A
    is recent enough to continue from (the robot isn't checked)."""
    folder = newest(root)
    if folder is None:
        return None
    if "B" in saved(folder):
        return folder
    age = age_h(load(folder) or {}, now)
    return folder if age is not None and age <= max_age_h else None


def discard(folder: Path) -> None:
    """Delete a run folder."""
    shutil.rmtree(folder, ignore_errors=True)


def discard_if_unsaved(folder: Path) -> bool:
    """Delete a run folder that saved no recording; returns whether it did."""
    if saved(folder) or any(Path(folder).glob("episode_*.mcap")):
        return False
    discard(folder)
    return True


def prune(root: Path, keep: Path) -> list[Path]:
    """Delete every run folder but ``keep``; returns those deleted. A folder
    without a ``session.json`` (from a version before resume) is kept: its
    recordings can still be checked with ``--recordings``."""
    gone = []
    for folder in _run_folders(root):
        if folder.resolve() == Path(keep).resolve() or load(folder) is None:
            continue
        discard(folder)
        gone.append(folder)
        _logger.info("deleted the earlier calibration run's recordings: %s", folder)
    return gone


def drop_partials(folder: Path) -> None:
    """Delete recordings a stopped run left unfinished (``*.partial``)."""
    for path in Path(folder).glob("*.partial"):
        path.unlink(missing_ok=True)
