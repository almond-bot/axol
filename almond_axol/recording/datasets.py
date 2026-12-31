"""Discovery of datasets on disk: LeRobot datasets and MCAP episode folders.

Shared by the serve backend (the ``/api/datasets`` listing behind the replay
panel's dataset picker and the Datasets page) and the replay CLI (its
"dataset not found" error lists what *is* available). Deliberately avoids
importing ``lerobot`` — the serve process answers the listing on API latency,
and a lerobot import costs seconds — so the default datasets root is resolved
the same way ``lerobot.utils.constants.HF_LEROBOT_HOME`` does.

A LeRobot dataset is a directory holding ``meta/info.json``. An MCAP
recording (Collect data's Recording format = mcap) is a directory holding
``episode_NNNNNN.mcap`` files, one per episode, and nothing else marks it;
see :mod:`.mcap.recorder`. Both are listed under the repo id they were
recorded as (their path relative to the scanned root).
"""

from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# LeRobot adds these bookkeeping columns to every dataset independently of the
# caller's hardware feature contract. Keep their fixed v3 contracts here so
# they do not count as caller extras, while still rejecting corrupt metadata
# before hardware starts (LeRobot's writer populates all five on every row).
_LEROBOT_DEFAULT_FEATURES: dict[str, dict[str, Any]] = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}

# Existing features a recording flow may explicitly opt into carrying. Their
# exact contracts are still checked: accepting an arbitrary extra column would
# make LeRobot reject every new row because the recorder cannot populate it.
# An allowlisted feature may also be absent from an older compatible dataset;
# the current writer then omits it instead of changing LeRobot's fixed schema.
RESUME_FILLABLE_FEATURES: dict[str, dict[str, Any]] = {
    "observation.pose_lag": {
        "dtype": "float32",
        "shape": (1,),
        "names": ["pose_lag"],
    },
    "intervention": {
        "dtype": "bool",
        "shape": (1,),
        "names": None,
    },
}


def dataset_features_for_robot(
    robot: Any,
    *,
    image_shape: tuple[int, int, int] | None = None,
    extra_features: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build the dataset feature contract for an unconnected robot wrapper.

    ``image_shape`` overrides every recorded image shape. Collection through
    the video relay captures at one resolution for the headset but downscales
    the dataset branch to a shared explicit resolution, so its pre-hardware
    resume check must describe the latter rather than the camera's stream size.
    """
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.feature_utils import hw_to_dataset_features

    action = hw_to_dataset_features(robot.action_features, ACTION)
    observation = hw_to_dataset_features(robot.observation_features, OBS_STR)
    features: dict[str, dict[str, Any]] = {**action, **observation}

    if image_shape is not None:
        if (
            len(image_shape) != 3
            or any(isinstance(value, bool) or int(value) <= 0 for value in image_shape)
            or image_shape[2] not in (1, 3)
        ):
            raise ValueError(f"invalid dataset image shape: {image_shape!r}")
        normalized_shape = tuple(int(value) for value in image_shape)
        for key, spec in features.items():
            if key.startswith("observation.images."):
                spec["shape"] = normalized_shape
                info = dict(spec.get("info") or {})
                info["is_depth_map"] = normalized_shape[2] == 1
                spec["info"] = info
    else:
        incomplete = [
            key.removeprefix("observation.images.")
            for key, spec in features.items()
            if key.startswith("observation.images.")
            and any(value is None for value in spec.get("shape", ()))
        ]
        if incomplete:
            raise ValueError(
                "camera feature dimensions are unknown before connection for: "
                + ", ".join(sorted(incomplete))
            )

    if extra_features:
        overlap = features.keys() & extra_features.keys()
        if overlap:
            raise ValueError(
                "duplicate dataset feature(s): " + ", ".join(sorted(overlap))
            )
        features.update(deepcopy(extra_features))
    return features


def _feature_contract(key: str, value: object) -> tuple[object, ...]:
    """Normalize the schema fields that determine row compatibility."""
    if not isinstance(value, dict):
        raise ValueError(f"feature {key!r} is not an object")
    dtype = value.get("dtype")
    shape = value.get("shape")
    names = value.get("names")
    if not isinstance(dtype, str) or not isinstance(shape, (list, tuple)):
        raise ValueError(f"feature {key!r} has an invalid dtype or shape")
    if not shape or any(
        isinstance(item, bool) or not isinstance(item, int) or item <= 0
        for item in shape
    ):
        raise ValueError(f"feature {key!r} has an invalid shape")
    if names is not None and (
        not isinstance(names, (list, tuple))
        or any(not isinstance(name, str) for name in names)
    ):
        raise ValueError(f"feature {key!r} has invalid names")

    depth_map: bool | None = None
    if key.startswith("observation.images."):
        info = value.get("info")
        if not isinstance(info, dict) or not isinstance(info.get("is_depth_map"), bool):
            raise ValueError(f"image feature {key!r} has invalid depth metadata")
        depth_map = info["is_depth_map"]
    return (
        dtype,
        tuple(shape),
        None if names is None else tuple(names),
        depth_map,
    )


def require_dataset_resume_schema(
    dataset_root: Path,
    expected_features: dict[str, dict[str, Any]],
    *,
    fps: int,
    allowed_extra_features: frozenset[str] = frozenset(),
) -> None:
    """Fail before hardware starts unless an existing dataset is append-safe.

    LeRobot's ``resume`` keeps the schema in ``meta/info.json`` and ignores the
    fresh feature mapping supplied by the caller. Exact ordered state/action
    names, camera keys/shapes, and frame rate therefore form a safety contract;
    width alone is insufficient because Cartesian and gripperless joint layouts
    can both contain fourteen values with entirely different meanings. Known
    ``allowed_extra_features`` are symmetric compatibility columns: the writer
    can populate them when the stored schema has them and omit them when an
    older compatible dataset does not.
    """
    unknown_allowlist = allowed_extra_features - RESUME_FILLABLE_FEATURES.keys()
    if unknown_allowlist:
        raise ValueError(
            "unknown fillable resume feature(s): "
            + ", ".join(sorted(unknown_allowlist))
        )

    info_path = dataset_root / "meta" / "info.json"
    try:
        info = json.loads(info_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Cannot resume the dataset at {dataset_root}: meta/info.json "
            "could not be read. Repair the dataset or start a new one with a "
            "different repo_id."
        ) from exc
    if not isinstance(info, dict) or not isinstance(info.get("features"), dict):
        raise ValueError(
            f"Cannot resume the dataset at {dataset_root}: meta/info.json has "
            "no valid feature schema."
        )

    stored_fps = info.get("fps")
    valid_fps = (
        isinstance(stored_fps, int)
        and not isinstance(stored_fps, bool)
        and stored_fps == fps
    ) or (
        isinstance(stored_fps, float)
        and math.isfinite(stored_fps)
        and stored_fps.is_integer()
        and int(stored_fps) == fps
    )
    if not valid_fps:
        raise ValueError(
            f"Cannot resume the dataset at {dataset_root}: it records at "
            f"{stored_fps!r} fps but this run is configured for {fps} fps. "
            "Use the dataset's exact rate or start a new dataset."
        )

    stored: dict[str, object] = info["features"]
    default_keys = set(_LEROBOT_DEFAULT_FEATURES)
    stored_keys = set(stored) - default_keys
    expected_keys = set(expected_features)
    missing = expected_keys - stored_keys
    optional_missing = missing & allowed_extra_features
    missing -= allowed_extra_features
    extras = stored_keys - expected_keys
    unsupported_extras = extras - allowed_extra_features
    problems: list[str] = []
    missing_defaults = default_keys - set(stored)
    if missing_defaults:
        problems.append(
            "missing LeRobot default " + ", ".join(sorted(missing_defaults))
        )
    if missing:
        problems.append("missing " + ", ".join(sorted(missing)))
    if unsupported_extras:
        problems.append("unexpected " + ", ".join(sorted(unsupported_extras)))

    for key in sorted(default_keys & set(stored)):
        try:
            actual_contract = _feature_contract(key, stored[key])
            default_contract = _feature_contract(key, _LEROBOT_DEFAULT_FEATURES[key])
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if actual_contract != default_contract:
            problems.append(f"mismatched LeRobot default {key}")

    for key in sorted(expected_keys & stored_keys):
        try:
            actual_contract = _feature_contract(key, stored[key])
            expected_contract = _feature_contract(key, expected_features[key])
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if actual_contract != expected_contract:
            problems.append(f"mismatched {key}")

    for key in sorted(extras & allowed_extra_features):
        try:
            actual_contract = _feature_contract(key, stored[key])
            allowed_contract = _feature_contract(key, RESUME_FILLABLE_FEATURES[key])
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if actual_contract != allowed_contract:
            problems.append(f"mismatched optional {key}")

    for key in sorted(optional_missing):
        try:
            expected_contract = _feature_contract(key, expected_features[key])
            allowed_contract = _feature_contract(key, RESUME_FILLABLE_FEATURES[key])
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if expected_contract != allowed_contract:
            problems.append(f"mismatched optional {key}")

    if problems:
        raise ValueError(
            f"Cannot resume the dataset at {dataset_root}: its feature schema "
            "does not match this recording run ("
            + "; ".join(problems)
            + "). Start a new dataset with a different repo_id, or restore the "
            "exact robot mode, gripper capability, Record Jelly setting, cameras, "
            "and resolution used to create it."
        )


def lerobot_home() -> Path:
    """The default datasets root, matching lerobot's ``HF_LEROBOT_HOME``."""
    hf_home = os.getenv("HF_HOME") or "~/.cache/huggingface"
    default = Path(hf_home).expanduser() / "lerobot"
    return Path(os.getenv("HF_LEROBOT_HOME", default)).expanduser()


def is_dataset_dir(path: Path) -> bool:
    """True when ``path`` is a LeRobot dataset directory (has meta/info.json)."""
    return (path / "meta" / "info.json").is_file()


MCAP_SUFFIX = ".mcap"


def mcap_episode_files(path: Path) -> list[Path]:
    """The finished ``*.mcap`` files directly in ``path``, by name.

    A take still being written is ``*.mcap.partial`` and is not listed.
    """
    try:
        with os.scandir(path) as entries:
            return sorted(
                Path(entry.path)
                for entry in entries
                if entry.name.endswith(MCAP_SUFFIX)
                and not entry.name.startswith(".")
                and entry.is_file()
            )
    except OSError:
        return []


def is_mcap_dir(path: Path) -> bool:
    """True when ``path`` holds MCAP episodes (and is not a LeRobot dataset)."""
    return not is_dataset_dir(path) and bool(mcap_episode_files(path))


def is_any_dataset_dir(path: Path) -> bool:
    """True when ``path`` is one dataset's folder, LeRobot or MCAP."""
    return is_dataset_dir(path) or is_mcap_dir(path)


def dataset_dir(base: Path, repo_id: str) -> Path:
    """The folder of the dataset ``repo_id`` names under ``base``.

    ``base`` is the folder datasets live in (the panel's **Dataset root**
    setting, or the LeRobot home), and the dataset's own folder is
    ``base/<repo_id>``: what collect-data writes to and what the commands'
    ``--root`` names. The folder need not exist yet.

    Layouts from before the panel resolved this are kept working: when
    ``base`` is itself a dataset (every panel recording landed in the root
    folder), it is addressed as ``base.name``, the id :func:`list_datasets`
    lists it under, unless a real ``base/<base.name>`` dataset exists.
    """
    base = Path(base).expanduser()
    if repo_id == base.name and is_any_dataset_dir(base):
        child = base / repo_id
        if not is_any_dataset_dir(child):
            return base
    return base / repo_id


@dataclass
class DatasetInfo:
    """One dataset found on disk.

    ``repo_id`` is the path relative to the scanned root (the value
    collect-data recorded it under and replay-dataset addresses it by).
    ``format`` is ``lerobot`` or ``mcap``. For a LeRobot dataset,
    ``episodes`` / ``fps`` come from ``meta/info.json`` when readable; for an
    MCAP recording, ``episodes`` counts its files and ``size_bytes`` adds up
    their sizes (the frame rate is in each file, which the listing does not
    open).
    """

    repo_id: str
    root: str
    episodes: int | None
    fps: int | None
    mtime: float
    format: str = "lerobot"
    size_bytes: int | None = None


def _lerobot_info(child: Path, repo_id: str) -> DatasetInfo:
    episodes: int | None = None
    fps: int | None = None
    info_path = child / "meta" / "info.json"
    try:
        info = json.loads(info_path.read_text())
        episodes = int(info.get("total_episodes"))
        fps = int(info.get("fps"))
    except (OSError, ValueError, TypeError):
        pass
    try:
        mtime = info_path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return DatasetInfo(
        repo_id=repo_id,
        root=str(child),
        episodes=episodes,
        fps=fps,
        mtime=mtime,
    )


def _mcap_info(child: Path, repo_id: str, files: list[Path]) -> DatasetInfo:
    size = 0
    mtime = 0.0
    for path in files:
        try:
            st = path.stat()
        except OSError:
            continue
        size += st.st_size
        mtime = max(mtime, st.st_mtime)
    return DatasetInfo(
        repo_id=repo_id,
        root=str(child),
        episodes=len(files),
        fps=None,
        mtime=mtime,
        format="mcap",
        size_bytes=size,
    )


# A LeRobot dataset's own subfolders, which hold no datasets.
_LEROBOT_DATASET_DIRS = frozenset({"meta", "data", "videos", "images"})


def list_datasets(base: Path | None = None, max_depth: int = 2) -> list[DatasetInfo]:
    """Datasets under ``base`` (default: the lerobot home), newest first.

    Scans at most ``max_depth`` directory levels — repo ids are
    ``name`` or ``org/name``, so two levels cover everything collect-data
    writes — and never descends into a dataset (episode trees are large).
    MCAP recordings are listed beside LeRobot datasets, from a directory
    listing alone (no file is opened).

    A ``base`` that is itself a dataset (the layout panel recordings made
    before the panel resolved each dataset's folder under the root) is
    listed under its folder name, the id :func:`dataset_dir` resolves back
    to it, and the scan goes on below it so datasets recorded under it
    since are listed too.
    """
    root = Path(base).expanduser() if base is not None else lerobot_home()
    if not root.is_dir():
        return []

    found: list[DatasetInfo] = []
    skip: frozenset[str] = frozenset()
    if dataset_dir(root, root.name) == root:
        if is_dataset_dir(root):
            found.append(_lerobot_info(root, root.name))
            skip = _LEROBOT_DATASET_DIRS
        else:
            found.append(_mcap_info(root, root.name, mcap_episode_files(root)))

    def _scan(directory: Path, depth: int) -> None:
        try:
            children = sorted(p for p in directory.iterdir() if p.is_dir())
        except OSError:
            return
        for child in children:
            if child.name.startswith(".") or child.name == "hub":
                continue
            if depth == 1 and child.name in skip:
                continue
            repo_id = str(child.relative_to(root))
            if is_dataset_dir(child):
                found.append(_lerobot_info(child, repo_id))
                continue
            files = mcap_episode_files(child)
            if files:
                found.append(_mcap_info(child, repo_id, files))
            elif depth < max_depth:
                _scan(child, depth + 1)

    _scan(root, 1)
    found.sort(key=lambda d: d.mtime, reverse=True)
    return found
