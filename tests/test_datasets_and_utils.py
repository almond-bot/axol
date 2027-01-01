from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from almond_axol.recording.cartesian_frame import (
    CARTESIAN_FRAME_ID,
    write_cartesian_frame_marker,
)
from almond_axol.recording.datasets import (
    dataset_dir,
    is_dataset_dir,
    lerobot_home,
    list_datasets,
)
from almond_axol.utils import adb
from almond_axol.utils.dotenv import _find_upwards, _parse, load_local_env


def _dataset(root: Path, repo_id: str, episodes: int, fps: int) -> Path:
    path = root / repo_id
    (path / "meta").mkdir(parents=True)
    (path / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": episodes, "fps": fps})
    )
    return path


def test_dataset_discovery_reads_metadata_and_skips_hidden(tmp_path: Path) -> None:
    first = _dataset(tmp_path, "org/first", 3, 30)
    second = _dataset(tmp_path, "second", 7, 60)
    hidden = _dataset(tmp_path, ".hidden/data", 1, 10)
    os.utime(first / "meta" / "info.json", (1, 1))
    os.utime(second / "meta" / "info.json", (2, 2))

    datasets = list_datasets(tmp_path)

    assert [d.repo_id for d in datasets] == ["second", "org/first"]
    assert datasets[0].episodes == 7
    assert datasets[0].fps == 60
    assert is_dataset_dir(first)
    assert hidden not in [Path(d.root) for d in datasets]


def test_dataset_dir_is_the_repo_id_under_the_root(tmp_path: Path) -> None:
    # The root holds datasets; each one's folder is ``<root>/<repo_id>``,
    # whether or not it exists yet.
    assert dataset_dir(tmp_path, "somm/pour") == tmp_path / "somm" / "pour"
    assert dataset_dir(tmp_path, "pour") == tmp_path / "pour"
    assert dataset_dir(Path("~/datasets"), "x") == Path("~/datasets").expanduser() / "x"
    # The root's own name is an ordinary repo id while the root holds datasets.
    assert dataset_dir(tmp_path, tmp_path.name) == tmp_path / tmp_path.name


def test_a_root_that_is_itself_a_dataset_is_listed_and_resolved(tmp_path: Path) -> None:
    # The layout panel recordings left before the panel resolved each
    # dataset's folder: the configured root is one dataset. It is listed
    # under its folder name and that name resolves back to it; other repo
    # ids still get their own folders under it, and are listed too.
    root = tmp_path / "lerobot"
    _dataset(tmp_path, "lerobot", 4, 30)
    for name in ("data/chunk-000", "videos/chunk-000/observation.images.top", "images"):
        (root / name).mkdir(parents=True)
    newer = _dataset(root, "somm/stir", 2, 30)
    # Repo ids that share a name with the dataset's own folders are found too.
    named_images = _dataset(root, "images", 1, 30)
    under_data = _dataset(root, "data/take", 1, 30)
    os.utime(root / "meta" / "info.json", (1, 1))
    os.utime(newer / "meta" / "info.json", (2, 2))
    os.utime(named_images / "meta" / "info.json", (3, 3))
    os.utime(under_data / "meta" / "info.json", (4, 4))

    datasets = list_datasets(root)

    assert [(d.repo_id, d.root) for d in datasets] == [
        ("data/take", str(under_data)),
        ("images", str(named_images)),
        ("somm/stir", str(newer)),
        ("lerobot", str(root)),
    ]
    assert datasets[3].episodes == 4
    assert dataset_dir(root, "lerobot") == root
    assert dataset_dir(root, "somm/stir") == newer
    assert dataset_dir(root, "somm/pour") == root / "somm" / "pour"

    # A real ``<root>/lerobot`` dataset takes the name; the root steps aside.
    child = _dataset(root, "lerobot", 1, 30)
    assert dataset_dir(root, "lerobot") == child
    assert [d.root for d in list_datasets(root) if d.repo_id == "lerobot"] == [
        str(child)
    ]


def test_a_root_with_no_name_is_never_listed_as_a_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # ``Path(".").name`` is "": a plain folder scanned as ``.`` must not show
    # up as a nameless dataset, and a dataset scanned as ``.`` is addressed
    # by nothing the panel could send back.
    monkeypatch.chdir(tmp_path)
    inside = _dataset(tmp_path, "org/ds", 1, 30)

    assert [(d.repo_id, d.root) for d in list_datasets(Path("."))] == [
        ("org/ds", str(Path("org/ds")))
    ]
    assert inside.is_dir()
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text("{}")
    assert [d.repo_id for d in list_datasets(Path("."))] == ["org/ds"]


def test_an_mcap_root_that_is_itself_a_recording_resolves(tmp_path: Path) -> None:
    root = tmp_path / "takes"
    root.mkdir()
    # A take still being written does not make the folder a recording.
    (root / "episode_000000.mcap.partial").write_bytes(b"x")
    assert dataset_dir(root, "takes") == root / "takes"

    (root / "episode_000000.mcap").write_bytes(b"x")
    assert dataset_dir(root, "takes") == root
    assert dataset_dir(root, "somm/pour") == root / "somm" / "pour"

    # A real ``<root>/takes`` recording takes the name; the root steps aside.
    child = root / "takes"
    child.mkdir()
    (child / "episode_000000.mcap").write_bytes(b"y")
    assert dataset_dir(root, "takes") == child

    # The listing covers LeRobot datasets only.
    assert list_datasets(root) == []


def test_lerobot_home_honors_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("HF_LEROBOT_HOME", raising=False)
    assert lerobot_home() == tmp_path / "hf" / "lerobot"
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "custom"))
    assert lerobot_home() == tmp_path / "custom"


def test_cartesian_frame_marker_is_atomic_metadata(tmp_path: Path) -> None:
    (tmp_path / "meta").mkdir()
    write_cartesian_frame_marker(tmp_path, migration={"source": "legacy"})

    marker = json.loads((tmp_path / "meta" / "axol.json").read_text())
    assert marker["cartesian_pose_frame"] == CARTESIAN_FRAME_ID
    assert marker["migration"] == {"source": "legacy"}
    assert not (tmp_path / "meta" / ".axol.json.tmp").exists()


def test_dotenv_parsing_precedence_and_real_env_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "project"
    nested = parent / "a" / "b"
    nested.mkdir(parents=True)
    (parent / ".env").write_text("PLAIN=base\nexport QUOTED='hello world'\nBAD\n")
    (parent / ".env.local").write_text('PLAIN=local\nEXTRA="yes"\n')
    monkeypatch.setenv("PLAIN", "process")
    monkeypatch.delenv("QUOTED", raising=False)
    monkeypatch.delenv("EXTRA", raising=False)

    assert _parse(parent / ".env") == {"PLAIN": "base", "QUOTED": "hello world"}
    assert _find_upwards(".env", nested) == parent / ".env"
    load_local_env(nested)
    assert os.environ["PLAIN"] == "process"
    assert os.environ["QUOTED"] == "hello world"
    assert os.environ["EXTRA"] == "yes"


def test_adb_status_ready_contract() -> None:
    assert adb.AdbStatus(True, "quest", "device", True).ready
    assert not adb.AdbStatus(True, "quest", "unauthorized", True).ready
    assert not adb.AdbStatus(False, None, "none", False).ready
