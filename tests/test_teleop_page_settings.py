"""The Teleop page's Robot tab and the settings it saves.

The page offers a short list of saved settings by key. The list lives in the
web app and the settings live in ``serve/settings.py``. These tests keep the
two in step, so the robot's mount, Jelly, gripper and wrist camera can still
be chosen from the page.
"""

from __future__ import annotations

import re
from pathlib import Path

from almond_axol.constants import (
    GRIPPER_TYPES,
    JELLY_DESIGNS,
    MOUNTS,
    WRIST_CAMERAS,
    AxolModel,
)
from almond_axol.serve.settings import SETTINGS, SettingsStore
from almond_axol.settings import resolve_robot_model

PAGE = (
    Path(__file__).resolve().parents[1]
    / "web/agent/src/components/teleop/teleop-settings.tsx"
)
# What the page can draw: a switch, a menu, a slider or a number.
DRAWN = {"boolean", "select", "number"}
BY_KEY = {
    setting.key: setting for category in SETTINGS for setting in category.settings
}


def _page_keys() -> list[str]:
    block = re.search(
        r"ROBOT_SETTING_KEYS = \[(.*?)\] as const", PAGE.read_text(), re.DOTALL
    )
    assert block, "the page no longer lists its robot settings"
    return re.findall(r'"([^"]+)"', block.group(1))


def test_every_setting_the_page_offers_is_one_it_can_draw() -> None:
    keys = _page_keys()
    assert keys
    for key in keys:
        assert key in BY_KEY, f"the page offers {key}, which is not a setting"
        setting = BY_KEY[key]
        assert setting.type in DRAWN, f"the page can't draw {key} ({setting.type})"
        if setting.type == "select":
            assert setting.options, f"{key} has nothing to choose from"


def test_the_page_offers_each_choice_of_robot() -> None:
    keys = _page_keys()
    choices = {
        "kinematics.mount": tuple(mount.value for mount in MOUNTS),
        "jelly.design": JELLY_DESIGNS,
        "axol.gripper": GRIPPER_TYPES,
        "axol.wrist_camera": WRIST_CAMERAS,
    }
    for key, options in choices.items():
        assert key in keys, f"the page no longer offers {key}"
        assert tuple(BY_KEY[key].options) == tuple(options)
    # The parts of Jelly that Teleop drives are switches on the same tab.
    assert {"jelly.wheels", "jelly.lift"} <= set(keys)


def test_a_chosen_robot_is_saved_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    chosen = {
        "kinematics.mount": "owl",
        "jelly.design": "v2",
        "axol.gripper": "parallel",
        "axol.wrist_camera": "zed_x_nano",
    }
    saved = SettingsStore(path).update(values=chosen)
    assert {key: saved["values"][key] for key in chosen} == chosen
    # A restart of the software reads the same choice from the file.
    store = SettingsStore(path)
    again = store.snapshot()["values"]
    assert {key: again[key] for key in chosen} == chosen
    # Without Jelly the robot is the chosen mount; with Jelly it is Axol on Jelly.
    assert resolve_robot_model(jelly_enabled=False, store=store) is AxolModel.OWL
    assert resolve_robot_model(jelly_enabled=True, store=store) is AxolModel.MOBILE
