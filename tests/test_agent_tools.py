"""The agent's tools for getting a pick right: the line-up's finger marks,
align on the wrist image, grasp from the line-up, the correction kept from
aligned picks, the jaws' learned empty reading, measure and preview; and the
visual servo's GPU environment with the provision step that builds it.

They run against the fake Teleop session and table scene of
``tests/test_agent.py``: a camera 1 m above a table, so one pixel of the
640 x 400 image is 1/600 m on the table.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import robot as agent_robot
from almond_axol.agent.robot import STANDOFF_M, AgentError, RobotTools
from almond_axol.cli import servo_gpu
from almond_axol.servo import gpu_env
from almond_axol.servo.segmenter import sam3_installed
from tests.test_agent import (
    _camera_cloud,
    _Clock,
    _FakeSession,
    _looking_down,
    _TableHub,
    _WristHub,
)

# Metres on the table per pixel of the shown image (1 m away, fx 300 on the
# half-size depth grid).
PX_M = 1.0 / 600.0
AT = np.array([0.5, 0.25, 0.2])


def _setup(
    session: _FakeSession | None = None, wrist: bool = True
) -> tuple[RobotTools, _FakeSession]:
    session = session or _FakeSession()
    cloud = _camera_cloud(_looking_down(AT, 1.0), 1.0)
    hub = _WristHub(cloud, z=0.2) if wrist else _TableHub(cloud, z=0.2)
    clock = _Clock()
    tools = RobotTools(lambda: session, hub, clock=clock, sleep=clock.sleep, grip_s=0.0)
    tools.look("overhead")
    return tools, session


def _held(session: _FakeSession, opening: float = 0.3) -> None:
    """Jaws that stop ``opening`` open: on an object 2.9 cm wide at 0.3."""
    session.measured_grip = lambda: (opening, opening)  # type: ignore[attr-defined]


# -- the line-up's marks, align and grasp ---------------------------------------


def test_the_line_up_marks_where_the_fingers_close() -> None:
    tools, _ = _setup()
    _, out = tools.line_up("overhead", 319.5, 179.5, 319.5, 219.5)
    # The fake wrist camera is the overhead camera: the marks land on the
    # two points the line-up was given.
    marks = sorted(tuple(m) for m in out["marks"])
    assert marks == [(320, 180), (320, 220)] or np.allclose(
        marks, [(319.5, 179.5), (319.5, 219.5)], atol=1.0
    )


def test_align_moves_the_gripper_across_to_points_on_the_wrist_image() -> None:
    tools, session = _setup()
    with pytest.raises(AgentError, match="isn't lined up"):
        tools.align("left", 359.5, 179.5, 359.5, 219.5)
    tools.line_up("overhead", 319.5, 179.5, 319.5, 219.5)
    first = np.asarray(session.moves[-1][1])
    # 40 pixels to the right on the wrist image: 6.7 cm along x.
    _, out = tools.align("left", 359.5, 179.5, 359.5, 219.5)
    second = np.asarray(session.moves[-1][1])
    assert np.allclose(second - first, [40 * PX_M, 0.0, 0.0], atol=2e-3)
    assert out["aligned_by_cm"][0] == pytest.approx(40 * PX_M * 100, abs=0.2)
    assert out["step"].startswith("moved 6.7 cm across")
    # Points much further off are something else than the line-up was for.
    with pytest.raises(AgentError, match="more than align moves"):
        tools.align("left", 459.5, 179.5, 459.5, 219.5)
    # Moved away since: it asks for a new line-up.
    session.tip = {"position": [0.1, 0.1, 0.5], "quaternion": [0.0, 0.0, 0.0, 1.0]}
    with pytest.raises(AgentError, match="moved since it lined up"):
        tools.align("left", 359.5, 179.5, 359.5, 219.5)


def test_grasp_goes_in_from_the_line_up_and_keeps_a_correction_that_held() -> None:
    tools, session = _setup()
    _held(session)
    with pytest.raises(AgentError, match="isn't lined up"):
        tools.grasp("left")
    for _ in range(3):
        session.moves.clear()
        tools.line_up("overhead", 319.5, 179.5, 319.5, 219.5)
        tools.align("left", 359.5, 179.5, 359.5, 219.5)
        out = tools.grasp("left")
        # Line up, line up again aligned, go in, lift.
        aligned, going_in, lifted = (np.asarray(m[1]) for m in session.moves[1:])
        assert np.allclose(going_in[:2], aligned[:2], atol=1e-6)
        assert going_in[2] < aligned[2] and lifted[2] > going_in[2]
        assert out["holding"] is True
        assert out["aligned_by_cm"][0] == pytest.approx(6.7, abs=0.2)
        assert session.grips[-1] == ("left", 0.0)
    # Three aligned picks that held agree: the next line-up starts there.
    learned = tools.learned_offset()
    assert learned is not None
    assert np.allclose(learned, [40 * PX_M, 0.0, 0.0], atol=2e-3)
    session.moves.clear()
    _, out = tools.line_up("overhead", 319.5, 179.5, 319.5, 219.5)
    assert out["kept_correction_cm"][0] == pytest.approx(6.7, abs=0.2)
    assert session.moves[0][1][0] == pytest.approx(AT[0] + 40 * PX_M, abs=2e-3)


def test_a_correction_that_missed_or_disagrees_is_not_kept(tmp_path: Path) -> None:
    tools, session = _setup()
    _held(session, opening=0.0)
    tools.line_up("overhead", 319.5, 179.5, 319.5, 219.5)
    tools.align("left", 359.5, 179.5, 359.5, 219.5)
    assert tools.grasp("left")["holding"] is False
    assert not agent_robot.OFFSETS_PATH.exists()
    # Corrections that point different ways keep nothing.
    for dx in (0.06, -0.06, 0.06):
        agent_robot._record_offset("left", "overhead", np.array([dx, 0.0, 0.0]))
    assert tools.learned_offset() is None


def test_each_arm_learns_where_its_jaws_stop_on_nothing() -> None:
    tools, session = _setup(wrist=False)
    # Closing on nothing, the Thor's parallel jaws stop 0.3 cm apart.
    _held(session, opening=0.003 / 0.095)
    tools.grip("left", 0.0)
    assert tools.empty_gap("left") == pytest.approx(0.003, abs=1e-4)
    assert tools.empty_gap("right") is None
    out = tools.pick("overhead", 299.5, 199.5, 339.5, 199.5)
    assert out["holding"] is False and "missed" in out["check"]
    # 7 mm: a thin wall, held.
    _held(session, opening=0.007 / 0.095)
    out = tools.pick("overhead", 299.5, 199.5, 339.5, 199.5)
    assert out["holding"] is True and "thin edge" in out["check"]
    # The lowest of the kept closes is the empty one.
    assert tools.empty_gap("left") == pytest.approx(0.003, abs=1e-4)
    # The right arm hasn't closed on nothing yet: it can't tell.
    _held(session, opening=0.003 / 0.095)
    out = tools.pick("overhead", 299.5, 199.5, 339.5, 199.5, arm="right")
    assert out["holding"] == "unsure"


# -- measure and preview ------------------------------------------------------------


def test_measure_places_pixels_and_says_where_they_are_from_the_fingers() -> None:
    tools, session = _setup()
    jpeg, out = tools.measure("overhead", [(289.5, 199.5), (349.5, 199.5)])
    assert jpeg[:2] == b"\xff\xd8"
    assert out["distances_cm"] == [pytest.approx(60 * PX_M * 100, abs=0.1)]
    assert out["points"][0]["point_cm"][2] == pytest.approx(20.0, abs=0.1)
    assert "from_fingers_cm" not in out["points"][0]
    # From the wrist camera, after a line-up 10 cm over the table: the
    # point under the line-up is straight below the fingertips.
    tools.line_up("overhead", 319.5, 179.5, 319.5, 219.5)
    _, out = tools.measure("left_arm", [(319.5, 199.5), (379.5, 199.5)])
    below = out["points"][0]["from_fingers_cm"]
    tips_up = STANDOFF_M - 0.005
    assert below["below_fingertips"] == pytest.approx(tips_up * 100, abs=0.3)
    assert abs(below["along_closing_line"]) < 0.3
    # 60 pixels right: 10 cm to move the gripper to have it between the fingers.
    assert out["points"][1]["move_to_center_it_cm"][0] == pytest.approx(10.0, abs=0.3)
    assert "align" in out["note"]
    with pytest.raises(AgentError, match="at least one"):
        tools.measure("overhead", [])


def test_preview_plans_without_moving() -> None:
    tools, session = _setup(wrist=False)
    jpeg, out = tools.preview_pick("overhead", 319.5, 179.5, 319.5, 219.5)
    assert session.moves == [] and session.grips == []
    assert out["ok"] is True and out["moves"] == "nothing moved"
    assert [s["stage"] for s in out["stages"]] == ["line up", "go in"]
    assert len(session.targets) == 2
    # No robot model in the fake session: no drawing, still an answer.
    assert jpeg is None
    _, out = tools.preview_move("left", 0.0, 0.0, -0.05)
    assert session.targets[-1][0] == pytest.approx([0.3, 0.2, 0.35])
    assert out["ok"] is True and session.moves == []
    # A plan that falls short says why, and still moves nothing.
    short, _ = _setup(_FakeSession(short=True), wrist=False)
    _, out = short.preview_point("overhead", 319.5, 199.5)
    assert out["ok"] is False and "reach" in out["stages"][0]["why"]


# -- the servo's GPU environment ---------------------------------------------------


def _gpu_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = tmp_path / "lib" / version / "site-packages"
    monkeypatch.setenv(gpu_env.GPU_ENV_VAR, str(tmp_path))
    return site


def test_the_gpu_environment_goes_first_in_the_tracker_process_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = _gpu_env(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    # Not built: nothing changes.
    assert gpu_env.site_packages() is None and not gpu_env.activate()
    (site / "torch").mkdir(parents=True)
    (site / "transformers").mkdir()
    assert gpu_env.site_packages() == site
    assert sam3_installed()
    assert gpu_env.activate() and sys.path[0] == str(site)
    # Once torch has loaded (serve's CPU build), it is too late to switch.
    monkeypatch.setitem(sys.modules, "torch", object())
    assert not gpu_env.activate()


def test_servo_gpu_runs_only_on_jetpack_7(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    release = tmp_path / "nv_tegra_release"
    release.write_text("# R39 (release), REVISION: 2.0, GCID: 1, BOARD: generic\n")
    assert servo_gpu.l4t_major(release) == 39
    release.write_text("# R36 (release), REVISION: 4.3\n")
    assert servo_gpu.l4t_major(release) == 36
    assert servo_gpu.l4t_major(tmp_path / "missing") is None

    monkeypatch.setattr(servo_gpu.sys, "platform", "linux")
    monkeypatch.setattr(servo_gpu.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(servo_gpu, "l4t_major", lambda: 36)
    assert "older than 7" in (servo_gpu.supported() or "")
    monkeypatch.setattr(servo_gpu, "l4t_major", lambda: 39)
    assert servo_gpu.supported() is None
    monkeypatch.setenv(servo_gpu.OFFLINE_ENV, "/tmp/bundle")
    assert "offline" in (servo_gpu.supported() or "")
    servo_gpu.run()
    assert "skipped (installing from an offline bundle)" in capsys.readouterr().out


def test_servo_gpu_builds_the_environment_at_the_tool_environments_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(gpu_env.GPU_ENV_VAR, str(tmp_path / "env"))
    monkeypatch.setattr(servo_gpu, "supported", lambda: None)
    versions = {"torch": "2.10.0+cpu", "torchvision": "0.25.0"}
    monkeypatch.setattr(servo_gpu, "_pkg_version", lambda name: versions[name])
    assert servo_gpu.wanted() == ("2.10.0+cu130", "0.25.0+cu130")
    freeze = "\n".join(
        [
            "numpy==2.2.6",
            "torch==2.10.0",
            "nvidia-cublas==13.1.0.3",
            "huggingface-hub==1.33.0",
            "almond-axol @ git+https://github.com/almond-bot/axol@abc",
            "-e /src/thing",
        ]
    )
    ran: list[list[str]] = []
    checks = iter([False, True])

    def fake_run(command: list[str], **kw: Any) -> Any:
        ran.append(list(command))
        if command[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(command, 0, stdout=freeze)
        if "-c" in command:
            pins = Path(command[command.index("-c") + 1]).read_text()
            assert pins.split() == ["numpy==2.2.6", "huggingface-hub==1.33.0"]
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(servo_gpu.subprocess, "run", fake_run)
    monkeypatch.setattr(servo_gpu, "current", lambda env, torch: next(checks))
    monkeypatch.setattr(servo_gpu.shutil, "which", lambda name: "/usr/bin/uv")
    servo_gpu.run()
    venv, install = ran[1], ran[2]
    assert venv[:3] == ["uv", "venv", "--clear"] and venv[-1] == str(tmp_path / "env")
    assert "torch==2.10.0+cu130" in install and "torchvision==0.25.0+cu130" in install
    assert servo_gpu._CUDA_INDEX in install and servo_gpu._TRANSFORMERS in install
    # Already current: nothing runs.
    ran.clear()
    monkeypatch.setattr(servo_gpu, "current", lambda env, torch: True)
    servo_gpu.run()
    assert ran == []
    # Installed but CUDA doesn't work there: the step fails.
    monkeypatch.setattr(servo_gpu, "current", lambda env, torch: False)
    with pytest.raises(RuntimeError, match="can't use the GPU"):
        servo_gpu.run()


# -- the chat's tools ---------------------------------------------------------------


def test_the_chat_runs_align_measure_and_preview_and_shows_their_images(
    tmp_path: Path,
) -> None:
    import asyncio
    import json

    from almond_axol.agent.chat import server_tools
    from tests.test_agent import _chat

    tools, session = _setup()
    chat = _chat(tmp_path, tools)
    by_name = {t.name: t for t in server_tools(chat)}

    def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return asyncio.run(by_name[name].handler(args))

    out = call("align", {"arm": "left", "x1": 1, "y1": 1, "x2": 2, "y2": 2})
    assert out.get("is_error") and "isn't lined up" in out["content"][0]["text"]
    call("line_up", {"camera": "overhead", "x1": 319.5, "y1": 179.5,
                     "x2": 319.5, "y2": 219.5})  # fmt: skip
    out = call("align", {"arm": "left", "x1": 359.5, "y1": 179.5,
                         "x2": 359.5, "y2": 219.5})  # fmt: skip
    kinds = [c["type"] for c in out["content"]]
    assert kinds == ["image", "text"]
    assert json.loads(out["content"][1]["text"])["aligned_by_cm"][0] > 6
    out = call("measure", {"camera": "overhead", "points": [[300, 200], [340, 200]]})
    assert json.loads(out["content"][-1]["text"])["distances_cm"][0] > 6
    moves = len(session.moves)
    out = call("preview", {"action": "move_gripper", "arm": "left", "dz_cm": -5})
    info = json.loads(out["content"][-1]["text"])
    assert info["moves"] == "nothing moved" and len(session.moves) == moves
    out = call("preview", {"action": "pick", "camera": "overhead"})
    assert out.get("is_error") and "pick needs x1" in out["content"][0]["text"]


def test_servo_gpu_leaves_the_environment_readable_by_every_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import stat

    from almond_axol.utils import shared_install

    env = tmp_path / "env"
    (env / "lib").mkdir(parents=True)
    (env / "lib" / "torch.so").write_text("")
    os.chmod(env / "lib" / "torch.so", 0o640)
    os.chmod(env / "lib", 0o750)
    monkeypatch.setattr(shared_install.os, "geteuid", lambda: 0)
    assert shared_install.share_tree(env) >= 2
    assert stat.S_IMODE((env / "lib").stat().st_mode) & 0o005 == 0o005
    assert stat.S_IMODE((env / "lib" / "torch.so").stat().st_mode) & 0o004
    # Not root: nothing changes.
    monkeypatch.setattr(shared_install.os, "geteuid", lambda: 1000)
    assert shared_install.share_tree(env) == 0
