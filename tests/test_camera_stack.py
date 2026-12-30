"""camera_stack.reset: restart the ZED X camera stack only where it can."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from almond_axol.video import camera_stack


class _Run:
    def __init__(self, fail: set[tuple[str, ...]] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail = fail or set()

    def __call__(self, cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess:
        self.calls.append(list(cmd))
        code = 1 if tuple(cmd) in self.fail else 0
        return subprocess.CompletedProcess(cmd, code, stdout="", stderr="boom")


@pytest.fixture(autouse=True)
def _systemctl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(camera_stack.shutil, "which", lambda _name: "/bin/systemctl")


def test_as_root_it_restarts_argus_then_the_zed_x_daemon() -> None:
    run = _Run()
    assert camera_stack.reset(run=run, euid=lambda: 0) is True
    assert run.calls == [
        ["systemctl", "cat", "zed_x_daemon.service"],
        ["systemctl", "restart", "nvargus-daemon.service"],
        ["systemctl", "restart", "zed_x_daemon.service"],
    ]


def test_without_root_it_restarts_nothing() -> None:
    run = _Run()
    assert camera_stack.reset(run=run, euid=lambda: 1000) is False
    assert all(cmd[1] != "restart" for cmd in run.calls)


def test_a_host_without_the_zed_x_daemon_restarts_nothing() -> None:
    run = _Run(fail={("systemctl", "cat", "zed_x_daemon.service")})
    assert camera_stack.reset(run=run, euid=lambda: 0) is False
    assert run.calls == [["systemctl", "cat", "zed_x_daemon.service"]]


def test_a_failed_restart_stops_there() -> None:
    run = _Run(fail={("systemctl", "restart", "nvargus-daemon.service")})
    assert camera_stack.reset(run=run, euid=lambda: 0) is False
    assert ["systemctl", "restart", "zed_x_daemon.service"] not in run.calls


def test_a_host_without_systemd_restarts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(camera_stack.shutil, "which", lambda _name: None)
    run = _Run()
    assert camera_stack.reset(run=run, euid=lambda: 0) is False
    assert run.calls == []
