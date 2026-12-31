from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from almond_axol.serve import update


class _Dist:
    def __init__(self, direct_url: str | None, version: str = "1.2.3") -> None:
        self._direct_url = direct_url
        self.version = version

    def read_text(self, name: str) -> str | None:
        assert name == "direct_url.json"
        return self._direct_url


class _AsyncProc:
    """A finished subprocess; update steps get its output in their log file."""

    pid = 4242

    def __init__(self, output: bytes = b"", returncode: int = 0, **spawn) -> None:
        self.output = output
        self.returncode = returncode
        sink = spawn.get("stdout")
        if hasattr(sink, "write"):
            sink.write(output)

    async def communicate(self):
        return self.output, b""

    async def wait(self):
        return self.returncode


@pytest.fixture(autouse=True)
def _step_logs(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(update, "_LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(update, "_LOG_FALLBACK_DIR", tmp_path / "fallback")


def test_version_and_install_metadata(monkeypatch) -> None:
    assert update.parse_version("v1.2.30") == (1, 2, 30)
    assert update.parse_version("1.0") == (1, 0)
    assert update.parse_version("v1.0-rc1") is None

    vcs = json.dumps(
        {
            "url": "git+https://example.test/project.git",
            "vcs_info": {"commit_id": "abc123"},
        }
    )
    monkeypatch.setattr(update, "distribution", lambda name: _Dist(vcs, "2.0"))
    assert update.installed_origin() == (
        "https://example.test/project.git",
        "abc123",
    )
    assert not update.installed_from_index()
    assert update.installed_version() == "2.0"

    monkeypatch.setattr(update, "distribution", lambda name: _Dist(None))
    assert update.installed_origin() is None
    assert update.installed_from_index()

    monkeypatch.setattr(update, "distribution", lambda name: _Dist("not json"))
    assert update.installed_origin() is None

    def missing(name):
        raise update.PackageNotFoundError(name)

    monkeypatch.setattr(update, "distribution", missing)
    assert update.installed_origin() is None
    assert not update.installed_from_index()
    assert update.installed_version() is None


def test_git_helper_and_checkout_commit(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        update.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=b"output\n"),
    )
    assert update._git(tmp_path, "status") == b"output\n"
    monkeypatch.setattr(
        update.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=b"bad"),
    )
    assert update._git(tmp_path, "status") is None

    def explode(*args, **kwargs):
        raise OSError("git missing")

    monkeypatch.setattr(update.subprocess, "run", explode)
    assert update._git(tmp_path, "status") is None

    monkeypatch.setattr(update, "installed_origin", lambda: ("url", "pinned"))
    assert update.installed_commit() == "pinned"

    monkeypatch.setattr(update, "installed_origin", lambda: None)
    fake_module = tmp_path / "pkg" / "serve" / "update.py"
    fake_module.parent.mkdir(parents=True)
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(update, "__file__", str(fake_module))
    outputs = iter([b"deadbeef\n", b" M file\n", b"diff bytes"])
    monkeypatch.setattr(update, "_git", lambda *args: next(outputs))
    digest = hashlib.sha256(b" M file\n" + b"diff bytes").hexdigest()[:8]
    assert update.installed_commit() == f"deadbeef-dirty.{digest}"


def _updater(
    monkeypatch,
    *,
    idle: bool = True,
    index: bool = True,
    channel: str = "release",
    branch: str | None = None,
    origin: tuple[str, str] | None = None,
):
    if branch is None and channel == "main":
        branch = "main"
    monkeypatch.setattr(update, "installed_origin", lambda: origin)
    monkeypatch.setattr(update, "installed_channel", lambda: channel)
    monkeypatch.setattr(update, "installed_branch", lambda: branch)
    monkeypatch.setattr(update, "installed_from_index", lambda: index)
    monkeypatch.setattr(update, "installed_version", lambda: "1.0.0")
    monkeypatch.setattr(update, "installed_commit", lambda: "commit")
    monkeypatch.setattr(update.shutil, "which", lambda name: f"/bin/{name}")
    # No network: the newest release's list of safety fixes is empty unless a
    # test says otherwise.
    monkeypatch.setattr(update.safety_fixes, "fetch", lambda url, ref, **kw: [])
    return update.SelfUpdater(lambda: idle)


def test_remote_release_resolution_and_status(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        tag_output = (
            b"a refs/tags/v1.2.0\n"
            b"b refs/tags/v2.0.0^{}\n"
            b"c refs/tags/not-a-release\n"
            b"malformed\n"
        )

        async def spawn(*args, **kwargs):
            return _AsyncProc(tag_output, **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        assert await updater._resolve_latest_release("origin") == ("v2.0.0", "2.0.0")
        await updater.refresh_remote()
        status = await updater.status(force=True)
        assert status["enabled"] is True
        assert status["version"] == "1.0.0"
        assert status["remoteVersion"] == "2.0.0"
        assert status["updateAvailable"] is True
        assert status["idle"] is True

        async def bad_spawn(*args, **kwargs):
            return _AsyncProc(b"", returncode=2, **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", bad_spawn)
        assert await updater._resolve_latest_release("origin") is None

        async def missing_spawn(*args, **kwargs):
            raise OSError("missing")

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", missing_spawn)
        assert await updater._resolve_latest_release("origin") is None

    asyncio.run(exercise())


def test_safety_fixes_in_newer_releases_are_reported(monkeypatch, caplog) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        tag_output = b"a refs/tags/v1.0.0\nb refs/tags/v2.0.0\nc refs/heads/main\n"

        async def spawn(*args, **kwargs):
            return _AsyncProc(tag_output, **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        fetches: list[tuple[str, str]] = []
        fix = update.safety_fixes.SafetyFix

        def fetch(url, ref, **kwargs):
            fetches.append((url, ref))
            return [
                fix("0.9.0", "Already fixed here.", "Nothing to do."),
                fix("1.5.0", "The lift could twist.", "Don't use the lift.", 563),
                fix("2.1.0", "Not released yet.", "Wait."),
            ]

        monkeypatch.setattr(update.safety_fixes, "fetch", fetch)
        with caplog.at_level("WARNING", logger=update.__name__):
            status = await updater.status(force=True)
        # Fetched from the canonical repository at the newest release's tag.
        assert fetches == [("https://github.com/almond-bot/axol", "v2.0.0")]
        assert status["remoteVersion"] == "2.0.0"
        assert status["safetyFixes"] == [
            {
                "version": "1.5.0",
                "title": "The lift could twist.",
                "action": "Don't use the lift.",
                "pr": 563,
                "url": "https://github.com/almond-bot/axol/releases/tag/v1.5.0",
            }
        ]
        assert [f.pr for f in updater.safety_fixes] == [563]
        assert any("missing a safety fix" in r.message for r in caplog.records)
        assert any("v1.5.0: The lift could twist." in r.message for r in caplog.records)

        # Once per release: another refresh doesn't fetch or log again.
        caplog.clear()
        await updater.refresh_remote()
        assert len(fetches) == 1
        assert not caplog.records

        # A newer release found later is fetched again; an install that is
        # up to date clears the list without a fetch.
        tag_output = b"a refs/tags/v3.0.0\n"
        await updater.refresh_remote()
        assert fetches[-1] == ("https://github.com/almond-bot/axol", "v3.0.0")
        monkeypatch.setattr(updater, "_version", "3.0.0")
        updater._safety_for = None
        await updater.refresh_remote()
        assert len(fetches) == 2
        assert updater.safety_fixes == []

    asyncio.run(exercise())


def test_safety_fix_fetch_failures_retry_later(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        updater._remote_tag, updater._remote_version = "v2.0.0", "2.0.0"
        fetches: list[str] = []
        answer: list | None = None

        def fetch(url, ref, **kwargs):
            fetches.append(ref)
            return answer

        monkeypatch.setattr(update.safety_fixes, "fetch", fetch)
        await updater._refresh_safety()
        assert fetches == ["v2.0.0"] and updater.safety_fixes == []
        # Not retried within the backoff window, then retried.
        await updater._refresh_safety()
        assert fetches == ["v2.0.0"]
        updater._safety_checked_at -= update._SAFETY_RETRY_S + 1
        answer = [update.safety_fixes.SafetyFix("1.1.0", "Bad.", "Careful.")]
        await updater._refresh_safety()
        assert fetches == ["v2.0.0", "v2.0.0"]
        assert [f.version for f in updater.safety_fixes] == ["1.1.0"]

        # A repository with no raw file URL is never fetched.
        other = _updater(monkeypatch, origin=("https://gitlab.example/axol.git", "abc"))
        other._remote_tag, other._remote_version = "v2.0.0", "2.0.0"
        monkeypatch.setattr(update.safety_fixes, "fetch", fetch)
        await other._refresh_safety()
        assert fetches == ["v2.0.0", "v2.0.0"]
        assert other._safety_for == "2.0.0"

        # Nothing to do before the newest release is known.
        fresh = _updater(monkeypatch)
        monkeypatch.setattr(update.safety_fixes, "fetch", fetch)
        await fresh._refresh_safety()
        assert fetches == ["v2.0.0", "v2.0.0"]

    asyncio.run(exercise())


def test_safety_fetch_overtaken_by_a_newer_release_is_not_cached(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        updater._remote_tag, updater._remote_version = "v2.0.0", "2.0.0"
        fetches: list[str] = []

        def fetch(url, ref, **kwargs):
            fetches.append(ref)
            if ref == "v2.0.0":
                # A concurrent refresh finds v3.0.0 while this fetch runs.
                updater._remote_tag, updater._remote_version = "v3.0.0", "3.0.0"
                return [update.safety_fixes.SafetyFix("1.5.0", "Old list.", "Wait.")]
            return [update.safety_fixes.SafetyFix("2.5.0", "New list.", "Wait.")]

        monkeypatch.setattr(update.safety_fixes, "fetch", fetch)
        await updater._refresh_safety()
        assert fetches == ["v2.0.0"]
        assert updater._safety_for is None
        assert updater.safety_fixes == []
        # The next refresh fetches the newer release's list right away.
        await updater._refresh_safety()
        assert fetches == ["v2.0.0", "v3.0.0"]
        assert updater._safety_for == "3.0.0"
        assert [f.version for f in updater.safety_fixes] == ["2.5.0"]

    asyncio.run(exercise())


def test_concurrent_safety_refreshes_share_one_fetch(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        updater._remote_tag, updater._remote_version = "v2.0.0", "2.0.0"
        fetches: list[str] = []

        def fetch(url, ref, **kwargs):
            fetches.append(ref)
            time.sleep(0.05)
            return [update.safety_fixes.SafetyFix("1.5.0", "Slow list.", "Wait.")]

        monkeypatch.setattr(update.safety_fixes, "fetch", fetch)
        # A forced status check during the background fetch waits for it.
        await asyncio.gather(updater._refresh_safety(), updater._refresh_safety())
        assert fetches == ["v2.0.0"]
        assert [f.version for f in updater.safety_fixes] == ["1.5.0"]

    asyncio.run(exercise())


def test_release_install_without_uv_still_refreshes(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        monkeypatch.setattr(update.shutil, "which", lambda name: None)
        assert not updater.enabled
        calls: list[str] = []

        async def refreshed() -> None:
            calls.append("refresh")

        updater.refresh_remote = refreshed  # type: ignore[method-assign]
        updater._schedule_remote_refresh()
        assert updater._remote_task is not None
        await updater._remote_task
        assert calls == ["refresh"]

        # A dev checkout still never spawns the check.
        dev = _updater(monkeypatch, index=False)
        dev._schedule_remote_refresh()
        assert dev._remote_task is None

    asyncio.run(exercise())


def test_latest_release_and_repo_url(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch, index=False)
        assert updater.repo_url == "https://github.com/almond-bot/axol"
        seen: list[tuple] = []

        async def spawn(*args, **kwargs):
            seen.append(args)
            return _AsyncProc(b"a refs/tags/v1.2.3\n", **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        # Read-only and available to a dev checkout too.
        assert await updater.latest_release() == ("v1.2.3", "1.2.3")
        assert seen[0][:3] == ("git", "ls-remote", "https://github.com/almond-bot/axol")
        assert updater._remote_version is None

        forked = _updater(
            monkeypatch, origin=("https://github.com/fork/axol.git", "abc")
        )
        assert forked.repo_url == "https://github.com/fork/axol.git"

    asyncio.run(exercise())


def test_start_guards_and_debounced_refresh(monkeypatch) -> None:
    async def exercise() -> None:
        disabled = _updater(monkeypatch, index=False)
        assert disabled.start() == (False, "not a release install")

        updater = _updater(monkeypatch)
        assert updater.start() == (False, "no update available")
        updater._remote_tag = "v2.0.0"
        updater._remote_version = "2.0.0"
        updater._state = "updating"
        assert updater.start() == (False, "an update is already in progress")

        busy = update.SelfUpdater(lambda: False)
        busy._remote_tag = "v2.0.0"
        busy._remote_version = "2.0.0"
        assert busy.start() == (
            False,
            "server is busy; stop the running operation first",
        )

        calls: list[str] = []

        async def refreshed() -> None:
            calls.append("refresh")

        updater._state = "idle"
        updater.refresh_remote = refreshed  # type: ignore[method-assign]
        updater._remote_checked_at = 0
        updater._schedule_remote_refresh()
        assert updater._remote_task is not None
        await updater._remote_task
        assert calls == ["refresh"]
        updater._remote_checked_at = update.time.monotonic()
        updater._schedule_remote_refresh()
        assert calls == ["refresh"]

    asyncio.run(exercise())


def test_successful_update_and_provision(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        updater._remote_tag = "v2.0.0"
        updater._remote_version = "2.0.0"
        commands: list[tuple[str, ...]] = []

        async def spawn(*args, **kwargs):
            commands.append(args)
            return _AsyncProc(b"done", **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        exits: list[int] = []
        monkeypatch.setattr(update.os, "_exit", exits.append)
        await updater._run_update()
        assert commands[0][-1] == "almond-axol[lerobot,sim]==2.0.0"
        assert commands[0][-3:-1] == ("--reinstall-package", "almond-axol")
        # The post-reinstall provision is strict: the realtime core must be
        # current before the service restarts onto the new code.
        assert commands[1] == ("/bin/axol", "provision", "--no-reboot", "--require-rt")
        assert updater._phase == "restarting"
        assert updater._restart_pending
        assert exits == [0]

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("missing", "could not run uv"),
        ("returncode", "uv tool install failed: last line"),
    ],
)
def test_update_failures(monkeypatch, failure: str, message: str) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        updater._remote_tag = "v2.0.0"
        updater._remote_version = "2.0.0"

        async def spawn(*args, **kwargs):
            if failure == "missing":
                raise OSError("not found")
            return _AsyncProc(b"first\nlast line", returncode=1, **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        await updater._run_update()
        assert updater._state == "error"
        assert message in (updater._error or "")
        assert updater._phase is None

    asyncio.run(exercise())


def test_provision_failure_names_the_failed_step(monkeypatch) -> None:
    # A failed post-upgrade provision must surface the step `axol provision`
    # reported, not blame axol-rt when (say) the ZED driver pin was the culprit.
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        updater._remote_tag = "v2.0.0"
        updater._remote_version = "2.0.0"
        tail = (
            b"Provisioning failed for: ZED Box camera driver (zed.driver). "
            b"See the log above, repair the host, and retry."
        )

        async def spawn(*args, **kwargs):
            if args[1] == "provision":
                return _AsyncProc(b"log line\n" + tail, returncode=1, **kwargs)
            return _AsyncProc(b"done", **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        await updater._run_update()
        assert updater._state == "error"
        assert "zed.driver" in (updater._error or "")
        assert "axol-rt" not in (updater._error or "")

    asyncio.run(exercise())


def test_provision_once_and_failure_paths(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        tasks: list[object] = []

        def capture(coro, **kwargs):
            tasks.append(coro)
            coro.close()
            return SimpleNamespace()

        monkeypatch.setattr(update.asyncio, "create_task", capture)
        updater.ensure_provisioned()
        updater.ensure_provisioned()
        assert len(tasks) == 1

        monkeypatch.setattr(update.shutil, "which", lambda name: None)
        assert not await updater._provision()

        monkeypatch.setattr(update.shutil, "which", lambda name: "/bin/axol")

        async def failed(*args, **kwargs):
            return _AsyncProc(b"bad provision", returncode=1, **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", failed)
        assert not await updater._provision()

        async def missing(*args, **kwargs):
            raise OSError("gone")

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", missing)
        assert not await updater._provision()

        commands: list[tuple[str, ...]] = []

        async def ok(*args, **kwargs):
            commands.append(args)
            return _AsyncProc(b"done", **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", ok)
        assert await updater._provision()
        assert await updater._provision(require_rt=True)
        assert commands == [
            ("/bin/axol", "provision", "--no-reboot"),
            ("/bin/axol", "provision", "--no-reboot", "--require-rt"),
        ]

    asyncio.run(exercise())


def _ok_spawn(*args, **kwargs):
    async def spawn(*a, **kwargs):
        return _AsyncProc(b"done", **kwargs)

    return spawn


@pytest.mark.parametrize(("rebooted", "exits_expected"), [(True, []), (False, [0])])
def test_update_reboots_instead_of_restarting_when_required(
    monkeypatch, rebooted: bool, exits_expected: list[int]
) -> None:
    # A new camera driver only loads at boot: the update ends in a host reboot
    # (under the same idle gate). If the loop guard refuses it, the service
    # still restarts onto the new code.
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        updater._remote_tag = "v2.0.0"
        updater._remote_version = "2.0.0"
        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", _ok_spawn())
        monkeypatch.setattr(update.reboot, "pending", lambda: ["driver"])
        calls: list[list[str]] = []

        def reboot_host(reasons):
            calls.append(reasons)
            return rebooted

        monkeypatch.setattr(update.reboot, "reboot_host", reboot_host)
        exits: list[int] = []
        monkeypatch.setattr(update.os, "_exit", exits.append)
        await updater._run_update()
        assert calls == [["driver"]]
        assert exits == exits_expected
        assert not updater._restart_pending

    asyncio.run(exercise())


def test_startup_heal_reboots_but_never_restart_loops(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", _ok_spawn())
        monkeypatch.setattr(update.reboot, "pending", lambda: ["driver"])
        calls: list[list[str]] = []

        def refused(reasons):
            calls.append(reasons)
            return False

        monkeypatch.setattr(update.reboot, "reboot_host", refused)
        exits: list[int] = []
        monkeypatch.setattr(update.os, "_exit", exits.append)
        await updater._provision_on_startup()
        # The reboot was attempted; refused, it must not fall back to a
        # service restart (that would rerun this heal on every start).
        assert calls == [["driver"]]
        assert exits == []
        assert updater._phase is None

    asyncio.run(exercise())


def test_busy_server_defers_the_reboot(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch, idle=False)
        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", _ok_spawn())
        monkeypatch.setattr(update.reboot, "pending", lambda: ["driver"])
        calls: list[list[str]] = []
        monkeypatch.setattr(
            update.reboot, "reboot_host", lambda reasons: calls.append(reasons)
        )
        await updater._provision_on_startup()
        assert calls == []
        assert updater._restart_pending

    asyncio.run(exercise())


def test_step_returns_when_a_background_child_keeps_its_output_open() -> None:
    # A daemon a provision step starts inherits the step's output. Waiting on
    # that output (rather than the step's exit) hung updates indefinitely.
    async def exercise() -> tuple[int | None, list[str]]:
        return await asyncio.wait_for(
            update._run_step(
                ["sh", "-c", "sleep 3 & echo first; echo done"],
                name="step",
                timeout=10.0,
            ),
            2.0,
        )

    assert asyncio.run(exercise()) == (0, ["first", "done"])
    log = (update._LOG_DIR / "step.log").read_text()
    assert "$ sh -c" in log
    assert "first\ndone\n" in log


def test_hung_step_times_out_and_its_process_group_is_killed(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(update, "_KILL_GRACE_S", 2.0)
    marker = tmp_path / "survived"

    async def exercise() -> tuple[int | None, list[str]]:
        return await update._run_step(
            [
                "sh",
                "-c",
                f"(sleep 1; touch {marker}) & echo working; sleep 30",
            ],
            name="hung",
            timeout=0.3,
        )

    assert asyncio.run(exercise()) == (None, ["working"])
    time.sleep(1.5)
    # The step's background child was in its process group and died with it.
    assert not marker.exists()


def test_timed_out_upgrade_fails_retryably(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        updater._remote_tag = "v2.0.0"
        updater._remote_version = "2.0.0"
        monkeypatch.setattr(update, "_UV_INSTALL_TIMEOUT_S", 0.05)
        monkeypatch.setattr(update, "_KILL_GRACE_S", 0.05)
        signals: list[int] = []
        released = asyncio.Event()

        class _Hung(_AsyncProc):
            async def wait(self):
                await released.wait()
                return -9

        async def spawn(*args, **kwargs):
            return _Hung(b"Resolved 300 packages\n", **kwargs)

        def killpg(pid, sig):
            signals.append(sig)
            released.set()

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setattr(update.os, "killpg", killpg)
        await updater._run_update()
        assert updater._state == "error"
        assert "timed out" in (updater._error or "")
        assert "Resolved 300 packages" in (updater._error or "")
        assert signals == [update.signal.SIGTERM]
        # Not wedged in "updating": the panel's retry is accepted again.
        assert updater.start() == (True, None)
        updater._update_task.cancel()

    asyncio.run(exercise())


def test_provision_timeout_names_the_last_output(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        monkeypatch.setattr(update, "_PROVISION_TIMEOUT_S", 0.05)
        monkeypatch.setattr(update, "_KILL_GRACE_S", 0.05)

        class _Hung(_AsyncProc):
            async def wait(self):
                await asyncio.sleep(3600)

        async def spawn(*args, **kwargs):
            return _Hung(b"==> GStreamer + PyGObject (gst.install)\n", **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setattr(update.os, "killpg", lambda pid, sig: None)
        assert not await updater._provision(require_rt=True)
        assert "timed out" in updater._provision_failure_message()
        assert "gst.install" in updater._provision_failure_message()

    asyncio.run(exercise())


def test_optional_provision_failures_still_restart_onto_the_new_code(
    monkeypatch,
) -> None:
    # A host whose Lighthouse or zed-gstreamer build fails must not be stuck
    # on the old release: every retry reinstalled and then refused to restart.
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        updater._remote_tag = "v2.0.0"
        updater._remote_version = "2.0.0"
        warning = (
            update._OPTIONAL_FAILURE_PREFIX
            + "Lighthouse tracking (tracker.install), patched zed-gstreamer "
            "plugins (gst.build-zed). Axol runs without them."
        )

        async def spawn(*args, **kwargs):
            if args[1] == "provision":
                output = f"step log\n{warning}\nREBOOT REQUIRED: x. Left pending."
                return _AsyncProc(output.encode(), **kwargs)
            return _AsyncProc(b"done", **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setattr(update.reboot, "pending", lambda: [])
        exits: list[int] = []
        monkeypatch.setattr(update.os, "_exit", exits.append)
        await updater._run_update()
        assert exits == [0]
        status = await updater.status()
        assert status["warning"] == warning
        assert status["error"] is None

    asyncio.run(exercise())


def test_optional_failure_prefix_matches_provision() -> None:
    from almond_axol.cli import provision

    assert update._OPTIONAL_FAILURE_PREFIX == provision.OPTIONAL_FAILURE_PREFIX
    assert update._PROVISION_REQUIRED_DONE == provision.REQUIRED_DONE_LINE
    assert update._PROVISION_BUDGET_ENV == provision.OPTIONAL_BUDGET_ENV


def test_restart_waits_for_an_install_in_progress(monkeypatch) -> None:
    # Exiting the service mid-provision takes its children down with it.
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        # No background ls-remote: this test only checks the restart. On Python
        # 3.12, asyncio.run hangs at exit if it cancels a subprocess that is
        # still starting (fixed in 3.13).
        monkeypatch.setattr(updater, "_schedule_remote_refresh", lambda: None)
        exits: list[int] = []
        monkeypatch.setattr(update.os, "_exit", exits.append)
        updater._restart_pending = True
        async with updater._env_lock:
            assert updater.installing
            status = await updater.status()
            assert status["installing"] is True
            assert exits == []
        assert not updater.installing
        await updater.status()
        assert exits == [0]

    asyncio.run(exercise())


def test_installed_channel_reads_the_requested_revision(monkeypatch) -> None:
    def install(revision: str | None) -> str:
        vcs: dict[str, str] = {"vcs": "git", "commit_id": "abc123"}
        if revision is not None:
            vcs["requested_revision"] = revision
        return json.dumps({"url": "https://example.test/axol", "vcs_info": vcs})

    for direct_url, channel, branch in [
        (install("main"), "main", "main"),
        (install("feature/lidar-1"), "branch", "feature/lidar-1"),
        (install("v1.2.3"), "release", None),
        (install("0123456789abcdef0123456789abcdef01234567"), "release", None),
        (install("bad name"), "release", None),
        (install(None), "release", None),
        (None, "release", None),
        ("not json", "release", None),
    ]:
        monkeypatch.setattr(
            update, "distribution", lambda name, raw=direct_url: _Dist(raw)
        )
        assert update.installed_channel() == channel
        assert update.installed_branch() == branch

    def missing(name):
        raise update.PackageNotFoundError(name)

    monkeypatch.setattr(update, "distribution", missing)
    assert update.installed_channel() == "release"


def test_main_channel_offers_an_update_when_the_branch_moves(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(
            monkeypatch,
            index=False,
            channel="main",
            origin=("https://example.test/axol", "commit"),
        )
        spawned: list[tuple[str, ...]] = []
        head = b"commit"

        async def spawn(*args, **kwargs):
            spawned.append(args)
            return _AsyncProc(
                b"t1 refs/tags/v1.0.0\n" + head + b" refs/heads/main\n", **kwargs
            )

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        status = await updater.status(force=True)
        # One ls-remote answers both the release tags and main's head.
        assert spawned == [
            (
                "git",
                "ls-remote",
                "https://example.test/axol",
                "refs/tags/v*",
                "refs/heads/main",
            )
        ]
        assert status["channel"] == "main"
        assert status["remoteCommit"] == "commit"
        assert status["updateAvailable"] is False
        assert updater.start() == (False, "no update available")

        head = b"newer"
        status = await updater.status(force=True)
        assert status["remoteCommit"] == "newer"
        assert status["updateAvailable"] is True

    asyncio.run(exercise())


def test_status_reports_the_channel_being_installed(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        # Debounced: the status calls below spawn no ls-remote.
        updater._remote_checked_at = update.time.monotonic()
        assert (await updater.status())["target"] is None

        release = asyncio.Event()

        async def hold(*args, **kwargs):
            await release.wait()

        monkeypatch.setattr(updater, "_run_update", hold)
        assert updater.start("main") == (True, None)
        status = await updater.status()
        assert status["channel"] == "release"
        assert status["state"] == "updating"
        assert status["target"] == "main"

        updater._fail("boom")
        assert (await updater.status())["target"] is None
        release.set()
        assert updater._update_task is not None
        await updater._update_task

    asyncio.run(exercise())


def test_switching_channels(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        commands: list[tuple[str, ...]] = []

        async def spawn(*args, **kwargs):
            commands.append(args)
            if args[1] == "ls-remote":
                return _AsyncProc(f"abcdef0 {args[-1]}\n".encode(), **kwargs)
            return _AsyncProc(b"done", **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        exits: list[int] = []
        monkeypatch.setattr(update.os, "_exit", exits.append)

        assert updater.start("beta") == (False, "unknown channel 'beta'")
        # A switch to main needs no newer release; the install first checks
        # the branch exists.
        assert updater.start("main") == (True, None)
        assert updater._update_task is not None
        await updater._update_task
        assert commands[0] == (
            "git",
            "ls-remote",
            "https://github.com/almond-bot/axol",
            "refs/heads/main",
        )
        assert commands[1][-1] == (
            "almond-axol[lerobot,sim] @ git+https://github.com/almond-bot/axol@main"
        )
        assert commands[2][1:] == ("provision", "--no-reboot", "--require-rt")
        assert exits == [0]

        # Back to release: needs the latest release tag, not a newer version.
        on_main = _updater(
            monkeypatch,
            index=False,
            channel="main",
            origin=("https://example.test/axol", "commit"),
        )
        assert on_main.start("release") == (
            False,
            "the latest release is not known yet; check the network",
        )
        on_main._remote_tag = "v1.0.0"
        on_main._remote_version = "1.0.0"
        commands.clear()
        assert on_main.start("release") == (True, None)
        assert on_main._update_task is not None
        await on_main._update_task
        assert commands[0][-1] == "almond-axol[lerobot,sim]==1.0.0"

        disabled = _updater(monkeypatch, index=False)
        assert disabled.start("main") == (False, "not a release install")

    asyncio.run(exercise())


def test_switching_to_a_branch(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        commands: list[tuple[str, ...]] = []
        heads = {"refs/heads/feature/x": "1234567abc"}

        async def spawn(*args, **kwargs):
            commands.append(args)
            if args[1] == "ls-remote":
                out = "".join(
                    f"{sha} {ref}\n" for ref, sha in heads.items() if ref == args[-1]
                )
                return _AsyncProc(out.encode(), **kwargs)
            return _AsyncProc(b"done", **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        exits: list[int] = []
        monkeypatch.setattr(update.os, "_exit", exits.append)

        assert updater.start("branch") == (False, "choose a branch")
        assert updater.start("branch", branch="x@y") == (
            False,
            "invalid branch name 'x@y'",
        )
        assert updater.start("release", branch="x") == (
            False,
            "a branch only goes with the branch channel",
        )

        # A branch that is gone by the time the install starts fails cleanly.
        assert updater.start("branch", branch="gone") == (True, None)
        assert updater._target_branch == "gone"
        assert updater._update_task is not None
        await updater._update_task
        assert (await updater.status())["error"] == "branch 'gone' not found"

        commands.clear()
        assert updater.start("branch", branch="feature/x") == (True, None)
        status = await updater.status()
        assert status["target"] == "branch"
        assert status["targetBranch"] == "feature/x"
        await updater._update_task
        installs = [c for c in commands if c[:3] == ("uv", "tool", "install")]
        assert installs[0][-1] == (
            "almond-axol[lerobot,sim] @ "
            "git+https://github.com/almond-bot/axol@feature/x"
        )
        assert exits == [0]

        # Picking main from the branch list is the main channel.
        fresh = _updater(monkeypatch)
        monkeypatch.setattr(fresh, "_run_update", _never)
        assert fresh.start("branch", branch="main") == (True, None)
        assert fresh._target == "main"
        assert fresh._target_branch == "main"

    asyncio.run(exercise())


async def _never(*args, **kwargs) -> None:
    return None


def test_branch_channel_tracks_its_branch(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(
            monkeypatch,
            index=False,
            channel="branch",
            branch="feature/x",
            origin=("https://example.test/axol", "commit"),
        )
        spawned: list[tuple[str, ...]] = []
        branch_head: bytes | None = b"commit"

        async def spawn(*args, **kwargs):
            spawned.append(args)
            out = b"t1 refs/tags/v1.0.0\nm1 refs/heads/main\n"
            if branch_head is not None:
                out += branch_head + b" refs/heads/feature/x\n"
            return _AsyncProc(out, **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        status = await updater.status(force=True)
        assert spawned[-1][3:] == (
            "refs/tags/v*",
            "refs/heads/main",
            "refs/heads/feature/x",
        )
        assert status["channel"] == "branch"
        assert status["branch"] == "feature/x"
        assert status["remoteCommit"] == "commit"
        assert status["mainCommit"] == "m1"
        assert status["updateAvailable"] is False
        # Updating within the channel stays on the branch; so does naming it.
        assert updater.start() == (False, "no update available")
        assert updater.start("branch", branch="feature/x") == (
            False,
            "no update available",
        )

        branch_head = b"newer"
        status = await updater.status(force=True)
        assert status["updateAvailable"] is True
        monkeypatch.setattr(updater, "_run_update", _never)
        assert updater.start() == (True, None)
        assert updater._target_branch == "feature/x"

        # A deleted branch offers nothing.
        branch_head = None
        updater._update_task = None
        updater._state = "idle"
        status = await updater.status(force=True)
        assert status["remoteCommit"] is None
        assert status["updateAvailable"] is False

    asyncio.run(exercise())


def test_branch_list(monkeypatch) -> None:
    async def exercise() -> None:
        updater = _updater(monkeypatch)
        calls = 0
        reachable = True

        async def spawn(*args, **kwargs):
            nonlocal calls
            calls += 1
            assert args[3:] == ("refs/heads/*",)
            if not reachable:
                return _AsyncProc(b"", returncode=128, **kwargs)
            return _AsyncProc(
                b"a refs/heads/zeta\nb refs/heads/main\nc refs/heads/alpha\n"
                b"d refs/heads/bad..name\n",
                **kwargs,
            )

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        assert await updater.branches() == ["main", "alpha", "zeta"]
        # Cached within the debounce window; ``force`` lists again.
        assert await updater.branches() == ["main", "alpha", "zeta"]
        assert calls == 1
        reachable = False
        assert await updater.branches(force=True) == ["main", "alpha", "zeta"]
        assert calls == 2

        offline = _updater(monkeypatch)
        assert await offline.branches() is None

    asyncio.run(exercise())


def test_valid_branch_names() -> None:
    for good in ["main", "feature/x", "direct-can-fd-support-73be4040", "a.b_c"]:
        assert update.valid_branch(good), good
    for bad in ["", "-x", "a..b", "a//b", "x@y", "x y", "x#y", "x/", "x.", ".x"]:
        assert not update.valid_branch(bad), bad


def test_staged_step_gets_more_time_once_the_marker_is_printed(monkeypatch) -> None:
    # The required phase must end within `timeout`; after the marker the
    # step gets its own budget, so a slow optional step is not cut short.
    monkeypatch.setattr(update, "_MARKER_POLL_S", 0.05)
    marker = update._PROVISION_REQUIRED_DONE

    async def exercise() -> tuple[int | None, list[str]]:
        return await update._run_step(
            ["sh", "-c", f"echo rt; echo '{marker}'; sleep 0.6; echo optional"],
            name="staged",
            timeout=0.3,
            then=(marker, 5.0),
        )

    assert asyncio.run(exercise()) == (0, ["rt", marker, "optional"])


def test_staged_step_times_out_without_the_marker(monkeypatch) -> None:
    monkeypatch.setattr(update, "_MARKER_POLL_S", 0.05)
    monkeypatch.setattr(update, "_KILL_GRACE_S", 1.0)

    async def exercise() -> tuple[int | None, list[str]]:
        return await update._run_step(
            ["sh", "-c", "echo building axol-rt; sleep 30"],
            name="staged",
            timeout=0.3,
            then=(update._PROVISION_REQUIRED_DONE, 30.0),
        )

    assert asyncio.run(exercise()) == (None, ["building axol-rt"])


def test_optional_steps_running_out_of_time_do_not_fail_the_update(
    monkeypatch,
) -> None:
    monkeypatch.setattr(update, "_MARKER_POLL_S", 0.05)
    monkeypatch.setattr(update, "_KILL_GRACE_S", 1.0)
    monkeypatch.setattr(update, "_PROVISION_TIMEOUT_S", 5.0)
    monkeypatch.setattr(update, "_PROVISION_OPTIONAL_TIMEOUT_S", 0.3)
    marker = update._PROVISION_REQUIRED_DONE

    async def exercise() -> None:
        updater = _updater(monkeypatch)
        envs: list[dict | None] = []
        real_spawn = asyncio.create_subprocess_exec

        async def spawn(*args, **kwargs):
            envs.append(kwargs.get("env"))
            script = f"echo '{marker}'; echo '==> ZED SDK (zed.sdk)'; sleep 30"
            return await real_spawn("sh", "-c", script, **kwargs)

        monkeypatch.setattr(update.asyncio, "create_subprocess_exec", spawn)
        assert await updater._provision(require_rt=True)
        assert updater._provision_warning is not None
        assert "did not finish" in updater._provision_warning
        assert "zed.sdk" in updater._provision_warning
        # `axol provision` is told its optional budget.
        env = envs[0]
        assert env is not None
        assert env[update._PROVISION_BUDGET_ENV] == str(
            int(update._PROVISION_OPTIONAL_TIMEOUT_S)
        )

    asyncio.run(exercise())
