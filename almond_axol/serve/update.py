"""User-initiated update for ``axol serve`` installed as a uv tool.

The hosted installer (``curl https://axol.almond.bot/install | bash``) installs
the package with ``uv tool install`` from PyPI, pinned to the version of the
latest GitHub release (the release workflow publishes every release to PyPI),
and runs ``axol serve`` under a systemd service with ``Restart=always``. This
module surfaces, to the control panel, whether a newer release exists and lets
the operator apply the update on demand:

- :meth:`SelfUpdater.status` answers the polled control-panel indicator. It
  reports the installed version and the highest release tag (resolved by a
  read-only ``git ls-remote --tags`` against the repository, debounced and
  cached), so the UI can show "update available" and a button. Nothing upgrades
  as a side effect of this check. An update is offered only when a release tag
  with a *higher* version than the installed one exists -- commits landing on
  ``main`` between releases are invisible to installs.
- :meth:`SelfUpdater.start` is the Update button. It reinstalls the tool pinned
  to the newest release's version from PyPI; once the reinstall succeeds, the
  process exits so systemd restarts it on the new code. The UI then
  hard-reloads. Hosts originally installed from GitHub (pre-PyPI releases)
  migrate to the PyPI artifact on their next update through the same path.

Installs follow one of three channels, chosen in the control panel:

- ``release`` (the default; what the hosted installer sets up): PyPI, pinned to
  the newest release tag, as described above.
- ``main``: a git install of the repository's ``main`` branch
  (``almond-axol[...] @ git+<repo>@main``). The channel is read back from the
  PEP 610 ``requested_revision`` uv records for it, so there is no extra state
  to keep in sync. On this channel an update is offered whenever the branch
  head differs from the installed commit (resolved by the same read-only
  ``git ls-remote`` that finds the release tags), and ``axol provision`` builds
  ``axol-rt`` from that commit (see :mod:`almond_axol.rt.install`).
- ``branch``: the same as ``main`` for any other branch of the repository
  (``git+<repo>@<branch>``), to try a change before it merges. The branch is
  the recorded ``requested_revision``; :meth:`SelfUpdater.branches` lists the
  ones to pick from.

``start(channel=...)`` with another channel (or ``branch=`` another branch)
switches: the same reinstall, provision and restart, onto the latest release
or onto that branch's head.

``start(bundle=...)`` installs an offline bundle uploaded through the control
panel (:mod:`.bundle_upload`, :mod:`almond_axol.offline_bundle`) the same way,
for a host with no internet access: the reinstall resolves only from the
bundle's wheels (``--offline --no-index --find-links``, which keeps the host a
release install), and ``axol provision`` runs with ``AXOL_OFFLINE_BUNDLE`` so
its steps take what they would download from the bundle.

Because the reinstall rebuilds the tool environment, anything that isn't a
declared PyPI dependency is dropped and must be reinstalled before we restart
onto the new code (pyzed, PyGObject), along with the patched zedxonesrc/zedsrc
plugins. Rather than enumerate those steps here, this just shells out to ``axol
provision --require-rt`` -- the single provisioning path the hosted installer
also runs, so the two can't drift. Its optional hardware steps are idempotent
and self-gating; the flag makes a required RT build or capability failure block
the restart instead of remaining warning-only.

Provision runs with ``--no-reboot``: when a step only takes effect at boot (a
new ZED Box camera driver, say) the updater *reboots the host* in place of the
service restart, under the same idle gate, so the new driver is live when the
panel reconnects. The startup heal does the same.

Only a required provisioning failure (the ``axol-rt`` core) blocks the
restart. A provision spawned by serve succeeds when just optional features
(Lighthouse tracking, the patched camera plugins) failed, naming them on a
final line that :meth:`SelfUpdater.status` reports as ``warning``.

Both steps are bounded (``_UV_INSTALL_TIMEOUT_S``, ``_PROVISION_TIMEOUT_S``):
a step that hangs ends the update in an error the panel can retry, rather
than an "updating" state that refuses every retry until the service restarts.
``axol provision`` runs its required steps (the ``axol-rt`` core) first and
then prints ``_PROVISION_REQUIRED_DONE``; from there the slow optional steps
get their own budget (``_PROVISION_OPTIONAL_TIMEOUT_S``), and running out of it
is a warning, not a failed update: the core is current, and the startup heal
finishes them.
Their full output is appended to ``/var/log/almond-axol/<step>.log``, and a
failing step's tail is echoed to the service log.

The read-only ``git ls-remote --tags`` indicator is deliberately separate from
the *destructive* reinstall: the reinstall rebuilds (and so prunes
pyzed/PyGObject from) the env on every run, so it only runs when the operator
explicitly asks. The cheap ``ls-remote`` can poll freely without touching the
steady-state install.

Provisioning runs both after an upgrade *and* once at startup. The startup run
matters for a host that upgraded *into* the GStreamer-pipeline build from an
older release: that upgrade was performed by the *old* code, which knew nothing
about this provisioning path -- so the new code self-heals on its first
control-panel contact after the restart.

Dev checkouts (``uv run axol serve`` from a clone) are untouched: the package
metadata then points at a local directory, not an index or git install, and
the updater no-ops.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import time
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Callable

from .. import offline_bundle, safety_fixes
from ..utils import reboot

_logger = logging.getLogger(__name__)

_PACKAGE = "almond-axol"
# The version-pinned reinstall must reproduce the hosted installer's
# requirement (web/app/public/install): same extras, same Python. Keep the two
# in sync.
_EXTRAS = "lerobot,sim"
_PYTHON_VERSION = "3.13"
# Where release tags live. Index (PyPI) installs carry no repository metadata,
# so the release check falls back to this; git installs keep using their own
# origin URL so forks still see their own releases.
_REPO_URL = "https://github.com/almond-bot/axol"
# The branch the ``main`` channel tracks.
_MAIN_BRANCH = "main"
CHANNELS = ("release", "main", "branch")
# Branch names the ``branch`` channel accepts. Stricter than git's own rules:
# the name goes into a pip requirement (``git+<url>@<branch>``), so no ``@``,
# ``#``, whitespace or ``..``, and it must not look like an option.
_BRANCH_RE = re.compile(r"^(?![-./])(?!.*\.\.)(?!.*//)[A-Za-z0-9._/-]{1,200}(?<![./])$")
# Release tags look like ``v0.1.2``: a leading "v" plus dotted integers.
# Anything else (pre-release suffixes, arbitrary tags) is ignored by the
# updater, so cutting a release is what makes installs see an update.
_TAG_RE = re.compile(r"^v(\d+(?:\.\d+)*)$")
# Minimum seconds between read-only `git ls-remote` checks. The status endpoint
# is polled, so without this every poll would spawn a git process; the check is
# cheap and the indicator does not need to be more current than this.
_REMOTE_DEBOUNCE_S = 60.0
# Minimum seconds between attempts to fetch the newest release's list of
# safety fixes (almond_axol/safety_fixes.json) after one failed. The list is
# fetched once per release found; a fetch that fails while `ls-remote` works
# (the raw file host is blocked, say) must not retry on every poll.
_SAFETY_RETRY_S = 10 * 60.0
# systemd's Restart=always uses this code like any other; chosen to make the
# intentional self-restart recognizable in `journalctl`.
_RESTART_EXIT_CODE = 0
# Ceilings on the two update steps. A step that hangs (a network fetch, apt
# waiting on another dpkg, a wedged build) must end the update in an error the
# panel can retry: while the server reports "updating", Update is refused. The
# provision ceiling covers its required steps (a cold axol-rt build, the IK
# precompile, a main-channel UI build), which run first.
_UV_INSTALL_TIMEOUT_S = 15 * 60.0
_PROVISION_TIMEOUT_S = 35 * 60.0
# Once `axol provision` prints this line its required steps are done; the
# optional ones that follow (a ZED SDK upgrade, a cold libsurvive build, the
# depth model, the servo GPU environment) then get their own budget, so they
# can never starve the core. Must match
# almond_axol.cli.provision.REQUIRED_DONE_LINE (not imported, see below).
_PROVISION_REQUIRED_DONE = "Required provisioning steps finished."
_PROVISION_OPTIONAL_TIMEOUT_S = 60 * 60.0
# Read by `axol provision`: how long its optional steps may take in all.
_PROVISION_BUDGET_ENV = "AXOL_PROVISION_OPTIONAL_BUDGET_S"
# How often a staged step's log is checked for _PROVISION_REQUIRED_DONE.
_MARKER_POLL_S = 2.0
# Grace between SIGTERM and SIGKILL for a timed-out step's process group.
_KILL_GRACE_S = 10.0
# Each step's full output, appended per run, so a failed or stuck update can
# be diagnosed after the fact. Falls back under the home directory when /var/log
# is not writable.
_LOG_DIR = Path("/var/log/almond-axol")
_LOG_FALLBACK_DIR = Path.home() / ".almond" / "logs"
_LOG_ROTATE_BYTES = 5 * 1024 * 1024
# Output lines echoed into the service log when a step fails or times out.
_LOG_TAIL_LINES = 20
# How `axol provision` starts the line naming optional steps that failed while
# the run still succeeded (almond_axol.cli.provision.OPTIONAL_FAILURE_PREFIX;
# not imported, which would pull every provisioning module into serve).
_OPTIONAL_FAILURE_PREFIX = "Optional provisioning steps failed: "


def parse_version(text: str) -> tuple[int, ...] | None:
    """``(0, 1, 2)`` for ``"0.1.2"`` or ``"v0.1.2"``; ``None`` when not a release version."""
    match = _TAG_RE.match(text if text.startswith("v") else f"v{text}")
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def installed_origin() -> tuple[str, str] | None:
    """``(git url, commit id)`` for a git tool install.

    Read from PEP 610 ``direct_url.json``. Returns ``None`` for dev checkouts
    (directory installs) or when the metadata is missing. The url is where the
    updater looks for release tags; the commit id is what is currently
    installed.
    """
    try:
        dist = distribution(_PACKAGE)
    except PackageNotFoundError:
        return None
    raw = dist.read_text("direct_url.json")
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    vcs = data.get("vcs_info") or {}
    commit = vcs.get("commit_id")
    url = data.get("url")
    if not commit or not url:
        return None
    # PEP 610 stores the plain repository URL, but strip a `git+` pip-scheme
    # prefix defensively so `git ls-remote` gets a clean URL.
    if url.startswith("git+"):
        url = url[len("git+") :]
    return url, commit


def valid_branch(name: str) -> bool:
    """Whether ``name`` is a branch name the ``branch`` channel accepts."""
    return bool(_BRANCH_RE.match(name))


def installed_branch() -> str | None:
    """The branch a git install tracks, or ``None`` when it tracks no branch.

    uv records the revision a git requirement asked for as PEP 610
    ``vcs_info.requested_revision`` (``git+<url>@main`` records ``"main"``),
    so a branch install identifies itself. PyPI installs, tag-pinned or
    commit-pinned git installs, installs with no requested revision and dev
    checkouts all return ``None``.
    """
    try:
        raw = distribution(_PACKAGE).read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    vcs = data.get("vcs_info") or {}
    revision = vcs.get("requested_revision")
    if not isinstance(revision, str) or not valid_branch(revision):
        return None
    if parse_version(revision) is not None:
        return None
    if re.fullmatch(r"[0-9a-f]{7,40}", revision):
        return None
    return revision


def installed_channel() -> str:
    """``"main"``, ``"branch"`` or ``"release"``: where this install updates from.

    ``"main"`` and ``"branch"`` are git installs tracking a branch (see
    :func:`installed_branch`); everything else is ``"release"``.
    """
    branch = installed_branch()
    if branch is None:
        return "release"
    return "main" if branch == _MAIN_BRANCH else "branch"


def installed_from_index() -> bool:
    """Whether this is a regular index (PyPI) install of the package.

    PEP 610: index installs carry **no** ``direct_url.json`` at all, while git
    installs record ``vcs_info`` and dev checkouts (editable / directory
    installs) record ``dir_info`` -- so "metadata exists but no dist at all"
    and "metadata present" both mean not-an-index-install.
    """
    try:
        dist = distribution(_PACKAGE)
    except PackageNotFoundError:
        return False
    return dist.read_text("direct_url.json") is None


def _git(repo_root: Path, *args: str) -> bytes | None:
    """Raw stdout of a git command in ``repo_root``; ``None`` on any failure."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            timeout=10.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def installed_commit() -> str | None:
    """The git commit this backend is running, or ``None`` when unknown.

    For a git tool install it is the PEP 610 pinned commit; for a dev checkout
    it is the checkout's HEAD, with a ``-dirty.<hash>`` suffix over any
    uncommitted changes so two different working-tree states never share an
    identity. The web bundle bakes its own build commit in at build time
    (``buildCommit()`` in web/app/vite.config.ts — the dirty-hash scheme must
    stay identical), so the control panel can compare the two and warn when
    the UI and the backend are on different code. Works on forks too — it
    never references the upstream repository.
    """
    origin = installed_origin()
    if origin is not None:
        return origin[1]
    repo_root = Path(__file__).resolve().parents[2]
    if not (repo_root / ".git").exists():
        return None
    head = _git(repo_root, "rev-parse", "HEAD")
    commit = head.decode("utf-8", "replace").strip() if head else ""
    if not commit:
        return None
    status = _git(repo_root, "status", "--porcelain")
    if status is None or not status.strip():
        return commit
    diff = _git(repo_root, "diff", "HEAD") or b""
    digest = hashlib.sha256(status + diff).hexdigest()[:8]
    return f"{commit}-dirty.{digest}"


def installed_version() -> str | None:
    """Installed release version (the pyproject ``version``), e.g. ``"0.1.2"``.

    ``None`` only when the package metadata is missing entirely.
    """
    try:
        return distribution(_PACKAGE).version
    except PackageNotFoundError:
        return None


def _step_log(name: str) -> Path:
    """The append-only output log for one update step, rotated past a cap."""
    for directory in (_LOG_DIR, _LOG_FALLBACK_DIR):
        path = directory / f"{name}.log"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > _LOG_ROTATE_BYTES:
                path.replace(path.with_suffix(".log.1"))
            with path.open("a"):
                pass
        except OSError:
            continue
        return path
    raise OSError(f"no writable directory for the {name} log")


def _tail(path: Path, offset: int) -> list[str]:
    """Non-empty output lines a step wrote to ``path`` past ``offset``."""
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [line.rstrip() for line in text.splitlines() if line.strip()]


async def _run_step(
    command: list[str],
    *,
    name: str,
    timeout: float,
    env: dict[str, str] | None = None,
    then: tuple[str, float] | None = None,
) -> tuple[int | None, list[str]]:
    """Run one update step; ``(returncode, its non-empty output lines)``.

    ``then`` is ``(marker, extra)``: once the step prints a line starting
    with ``marker``, ``timeout`` no longer applies and the step gets ``extra``
    seconds more from that point.

    Output goes to ``<log dir>/<name>.log`` rather than a pipe: a daemon the
    step starts can inherit a pipe and hold it open after the step exits,
    which would leave a pipe reader waiting forever. Only process exit is
    awaited. The step runs in its own session so that on ``timeout`` its
    whole process group (cargo, git, ...) is terminated; the returncode is
    then ``None``. Package-manager runs inside it are deliberately out of
    reach (their own session and systemd scope, see :mod:`..utils.packages`):
    a killed dpkg breaks every later install on the host. On failure the output's tail is echoed to the service log.
    Raises ``OSError`` when the command cannot be started. ``env`` adds to
    (and overrides) this process's environment for the step.
    """
    log = _step_log(name)
    with log.open("ab") as out:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        out.write(f"\n=== {stamp} $ {' '.join(command)}\n".encode())
        out.flush()
        offset = out.tell()
        _logger.info("self-update: running %s (output: %s)", name, log)
        proc = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=out,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, **env} if env else None,
        )
    returncode: int | None
    try:
        if then is None:
            returncode = await asyncio.wait_for(proc.wait(), timeout)
        else:
            returncode = await _wait_in_stages(proc, log, offset, timeout, *then)
    except TimeoutError:
        _logger.warning("self-update: %s timed out", name)
        await _kill_group(proc)
        returncode = None
    lines = _tail(log, offset)
    if returncode != 0:
        for line in lines[-_LOG_TAIL_LINES:]:
            _logger.warning("%s: %s", name, line)
    return returncode, lines


async def _wait_in_stages(
    proc: asyncio.subprocess.Process,
    log: Path,
    offset: int,
    timeout: float,
    marker: str,
    extra: float,
) -> int:
    """``proc``'s returncode; ``TimeoutError`` past ``timeout``, or past
    ``extra`` after ``log`` shows a line starting with ``marker``."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    needle = b"\n" + marker.encode()
    # The last bytes read, so a marker split across two reads still matches.
    carry = b"\n"
    position = offset
    seen = False
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError
        try:
            return await asyncio.wait_for(proc.wait(), min(remaining, _MARKER_POLL_S))
        except TimeoutError:
            pass
        if seen:
            continue
        try:
            with log.open("rb") as handle:
                handle.seek(position)
                chunk = handle.read()
        except OSError:
            continue
        position += len(chunk)
        if needle in carry + chunk:
            seen = True
            deadline = loop.time() + extra
        carry = (carry + chunk)[-len(needle) :]


async def _kill_group(proc: asyncio.subprocess.Process) -> None:
    """SIGTERM a step's process group, then SIGKILL it after a grace period."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), _KILL_GRACE_S)
            return
        except TimeoutError:
            continue


class SelfUpdater:
    """Read-only release indicator + explicit, user-initiated upgrade.

    The control panel polls :meth:`status` (which reports the installed version
    and whether a newer release tag exists) and triggers :meth:`start` from an
    Update button. Nothing upgrades automatically.

    ``is_idle`` reports whether it is safe to restart (no operation running; a
    connected robot is fine). The restart is a plain ``os._exit``; systemd's
    ``Restart=always`` brings the server back on the upgraded code.
    """

    def __init__(self, is_idle: Callable[[], bool]) -> None:
        self._is_idle = is_idle
        self._origin = installed_origin()
        self._channel = installed_channel()
        # The branch a main or branch install tracks; None on release.
        self._branch = installed_branch() if self._channel != "release" else None
        self._version = installed_version()
        self._commit = installed_commit()
        # Cached newest release (tag + parsed-out version) and when it was last
        # resolved, so the polled status endpoint answers immediately and only
        # re-runs `git ls-remote --tags` at most once per debounce window
        # rather than on every poll.
        self._remote_tag: str | None = None
        self._remote_version: str | None = None
        # Head commit of the tracked branch (main on a release install),
        # resolved by the same ls-remote; what a main or branch install
        # compares itself against.
        self._remote_commit: str | None = None
        # Head commit of main, shown when switching to it from a branch.
        self._main_commit: str | None = None
        # Cached branch names for the picker, and when they were listed.
        self._branches: list[str] | None = None
        self._branches_checked_at = 0.0
        self._remote_checked_at = 0.0
        self._remote_task: asyncio.Task[None] | None = None
        # Safety fixes the installed version lacks, from the newest release's
        # almond_axol/safety_fixes.json; the release version that list was
        # fetched for; and the release version and time of the last attempt,
        # so a failed fetch is retried after a while, or at once for a newer
        # release.
        self._safety_fixes: list[safety_fixes.SafetyFix] = []
        self._safety_for: str | None = None
        self._safety_tried_for: str | None = None
        self._safety_checked_at = 0.0
        # One fetch at a time: a forced status check during a background
        # fetch waits for it instead of answering with the old list.
        self._safety_lock = asyncio.Lock()
        # Update lifecycle surfaced to the UI: "idle" | "updating" | "error".
        self._state = "idle"
        self._error: str | None = None
        # Current step while ``state == "updating"`` so the UI can show progress
        # instead of an opaque spinner: "upgrading" | "provisioning" |
        # "restarting" | "rebooting" (``None`` when not updating).
        self._phase: str | None = None
        self._update_task: asyncio.Task[None] | None = None
        # The channel the in-flight update installs, so every panel (not just
        # the one that clicked) can show a channel switch as it runs.
        self._target: str | None = None
        # The branch the in-flight update installs on the branch channel.
        self._target_branch: str | None = None
        # Set when an upgrade landed but the server was busy; restart at the
        # next idle opportunity (a subsequent status poll re-checks).
        self._restart_pending = False
        # The GStreamer camera stack is provisioned once per process (covers a
        # host that upgraded into this build from an older release). ``_env_lock``
        # serializes everything that mutates the uv tool environment -- the
        # tag-pinned reinstall and every `axol provision` (startup heal +
        # post-upgrade reinstall) -- so they can never rebuild/install into it
        # at the same time.
        self._provision_started = False
        self._env_lock = asyncio.Lock()
        # Why the last `axol provision` failed (its final output line names the
        # failing steps), so the UI points at the real culprit rather than a
        # generic message.
        self._provision_failure: str | None = None
        # Optional provisioning steps the last successful run could not
        # install (provision's final warning line), shown by the panel.
        self._provision_warning: str | None = None
        # Why the pending restart must be a host reboot (a provision step that
        # only takes effect at boot); empty for a plain service restart.
        self._reboot_reasons: list[str] = []
        self._reboot_only = False
        # The uploaded offline bundle the in-flight update installs (None for
        # a network update), and what to run once it is installed.
        self._bundle: offline_bundle.Bundle | None = None
        self._after_bundle: Callable[[], None] | None = None

    @property
    def version(self) -> str | None:
        return self._version

    @property
    def commit(self) -> str | None:
        """Git commit of the running backend (see :func:`installed_commit`)."""
        return self._commit

    @property
    def channel(self) -> str:
        """The update channel this install follows (see :func:`installed_channel`)."""
        return self._channel

    @property
    def branch(self) -> str | None:
        """The branch a main or branch install tracks; ``None`` on release."""
        return self._branch

    @property
    def repo_url(self) -> str:
        """Where this install's releases and branches live (see :meth:`_repo_url`)."""
        return self._repo_url()

    @property
    def safety_fixes(self) -> list[safety_fixes.SafetyFix]:
        """Safety fixes in releases newer than the installed version.

        Empty until the newest release is known and its list fetched (see
        :meth:`refresh_remote`), and when the install is up to date.
        """
        return list(self._safety_fixes)

    @property
    def release_install(self) -> bool:
        """Whether this backend is a release install (PyPI or tag-pinned git).

        Release installs only ever sit on released versions, so the control
        panel compares *versions* against them (a hosted UI built from main
        legitimately differs in commit between releases). Dev checkouts can be
        on any commit, so the panel compares commits directly.
        """
        return self._origin is not None or installed_from_index()

    @property
    def enabled(self) -> bool:
        """Updatable only for release installs with uv available."""
        return self.release_install and shutil.which("uv") is not None

    @property
    def updating(self) -> bool:
        """An update (network or offline bundle) is in progress."""
        return self._state == "updating" or (
            self._update_task is not None and not self._update_task.done()
        )

    @property
    def installing(self) -> bool:
        """Whether the tag-pinned reinstall or an ``axol provision`` is running.

        Both rewrite the host (the tool env, system packages) and must not be
        cut short: the restart waits for them, and the panel's power actions
        are refused meanwhile.
        """
        return self._env_lock.locked()

    def ensure_provisioned(self) -> None:
        """Run the once-per-process ``axol provision`` startup heal (see below)."""
        self._ensure_provision_once()

    def _update_available(self) -> bool:
        """Newer code exists on this install's channel.

        On ``release``: a release tag with a strictly higher version. On
        ``main`` or ``branch``: the branch head is a different commit than the
        install.
        """
        if not self.enabled:
            return False
        if self._channel in ("main", "branch"):
            return (
                self._remote_commit is not None
                and self._commit is not None
                and self._remote_commit != self._commit
            )
        if self._version is None or self._remote_version is None:
            return False
        current = parse_version(self._version)
        latest = parse_version(self._remote_version)
        return current is not None and latest is not None and latest > current

    async def status(self, *, force: bool = False) -> dict[str, object]:
        """Snapshot for the control panel.

        With ``force`` (a fresh page load / explicit check), resolve the newest
        release tag synchronously -- bypassing the debounce -- so the response
        reflects reality immediately rather than a cached value up to a debounce
        window stale. Otherwise schedule a debounced background refresh and
        return the cached release (``None`` until the first ``git ls-remote``
        resolves), which keeps the steady-state poll cheap.

        Reads ``is_idle`` live so the UI can gate the Update button on a
        safe-to-restart server. If an upgrade landed while the server was busy,
        this also re-attempts the deferred restart.
        """
        if self._restart_pending:
            self._maybe_restart()
        if force:
            # Await an in-flight background check rather than racing a second
            # ls-remote against it; otherwise resolve now.
            if self._remote_task is not None and not self._remote_task.done():
                await self._remote_task
            else:
                await self.refresh_remote()
        else:
            self._schedule_remote_refresh()
        return {
            "enabled": self.enabled,
            "channel": self._channel,
            # The tracked branch on main or branch; None on release.
            "branch": self._branch,
            "version": self._version,
            "commit": self._commit,
            "remoteVersion": self._remote_version,
            # Head of the tracked branch (main on a release install).
            "remoteCommit": self._remote_commit,
            "mainCommit": self._main_commit,
            "updateAvailable": self._update_available(),
            # Safety fixes the installed version lacks, oldest release first,
            # so the UI can warn before the update. Empty when none or not
            # yet known.
            "safetyFixes": [fix.as_dict() for fix in self._safety_fixes],
            "idle": self._is_idle(),
            "state": self._state,
            # The channel being installed while updating; it differs from
            # ``channel`` during a switch. ``None`` when not updating.
            "target": self._target if self._state == "updating" else None,
            # The branch being installed when ``target`` is "branch".
            "targetBranch": (
                self._target_branch if self._state == "updating" else None
            ),
            # "bundle" while installing an uploaded offline bundle, whose
            # version is ``targetVersion``; None otherwise.
            "source": (
                "bundle"
                if self._state == "updating" and self._bundle is not None
                else None
            ),
            "targetVersion": (
                self._bundle.version
                if self._state == "updating" and self._bundle is not None
                else None
            ),
            "phase": self._phase,
            "error": self._error,
            "warning": self._provision_warning,
            "installing": self.installing,
        }

    def start(
        self,
        channel: str | None = None,
        *,
        branch: str | None = None,
        bundle: offline_bundle.Bundle | None = None,
        after_install: Callable[[], None] | None = None,
    ) -> tuple[bool, str | None]:
        """Begin a user-initiated upgrade; returns ``(started, reason)``.

        ``channel`` (``"release"``, ``"main"`` or ``"branch"`` with
        ``branch``) switches the install to that channel; ``None`` or the
        current channel and branch updates within it. A ``branch`` of ``main``
        is the main channel. Refuses
        (``started=False`` with a human-readable reason) for a dev checkout,
        for an unknown channel, when there is nothing newer to install, when
        an update is already running, or when an operation is running. The UI
        disables the button in those cases, but guard here too. On success the
        reinstall + provision run in the background and the process exits when
        idle so systemd relaunches the new code.

        ``bundle`` installs that extracted offline bundle instead (a release,
        so the install lands on the ``release`` channel); ``after_install``
        runs once it is installed and provisioned, before the restart.
        """
        if not self.enabled:
            return False, "not a release install"
        if bundle is not None:
            if channel is not None or branch is not None:
                return False, "choose a channel or a bundle, not both"
            if self._state == "updating" or (
                self._update_task is not None and not self._update_task.done()
            ):
                return False, "an update is already in progress"
            if bundle.extras != _EXTRAS or bundle.python != _PYTHON_VERSION:
                return False, "this bundle does not match this install"
            if not self._is_idle():
                return False, "server is busy; stop the running operation first"
            self._state = "updating"
            self._error = None
            self._target = "release"
            self._target_branch = None
            self._bundle = bundle
            self._after_bundle = after_install
            self._update_task = asyncio.create_task(self._run_update("release"))
            return True, None
        target = channel or self._channel
        if target not in CHANNELS:
            return False, f"unknown channel {target!r}"
        if target == "branch":
            target_branch = branch if channel is not None else self._branch
            if not target_branch:
                return False, "choose a branch"
            if not valid_branch(target_branch):
                return False, f"invalid branch name {target_branch!r}"
            if target_branch == _MAIN_BRANCH:
                target = "main"
        elif branch is not None:
            return False, "a branch only goes with the branch channel"
        else:
            target_branch = None
        if target == "main":
            target_branch = _MAIN_BRANCH
        if self._state == "updating" or (
            self._update_task is not None and not self._update_task.done()
        ):
            return False, "an update is already in progress"
        switching = (target, target_branch) != (self._channel, self._branch)
        if not switching and not self._update_available():
            return False, "no update available"
        if switching and target == "release" and self._remote_tag is None:
            return False, "the latest release is not known yet; check the network"
        if not self._is_idle():
            return False, "server is busy; stop the running operation first"
        self._state = "updating"
        self._error = None
        self._target = target
        self._target_branch = target_branch
        self._bundle = None
        self._after_bundle = None
        self._update_task = asyncio.create_task(self._run_update(target, target_branch))
        return True, None

    def _schedule_remote_refresh(self) -> None:
        """Kick off a debounced ``git ls-remote --tags`` if the cache is stale.

        Gated on a release install, not on ``enabled``: a release install
        without ``uv`` can't update itself, but the panel still shows it the
        newest release and the safety fixes it lacks.
        """
        if not self.release_install:
            return
        if self._remote_task is not None and not self._remote_task.done():
            return
        now = time.monotonic()
        # Honor the debounce even after a failed/empty resolve (``_remote_checked_at``
        # is stamped regardless) so a poll loop can't spawn ls-remote continuously
        # when offline. The initial 0.0 lets the first poll through.
        if (
            self._remote_checked_at
            and now - self._remote_checked_at < _REMOTE_DEBOUNCE_S
        ):
            return
        # On Python 3.12, if the service shuts down in the few milliseconds
        # while this spawns git, asyncio.run hangs at exit (fixed in 3.13) and
        # systemd stops the service at its stop timeout.
        self._remote_task = asyncio.create_task(self.refresh_remote())

    async def refresh_remote(self) -> None:
        """Resolve the newest release tag via read-only ``git ls-remote --tags``.

        Updates the cache only; never upgrades. Cheap and safe on a steady-state
        install (unlike the reinstall, which would prune the camera stack),
        which is why the indicator can poll it freely.
        """
        if not self.release_install:
            self._remote_checked_at = time.monotonic()
            return
        url = self._repo_url()
        tracked = self._branch or _MAIN_BRANCH
        patterns = ["refs/tags/v*", f"refs/heads/{_MAIN_BRANCH}"]
        if tracked != _MAIN_BRANCH:
            patterns.append(f"refs/heads/{tracked}")
        refs = await self._ls_remote(url, *patterns)
        self._remote_checked_at = time.monotonic()
        if refs is None:
            return
        latest = self._latest_release(refs)
        if latest is not None:
            self._remote_tag, self._remote_version = latest
        heads = {ref: sha for sha, ref in refs}
        main = heads.get(f"refs/heads/{_MAIN_BRANCH}")
        if main is not None:
            self._main_commit = main
        head = heads.get(f"refs/heads/{tracked}")
        if head is not None:
            self._remote_commit = head
        elif tracked != _MAIN_BRANCH:
            # The branch was deleted (merged, say): nothing to update to.
            self._remote_commit = None
        await self._refresh_safety()

    async def _refresh_safety(self) -> None:
        """Find the safety fixes the installed version lacks, once per release.

        Fetches the newest release's ``almond_axol/safety_fixes.json`` (the
        install's own copy cannot list fixes released after it) and keeps the
        entries newer than the installed version. Runs once per newest
        release found; a failed fetch (a 404 included) is retried after
        ``_SAFETY_RETRY_S``. Logs the fixes when there are any, so the
        service log warns too.
        """
        async with self._safety_lock:
            await self._refresh_safety_locked()

    async def _refresh_safety_locked(self) -> None:
        # Snapshot the release this fetch is for: a concurrent refresh can
        # find a newer one while the fetch is in flight.
        tag, remote_version = self._remote_tag, self._remote_version
        if remote_version is None or self._version is None:
            return
        if self._safety_for == remote_version:
            return
        current = safety_fixes.parse_version(self._version)
        latest = safety_fixes.parse_version(remote_version)
        if current is None or latest is None or latest <= current:
            self._safety_fixes = []
            self._safety_for = remote_version
            return
        now = time.monotonic()
        if (
            self._safety_tried_for == remote_version
            and now - self._safety_checked_at < _SAFETY_RETRY_S
        ):
            return
        self._safety_tried_for = remote_version
        self._safety_checked_at = now
        url = self._repo_url()
        ref = tag or _MAIN_BRANCH
        if safety_fixes.raw_url(url, ref) is None:
            # Not a GitHub repository: there is no file to fetch.
            self._safety_for = remote_version
            return
        fetched = await asyncio.to_thread(safety_fixes.fetch, url, ref)
        if fetched is None or self._remote_version != remote_version:
            # Failed, or a newer release appeared meanwhile: the next
            # refresh fetches again.
            return
        self._safety_for = remote_version
        self._safety_fixes = safety_fixes.missing(
            fetched, self._version, remote_version
        )
        for line in safety_fixes.warning_lines(self._safety_fixes):
            _logger.warning("self-update: %s", line)

    async def latest_release(self) -> tuple[str, str] | None:
        """``(tag, version)`` of the newest release on this install's repository.

        A read-only ``git ls-remote``, for any install (a dev checkout too);
        ``None`` when the repository can't be reached. Unlike
        :meth:`refresh_remote`, it changes nothing on the updater.
        """
        return await self._resolve_latest_release(self._repo_url())

    async def branches(self, *, force: bool = False) -> list[str] | None:
        """Branch names on the repository, ``main`` first, for the picker.

        A read-only ``git ls-remote --heads``, cached for the debounce window
        unless ``force``. ``None`` when the repository can't be reached and
        nothing is cached.
        """
        now = time.monotonic()
        if (
            not force
            and self._branches is not None
            and now - self._branches_checked_at < _REMOTE_DEBOUNCE_S
        ):
            return self._branches
        refs = await self._ls_remote(self._repo_url(), "refs/heads/*")
        if refs is None:
            return self._branches
        names = sorted(
            {
                ref[len("refs/heads/") :]
                for _sha, ref in refs
                if ref.startswith("refs/heads/")
                and valid_branch(ref[len("refs/heads/") :])
            }
        )
        if _MAIN_BRANCH in names:
            names.remove(_MAIN_BRANCH)
            names.insert(0, _MAIN_BRANCH)
        self._branches = names
        self._branches_checked_at = now
        return names

    def _repo_url(self) -> str:
        """Where releases and main live for this install.

        Git installs use their own origin (forks see their own releases and
        main); index installs carry no repository metadata, so use the
        canonical repo.
        """
        return self._origin[0] if self._origin is not None else _REPO_URL

    async def _ls_remote(
        self, url: str, *patterns: str
    ) -> list[tuple[str, str]] | None:
        """``(sha, ref)`` pairs from a read-only ``git ls-remote``; ``None`` on failure."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "git",
                "ls-remote",
                url,
                *patterns,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            out, _ = await proc.communicate()
        except OSError as exc:
            _logger.warning("self-update: could not run git ls-remote: %s", exc)
            return None
        if proc.returncode != 0:
            return None
        refs: list[tuple[str, str]] = []
        for line in out.decode("utf-8", "replace").splitlines():
            parts = line.split()
            if len(parts) == 2:
                refs.append((parts[0], parts[1]))
        return refs

    async def _resolve_latest_release(self, url: str) -> tuple[str, str] | None:
        """``(tag, version)`` of the highest release tag, via ``git ls-remote``.

        Read-only and cheap, so it drives the polled "update available"
        indicator without touching the install. ``None`` on any failure
        (offline, no release tags yet); the caller keeps the last known value.
        """
        refs = await self._ls_remote(url, "refs/tags/v*")
        return None if refs is None else self._latest_release(refs)

    @staticmethod
    def _latest_release(refs: list[tuple[str, str]]) -> tuple[str, str] | None:
        """``(tag, version)`` of the highest ``vX.Y.Z`` tag among ``refs``."""
        best: tuple[tuple[int, ...], str] | None = None
        for _sha, ref in refs:
            if not ref.startswith("refs/tags/"):
                continue
            # Annotated tags are also listed peeled as "<tag>^{}"; the tag name
            # is the same either way, so just strip the marker.
            tag = ref[len("refs/tags/") :].removesuffix("^{}")
            version = parse_version(tag)
            if version is None:
                continue
            if best is None or version > best[0]:
                best = (version, tag)
        if best is None:
            return None
        return best[1], ".".join(str(part) for part in best[0])

    def _fail(self, message: str) -> None:
        """Record an update failure for the UI and log it."""
        _logger.warning("self-update: %s", message)
        self._error = message
        self._state = "error"
        self._phase = None

    async def _run_update(
        self, channel: str | None = None, branch: str | None = None
    ) -> None:
        # The destructive part of the flow, run only on an explicit request.
        # The `uv tool install --force` rewrites the whole tool env (pruning
        # pyzed/PyGObject), so it must not overlap an `axol provision`
        # installing them into that same env (a concurrent startup heal). Both
        # take ``_env_lock``; we release it before the post-upgrade
        # `_provision()` below, which re-acquires it (the lock is not reentrant).
        channel = channel or self._channel
        if channel == "main":
            branch = _MAIN_BRANCH
        elif channel == "branch":
            branch = branch or self._branch
        bundle = self._bundle
        # Extra arguments and environment for an offline bundle install.
        source_args: list[str] = []
        step_env: dict[str, str] | None = None
        try:
            if not self.release_install:
                self._fail("no release to install")
                return
            if bundle is not None:
                target = f"v{bundle.version} (offline bundle)"
                requirement = bundle.requirement
                # Find-links, never the wheel's path: a path install records
                # a direct URL and the host would stop being a release install.
                source_args = [
                    "--offline",
                    "--no-index",
                    "--find-links",
                    str(bundle.wheels),
                ]
                step_env = {offline_bundle.ENV: str(bundle.root)}
            elif channel in ("main", "branch"):
                if not branch or not valid_branch(branch):
                    self._fail(f"invalid branch name {branch!r}")
                    return
                url = self._repo_url()
                refs = await self._ls_remote(url, f"refs/heads/{branch}")
                if refs is None:
                    self._fail("could not reach the repository; check the network")
                    return
                head = next(
                    (sha for sha, ref in refs if ref == f"refs/heads/{branch}"), None
                )
                if head is None:
                    self._fail(f"branch {branch!r} not found")
                    return
                # The branch, not a pinned commit: uv records the requested
                # revision, which is how the next start knows what it tracks.
                target = f"{branch} ({head[:7]})"
                requirement = f"{_PACKAGE}[{_EXTRAS}] @ git+{url}@{branch}"
            else:
                if self._remote_tag is None:
                    self._fail("no release to install")
                    return
                # Snapshot the release being installed: a background status
                # poll could refresh the cached remote mid-update.
                tag, target_version = self._remote_tag, self._remote_version
                target = tag
                # Reinstall pinned to the newest release's version, from PyPI
                # (the release workflow publishes every release there; GitHub
                # tags stay the source of truth for what the newest release
                # *is*). `uv tool upgrade` cannot be used here: it re-resolves
                # the originally requested version, so it would never move to
                # a new release. The requirement mirrors the hosted installer's.
                requirement = (
                    f"{_PACKAGE}[{_EXTRAS}]=={target_version or tag.lstrip('v')}"
                )
            self._phase = "upgrading"
            async with self._env_lock:
                try:
                    returncode, lines = await _run_step(
                        [
                            "uv",
                            "tool",
                            "install",
                            "--python",
                            _PYTHON_VERSION,
                            "--force",
                            # Always reinstall the package itself: moving
                            # between main and a release of the same version
                            # must not count as already satisfied.
                            "--reinstall-package",
                            _PACKAGE,
                            *source_args,
                            requirement,
                        ],
                        name="uv-tool-install",
                        timeout=_UV_INSTALL_TIMEOUT_S,
                        env=step_env,
                    )
                except OSError as exc:
                    self._fail(f"could not run uv: {exc}")
                    return
                last = lines[-1] if lines else None
                if returncode is None:
                    self._fail(
                        f"uv tool install timed out after "
                        f"{_UV_INSTALL_TIMEOUT_S / 60:.0f} min "
                        f"(last output: {last or 'none'})"
                    )
                    return
                if returncode != 0:
                    self._fail(f"uv tool install failed: {last or 'no output'}")
                    return

            # The reinstall rebuilt the env, so reprovision before restarting
            # onto the new code (pyzed/PyGObject were pruned).
            self._phase = "provisioning"
            if not await self._provision(require_rt=True, env=step_env):
                self._fail(self._provision_failure_message())
                return
            if bundle is not None and self._after_bundle is not None:
                # Installed: the uploaded bundle is no longer needed.
                try:
                    self._after_bundle()
                except Exception as exc:  # noqa: BLE001 - cleanup only
                    _logger.warning("self-update: bundle cleanup failed: %s", exc)

            self._reboot_reasons = reboot.pending()

            # The install succeeded, so the target is what's on disk now.
            # Deliberately don't re-read the installed version through
            # importlib.metadata here: its path caches can still serve this
            # process the pre-install metadata, which would make a real upgrade
            # look like a no-op and skip the restart. `start()` only runs for
            # newer code or a channel switch, so a successful install always
            # warrants the restart.
            _logger.info(
                "self-update: installed %s (from %s v%s); restarting when idle",
                target,
                self._channel,
                self._version,
            )
            self._phase = "restarting"
            self._restart_pending = True
            self._maybe_restart()
        except Exception as exc:  # noqa: BLE001 - surface to the UI
            self._fail(f"{type(exc).__name__}: {exc}")

    def _ensure_provision_once(self) -> None:
        """Provision system deps once per process, in the background.

        The upgrade reinstall is performed by the *old* code, so a host that
        upgraded *into* this build never ran ``axol provision`` for it. Run it
        on the first control-panel contact after we (re)start onto code that
        needs it; ``axol provision`` is idempotent, so it's a cheap no-op once
        satisfied. Gated to real (git) tool installs, like the updater itself.
        """
        if self._provision_started or not self.enabled:
            return
        self._provision_started = True
        asyncio.create_task(self._provision_on_startup(), name="axol-startup-provision")

    async def _provision_on_startup(self) -> None:
        """Run the strict startup heal and surface failure in update status."""
        if await self._provision(require_rt=True):
            reasons = reboot.pending()
            # A concurrent update's own provision owns the reboot decision.
            if reasons and self._state != "updating":
                _logger.info("startup provision: reboot required (%s)", reasons)
                self._reboot_reasons = reasons
                # No new code to restart onto: if the reboot can't happen,
                # restarting the service would only rerun this heal forever.
                self._reboot_only = True
                self._restart_pending = True
                self._maybe_restart()
            return
        # If an update began while the startup heal held the environment lock,
        # its own strict provision pass will report the authoritative outcome.
        if self._state != "updating":
            self._fail(self._provision_failure_message())

    def _provision_failure_message(self) -> str:
        """The UI error for a failed ``axol provision``, naming the failed step."""
        detail = self._provision_failure or "no output"
        return f"axol provision failed: {detail} (see service logs)"

    async def _provision(
        self, *, require_rt: bool = False, env: dict[str, str] | None = None
    ) -> bool:
        """Provision system deps, optionally requiring a working ``axol-rt``.

        The upgrade reinstall rebuilds the tool env and drops everything that
        isn't a PyPI dependency (pyzed, PyGObject); ``axol provision`` reinstalls
        them and (re)builds the patched zedxonesrc/zedsrc plugins. It is the
        exact command the hosted installer runs, so the two can't drift. Its
        steps are warning-only and self-gating by default; ``require_rt`` adds
        the CLI's ``--require-rt`` flag because, unlike an optional camera
        stack, the control core must be current before an update can restart.
        Return whether the command succeeded. Takes ``_env_lock`` so it can't
        overlap another provision or the upgrade reinstall (both also rewrite
        the tool env).
        """
        self._provision_failure = None
        self._provision_warning = None
        axol = shutil.which("axol")
        if axol is None:
            _logger.warning("self-update: axol not on PATH; cannot provision")
            self._provision_failure = "axol not on PATH"
            return False
        # Never let provision reboot under us: `_maybe_restart` does, when idle.
        command = [axol, "provision", "--no-reboot"]
        if require_rt:
            command.append("--require-rt")
        step_env = {
            **(env or {}),
            _PROVISION_BUDGET_ENV: str(int(_PROVISION_OPTIONAL_TIMEOUT_S)),
        }
        async with self._env_lock:
            try:
                returncode, lines = await _run_step(
                    command,
                    name="axol-provision",
                    timeout=_PROVISION_TIMEOUT_S,
                    env=step_env,
                    then=(_PROVISION_REQUIRED_DONE, _PROVISION_OPTIONAL_TIMEOUT_S),
                )
            except OSError as exc:
                _logger.warning("self-update: could not run axol provisioning: %s", exc)
                self._provision_failure = f"could not run axol: {exc}"
                return False
        last = lines[-1] if lines else None
        if returncode is None:
            if any(line.startswith(_PROVISION_REQUIRED_DONE) for line in lines):
                # The core is current; only optional steps ran out of time.
                # The startup heal after the restart finishes them.
                self._provision_warning = (
                    "Some optional setup steps did not finish within "
                    f"{_PROVISION_OPTIONAL_TIMEOUT_S / 60:.0f} min. Axol works "
                    "without them, and they run again the next time Axol "
                    f"starts. Last output: {last or 'none'}"
                )
                _logger.warning("self-update: %s", self._provision_warning)
                return True
            self._provision_failure = (
                f"timed out after {_PROVISION_TIMEOUT_S / 60:.0f} min "
                f"(last output: {last or 'none'})"
            )
            return False
        if returncode != 0:
            # `axol provision` ends with "Provisioning failed for: <steps>. ..."
            self._provision_failure = last or f"exit {returncode}"
            _logger.warning(
                "self-update: `axol provision` failed (%s): %s",
                returncode,
                self._provision_failure,
            )
            return False
        # Optional features (Lighthouse tracking, the patched camera plugins)
        # that failed to install do not block the update; surface them.
        self._provision_warning = next(
            (
                line
                for line in reversed(lines)
                if line.startswith(_OPTIONAL_FAILURE_PREFIX)
            ),
            None,
        )
        if self._provision_warning is not None:
            _logger.warning("self-update: %s", self._provision_warning)
        suffix = " (axol-rt verified)" if require_rt else ""
        _logger.info("self-update: provisioning complete%s", suffix)
        return True

    def _maybe_restart(self) -> None:
        if not self._is_idle():
            _logger.info("self-update: server busy; restart deferred")
            return
        if self.installing:
            # Exiting would take the provision's children down with the
            # service (a package-manager run itself survives; see
            # utils.packages). The next status poll retries.
            _logger.info("self-update: provisioning in progress; restart deferred")
            return
        if self._reboot_reasons:
            self._restart_pending = False
            self._phase = "rebooting"
            try:
                if reboot.reboot_host(self._reboot_reasons):
                    return
            except Exception as exc:  # noqa: BLE001 - fall back to a restart
                _logger.warning("self-update: reboot failed: %s", exc)
            # Loop guard tripped or the reboot failed: the reboot is left for
            # the operator. After an upgrade, still move onto the new code.
            self._reboot_reasons = []
            if self._reboot_only:
                self._phase = None
                return
        _logger.info("self-update: exiting for restart (systemd relaunches)")
        # Skip uvicorn's graceful shutdown: there is nothing running (is_idle)
        # and a clean, immediate exit lets systemd relaunch right away.
        os._exit(_RESTART_EXIT_CODE)
