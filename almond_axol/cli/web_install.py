"""
axol web.install

Build the control panel and VR app (``web/``) for a git install, so ``axol
serve`` hosts them on a host that follows the ``main`` channel. Runs as a step
of ``axol provision``, and standalone:

    axol web.install

Release wheels already carry the built UI: the release workflow stages
``web/app/dist`` into ``almond_axol/serve/ui`` before ``uv build``. That
directory is gitignored, so a wheel built from git (``uv tool install
"almond-axol @ git+<repo>@main"``, which is what switching to the main channel
runs) has no UI, and ``axol serve`` would serve only the API. This step fills
the gap:

* **Which installs** — only git installs. Index (PyPI) installs and offline
  bundles ship the UI; a development checkout serves its own ``web/app/dist``
  (``axol serve`` prefers it) and the developer builds that themselves.
* **Node** — a pinned Node.js release, downloaded once into ``~/.almond/node``
  and checked against its SHA-256. On a platform without a pinned build, a
  ``node`` on PATH at least :data:`_MIN_NODE_MAJOR` is used instead.
* **Sources** — the repository at the installed package's PEP 610 commit,
  shallow-fetched into ``~/.almond/web-src`` (the same scheme as
  :mod:`almond_axol.rt.install`).
* **Output** — ``npm ci && npm run build`` in ``web/``, then the bundle is
  swapped into ``almond_axol/serve/ui``, the same place a release wheel ships
  it, and the commit is stamped beside it. A reinstall replaces the whole tool
  environment, bundle and stamp together, so the next provision rebuilds; a
  re-run at the same commit is a no-op.

The build bakes the installed commit into the bundle (``AXOL_BUILD_COMMIT``,
read by ``buildCommit()`` in ``web/app/vite.config.ts``), so the control panel
sees the UI and the backend on the same code.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

_logger = logging.getLogger(__name__)

_PACKAGE = "almond-axol"

_ALMOND_DIR = Path.home() / ".almond"
_SRC_CACHE = _ALMOND_DIR / "web-src"
_NODE_ROOT = _ALMOND_DIR / "node"

# Where a release wheel ships the bundle, and where `axol serve` looks for it
# in an installed package (almond_axol.cli.serve._static_dir_candidates).
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_UI_DIR = _PACKAGE_ROOT / "serve" / "ui"
# Outside the served directory, so the SPA mount never serves it.
_STAMP = _PACKAGE_ROOT / "serve" / ".ui-commit"

# Pinned Node.js (the LTS line web/.nvmrc names). The hashes are the official
# SHASUMS256.txt entries for these tarballs.
_NODE_VERSION = "24.22.3"
_NODE_SHA256 = {
    "arm64": "6e51a2ada00f0011cc266f65d98922b403d7ad88f809ca2aa615a5fe1ce6e86c",
    "x64": "4f2b175a6d53a5c617a80dba2676238a0688cef28c6da4eba35c7d844e66fcfb",
}
_MACHINE_ARCH = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "x64", "amd64": "x64"}
# The oldest Node the web build supports (CI and the release workflow use 22).
_MIN_NODE_MAJOR = 22

_DOWNLOAD_TIMEOUT = 300.0
_FETCH_TIMEOUT = 300.0
_NPM_CI_TIMEOUT = 600.0
_BUILD_TIMEOUT = 600.0


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``web.install`` subcommand."""
    subparsers.add_parser(
        "web.install",
        help=(
            "Build the control panel and VR app for a git (main channel) "
            "install, so axol serve hosts them (Node.js downloaded if needed)."
        ),
    ).set_defaults(func=run)


def _dev_checkout() -> bool:
    """Whether this package runs from a repository checkout with ``web/`` beside it."""
    return (_PACKAGE_ROOT.parent / "web" / "package.json").is_file()


_INDEX = "index"
_OTHER = "other"


def _install_origin() -> tuple[str, str] | str:
    """``(url, commit)`` for a git install, else :data:`_INDEX` or :data:`_OTHER`.

    PEP 610: an index (PyPI) install has no ``direct_url.json``. A directory
    or wheel-file install has one without a commit, so there is nothing to
    fetch and build.
    """
    try:
        raw = distribution(_PACKAGE).read_text("direct_url.json")
    except PackageNotFoundError:
        return _OTHER
    if not raw:
        return _INDEX
    try:
        data = json.loads(raw)
    except ValueError:
        return _OTHER
    url = data.get("url") or ""
    if url.startswith("git+"):
        url = url[len("git+") :]
    commit = (data.get("vcs_info") or {}).get("commit_id")
    if url and commit:
        return url, commit
    return _OTHER


def _built_commit() -> str | None:
    """The commit the installed bundle was built from, when this step built it."""
    if not (_UI_DIR / "index.html").is_file():
        return None
    try:
        return _STAMP.read_text().strip() or None
    except OSError:
        return None


def _node_major(node: str) -> int | None:
    try:
        out = subprocess.run(
            [node, "--version"], capture_output=True, text=True, timeout=10.0
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.match(r"v(\d+)\.", out.strip())
    return int(match.group(1)) if match else None


def _download_node(arch: str, dest: Path) -> None:
    """Download, verify and unpack the pinned Node.js tarball into ``dest``."""
    name = f"node-v{_NODE_VERSION}-linux-{arch}"
    url = f"https://nodejs.org/dist/v{_NODE_VERSION}/{name}.tar.xz"
    print(f"Downloading Node.js {_NODE_VERSION} ({url}) ...")
    _NODE_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=_NODE_ROOT) as tmp:
        archive = Path(tmp) / f"{name}.tar.xz"
        digest = hashlib.sha256()
        with (
            urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT) as resp,
            archive.open("wb") as out,
        ):
            while chunk := resp.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != _NODE_SHA256[arch]:
            raise RuntimeError(
                f"Node.js download {url} failed its checksum; check the network "
                "and run `axol web.install` again"
            )
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        unpacked = Path(tmp) / name
        if not (unpacked / "bin" / "node").is_file():
            raise RuntimeError(f"{url} did not contain bin/node")
        if dest.exists():
            shutil.rmtree(dest)
        unpacked.rename(dest)


def _ensure_node() -> Path:
    """The ``bin`` directory of a Node.js the web build can use."""
    arch = _MACHINE_ARCH.get(platform.machine().lower())
    if sys.platform == "linux" and arch is not None:
        home = _NODE_ROOT / f"node-v{_NODE_VERSION}-linux-{arch}"
        node = home / "bin" / "node"
        if not (node.is_file() and _node_major(str(node)) is not None):
            _download_node(arch, home)
        return home / "bin"
    node = shutil.which("node")
    major = _node_major(node) if node else None
    if node is None or major is None or major < _MIN_NODE_MAJOR:
        raise RuntimeError(
            f"no Node.js {_MIN_NODE_MAJOR}+ on PATH, and no pinned Node.js "
            f"for {sys.platform}/{platform.machine()}. Install Node.js "
            f"{_MIN_NODE_MAJOR} or newer and run `axol web.install` again"
        )
    return Path(node).parent


def _fetch_sources(url: str, commit: str) -> Path:
    """Shallow-fetch ``commit`` into the source cache; returns its ``web/``."""
    _SRC_CACHE.mkdir(parents=True, exist_ok=True)
    if not (_SRC_CACHE / ".git").exists():
        subprocess.run(
            ["git", "init", "--quiet", str(_SRC_CACHE)],
            check=True,
            timeout=_FETCH_TIMEOUT,
        )
    git = ["git", "-C", str(_SRC_CACHE)]
    try:
        subprocess.run(
            [*git, "fetch", "--quiet", "--depth", "1", url, commit],
            check=True,
            timeout=_FETCH_TIMEOUT,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"could not fetch commit {commit} from {url}") from exc
    subprocess.run(
        [*git, "checkout", "--quiet", "--force", "FETCH_HEAD"],
        check=True,
        timeout=_FETCH_TIMEOUT,
    )
    web = _SRC_CACHE / "web"
    if not (web / "package.json").is_file():
        raise RuntimeError(f"{url}@{commit} has no web/ app to build")
    return web


def _build(web: Path, node_bin: Path, commit: str) -> Path:
    """``npm ci && npm run build`` in ``web``; returns ``app/dist``."""
    env = dict(os.environ)
    env["PATH"] = f"{node_bin}{os.pathsep}{env.get('PATH', '')}"
    env["AXOL_BUILD_COMMIT"] = commit
    env.update(
        npm_config_audit="false",
        npm_config_fund="false",
        npm_config_update_notifier="false",
    )
    npm = str(node_bin / "npm")
    print(f"Installing the web app's packages in {web} ...")
    subprocess.run(
        [npm, "ci", "--no-progress"],
        cwd=web,
        env=env,
        check=True,
        timeout=_NPM_CI_TIMEOUT,
    )
    print("Building the control panel and VR app ...")
    subprocess.run(
        [npm, "run", "build"],
        cwd=web,
        env=env,
        check=True,
        timeout=_BUILD_TIMEOUT,
    )
    dist = web / "app" / "dist"
    if not (dist / "index.html").is_file():
        raise RuntimeError("the web build finished but app/dist/index.html is missing")
    return dist


def _check_writable() -> None:
    """Fail before a long build when the bundle can't be installed afterwards."""
    parent = _UI_DIR.parent
    if not os.access(parent, os.W_OK):
        raise RuntimeError(
            f"no write access to {parent}; run `sudo axol web.install` "
            "(or `sudo axol provision`)"
        )


def _install(dist: Path, commit: str) -> None:
    """Swap the built bundle into the package and stamp its commit."""
    parent = _UI_DIR.parent
    staged = parent / "ui.new"
    retired = parent / "ui.old"
    for leftover in (staged, retired):
        if leftover.exists():
            shutil.rmtree(leftover)
    shutil.copytree(dist, staged)
    if _UI_DIR.exists():
        _UI_DIR.rename(retired)
    staged.rename(_UI_DIR)
    if retired.exists():
        shutil.rmtree(retired)
    _STAMP.write_text(commit + "\n")


def run(_args: object = None) -> None:
    """Build and install the web UI for a git install; idempotent."""
    if _dev_checkout():
        print(
            "Development checkout: axol serve uses web/app/dist. Build it with "
            "`npm ci && npm run build` in web/."
        )
        return
    origin = _install_origin()
    if isinstance(origin, str):
        if (_UI_DIR / "index.html").is_file():
            print("The control panel and VR app ship with this release.")
        else:
            print(
                "Not installed from git, so there is no control panel to build. "
                "Open https://axol.almond.bot to drive this computer."
            )
        return
    url, commit = origin
    if _built_commit() == commit:
        print(f"Control panel already built for commit {commit[:12]}.")
        return
    _check_writable()
    node_bin = _ensure_node()
    print(f"Fetching the web app sources ({url} @ {commit[:12]}) ...")
    web = _fetch_sources(url, commit)
    dist = _build(web, node_bin, commit)
    _install(dist, commit)
    # The packages are only needed to build; npm's cache keeps the next
    # `npm ci` fast without leaving a large node_modules on the host.
    shutil.rmtree(web / "node_modules", ignore_errors=True)
    print(f"Control panel built: {_UI_DIR} (commit {commit[:12]}).")
