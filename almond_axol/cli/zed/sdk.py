"""Keep the ZED SDK at the pinned release (``axol zed.sdk``).

Stereolabs builds one SDK installer per L4T release. This module pins the
installer for each L4T a pinned GMSL driver (:mod:`.driver`) targets, and
upgrades an older SDK to it. It never downgrades, and never installs an SDK on
a host that has neither an SDK nor a GMSL camera driver.

The SDK is upgraded only once every installed GMSL driver is at its pin
(:func:`.driver.drivers_current`): a newer SDK on an older ``ZEDX_Daemon``
restarts ``nvargus-daemon`` under live captures. ``axol provision`` runs the
driver step first, then this one, then rebuilds what links against the SDK
(pyzed, the patched GStreamer plugins), which notice the version change.

The installer runs as root and is executed only from a root-only cache after
its SHA-256 matched the pin, so an operator-writable file is never run. An
interactive run escalates the whole download-and-install through ``sudo``.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ...utils.packages import package_manager_command
from ...utils.state_files import secure_ensure_directory
from ...utils.sudo import run_root
from . import driver
from .download import atomic_https_download


@dataclass(frozen=True)
class _Release:
    """One L4T release's pinned ZED SDK installer."""

    l4t: tuple[str, str]
    version: str
    # Almond's mirror first, then Stereolabs: one digest guards both.
    url: str
    fallback_url: str
    # SHA-256 of the installer reviewed when the pin was added (Stereolabs
    # publishes no checksum). A mismatch fails closed.
    sha256: str

    @property
    def installer_name(self) -> str:
        return self.url.rsplit("/", 1)[-1]


_MIRROR_BASE_URL = "https://downloads.almond.bot/stereolabs/zedsdk"
_VENDOR_BASE_URL = "https://download.stereolabs.com/zedsdk"


def _pin(l4t: tuple[str, str], version: str, sha256: str) -> _Release:
    release = ".".join(l4t)
    name = f"ZED_SDK_Tegra_L4T{release}_v{version}.zstd.run"
    minor = ".".join(version.split(".")[:2])
    return _Release(
        l4t=l4t,
        version=version,
        url=f"{_MIRROR_BASE_URL}/{minor}/{name}",
        fallback_url=f"{_VENDOR_BASE_URL}/{version}/l4t{release}/jetsons",
        sha256=sha256,
    )


# The latest ZED SDK (www.stereolabs.com/developers/release) for each L4T a
# pinned driver targets. L4T 39.2 is the TensorRT 10 build JetPack 7.2 ships
# with (Thor and AGX Orin); L4T 36.4 is JetPack 6.1/6.2 (ZED Box Orin NX).
_RELEASES: tuple[_Release, ...] = (
    _pin(
        ("36", "4"),
        "5.6.1",
        "824cb0379b6450b298135c2fa67d6bc10d4b6d81c77ef02a59096df77c54b878",
    ),
    _pin(
        ("39", "2"),
        "5.6.1",
        "acb9ad54dd379b22cd91376d99ad9f283e4a8ed41afa34398d7dbc59202f8cbd",
    ),
)
_RELEASES_BY_L4T = {release.l4t: release for release in _RELEASES}

_ZED_DIR = Path("/usr/local/zed")
_VERSION_HEADER = _ZED_DIR / "include" / "sl" / "Camera.hpp"
_VERSION_RE = {
    part: re.compile(rf"ZED_SDK_{part}_VERSION\s+(\d+)")
    for part in ("MAJOR", "MINOR", "PATCH")
}
_INSTALLER_MAX_BYTES = 512 * 1024 * 1024
_ROOT_CACHE_DIR = Path("/var/cache/almond-axol/zed-sdk")
# Held while an install runs (gone after a reboot, as the install is).
_LOCK = Path("/run/almond-axol-zed-sdk.lock")
# Runs the installer ($1), gives the SDK's folder ($2) back to its owner ($3),
# and only then removes the installer: one left in the cache means the install
# didn't finish (_unfinished), and is there for the next try.
# skip_python: axol installs pyzed into its own environment.
_INSTALL_SCRIPT = """\
sh "$1" --nox11 --accept -- silent skip_python || exit
[ -z "$3" ] || chown -R "$3" "$2" || exit
rm -f "$1"
"""


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def installed_version() -> str | None:
    """The installed SDK's ``major.minor.patch``, or None without one."""
    try:
        text = _VERSION_HEADER.read_text()
    except OSError:
        return None
    parts = [_VERSION_RE[key].search(text) for key in ("MAJOR", "MINOR", "PATCH")]
    if any(match is None for match in parts):
        return None
    return ".".join(match.group(1) for match in parts if match)


def _running_l4t() -> tuple[str, str] | None:
    try:
        first_line = driver._L4T_RELEASE_FILE.read_text().splitlines()[0]  # noqa: SLF001
    except (OSError, IndexError):
        return None
    match = re.search(r"R(\d+)\s*\(release\),\s*REVISION:\s*(\d+)", first_line)
    return None if match is None else (match.group(1), match.group(2))


def _check_installer(path: Path, release: _Release) -> None:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("downloaded ZED SDK installer is not a regular file")
    with path.open("rb") as artifact:
        digest = hashlib.file_digest(artifact, "sha256").hexdigest()
    if digest != release.sha256:
        raise RuntimeError(
            f"ZED SDK {release.version} installer SHA-256 does not match the "
            "reviewed file; refusing to run changed vendor bytes. Review the "
            "replacement and update the pin in almond_axol/cli/zed/sdk.py"
        )


def _fetch_installer(release: _Release, path: Path) -> None:
    """Download into the root-only cache, mirror first, and verify it."""
    if path.exists():
        try:
            _check_installer(path, release)
            print(f"Already downloaded: {path}")
            return
        except RuntimeError:
            path.unlink(missing_ok=True)
    errors: list[str] = []
    for url in (release.url, release.fallback_url):
        print(f"Downloading {url}", flush=True)
        try:
            atomic_https_download(
                url,
                path,
                max_bytes=_INSTALLER_MAX_BYTES,
                validate=lambda candidate: _check_installer(candidate, release),
            )
            return
        except Exception as exc:  # noqa: BLE001 - try the next server
            errors.append(f"{url}: {exc}")
    raise RuntimeError(
        f"could not download ZED SDK {release.version}: " + "; ".join(errors)
    )


def _install_as_root(release: _Release) -> None:
    """Download, verify and run the pinned installer (needs root)."""
    if os.geteuid() != 0:
        raise PermissionError("the ZED SDK installer must run as root")
    secure_ensure_directory(_ROOT_CACHE_DIR, mode=0o700)
    with _install_lock() as lock:
        installer = _ROOT_CACHE_DIR / release.installer_name
        _fetch_installer(release, installer)
        # A normal install leaves /usr/local/zed owned by the operator; the
        # silent root install would hand everything it writes to root. Restore
        # the owner.
        try:
            owner = _ZED_DIR.stat()
        except OSError:
            owner = None
        keep = owner is not None and owner.st_uid != 0
        print(f"Installing ZED SDK {release.version} (takes several minutes)...")
        with tempfile.TemporaryDirectory(dir=_ROOT_CACHE_DIR) as workdir:
            # Out of reach of a kill aimed at this process, as every package
            # install (utils.packages): the installer writes the header that
            # names its version long before it is done. It holds the lock too.
            proc = subprocess.run(
                package_manager_command(
                    [
                        "sh",
                        "-c",
                        _INSTALL_SCRIPT,
                        "sh",
                        str(installer),
                        str(_ZED_DIR),
                        f"{owner.st_uid}:{owner.st_gid}" if keep else "",
                    ]
                ),
                cwd=workdir,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=(lock,),
            )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"the ZED SDK installer failed:\n{tail}")
    found = installed_version()
    if found != release.version:
        raise RuntimeError(
            f"ZED SDK {release.version} is not in {_ZED_DIR} after installing "
            f"(found {found or 'none'})"
        )


@contextlib.contextmanager
def _install_lock() -> Iterator[int]:
    """Hold the lock :func:`installing` looks at, waiting for an install that
    outlived the run that started it. Yields its file descriptor."""
    fd = os.open(_LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def installing() -> bool:
    """Whether the ZED SDK is being replaced now: no camera may be opened."""
    try:
        fd = os.open(_LOCK, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def _unfinished(release: _Release) -> bool:
    """Whether an install of ``release`` began and didn't finish: the
    installer stays in the cache until it has."""
    return os.path.exists(_ROOT_CACHE_DIR / release.installer_name)


def ensure() -> bool:
    """Upgrade the ZED SDK to the pinned release when it is older.

    Returns True when the SDK was installed or upgraded. Self-gating, so it is
    safe on every host: a quiet no-op without an SDK or a GMSL camera driver,
    on an L4T without a pin, or when the SDK is already at or past its pin.
    """
    installed = installed_version()
    if installed is None and not driver._installed_driver_packages():  # noqa: SLF001
        return False
    l4t = _running_l4t()
    release = _RELEASES_BY_L4T.get(l4t) if l4t else None
    if release is None:
        if installed is not None:
            print(
                f"ZED SDK {installed}: no pinned SDK for this L4T release; "
                "leaving it as is."
            )
        return False
    unfinished = _unfinished(release)
    if (
        installed is not None
        and _version_tuple(installed) >= _version_tuple(release.version)
        and not (unfinished and installed == release.version)
    ):
        print(f"ZED SDK {installed} already >= {release.version}.")
        return False
    if not driver.drivers_current():
        print(
            f"WARNING: not installing ZED SDK {release.version}: the camera "
            "driver must be updated first. Run `axol zed.driver`, reboot, then "
            "run this again.",
            file=sys.stderr,
        )
        return False
    print(
        f"ZED SDK {installed or 'not installed'}: installing the pinned "
        f"{release.version}."
    )
    if os.geteuid() == 0:
        _install_as_root(release)
    else:
        print("Downloading and installing as root (requires sudo)...", flush=True)
        run_root(
            [sys.executable, "-m", "almond_axol.cli.zed.sdk", "--install-pinned"],
            check=True,
        )
    print(f"ZED SDK {release.version} installed.")
    return True


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``zed.sdk`` subcommand."""
    subparsers.add_parser(
        "zed.sdk",
        help="Upgrade the ZED SDK to the release this version of axol pins.",
    ).set_defaults(func=run)


def run(_args: object = None) -> None:
    """Ensure the pinned ZED SDK is installed."""
    try:
        if not ensure() and installed_version() is None:
            print("No ZED SDK or GMSL camera driver on this computer; nothing to do.")
    except Exception as exc:  # noqa: BLE001 - network/installer failures land here
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


def _module_main() -> None:
    """Entry point for the narrow interactive-sudo install helper."""
    if sys.argv[1:] != ["--install-pinned"]:
        raise SystemExit("this module entry point only supports --install-pinned")
    l4t = _running_l4t()
    release = _RELEASES_BY_L4T.get(l4t) if l4t else None
    if release is None:
        raise SystemExit("ERROR: no pinned ZED SDK for this L4T release")
    try:
        _install_as_root(release)
    except Exception as exc:  # noqa: BLE001 - concise sudo helper failure
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    _module_main()
