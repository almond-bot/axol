"""The pinned ZED SDK install (``axol zed.sdk``)."""

from __future__ import annotations

import contextlib
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from almond_axol.cli.zed import driver, sdk

_L4T_39_2 = "# R39 (release), REVISION: 2.0, GCID: 45755727, BOARD: generic\n"
_THOR = sdk._RELEASES_BY_L4T[("39", "2")]  # noqa: SLF001


def _header(version: str) -> str:
    major, minor, patch_ = version.split(".")
    return (
        f"#define ZED_SDK_MAJOR_VERSION {major}\n"
        f"#define ZED_SDK_MINOR_VERSION {minor}\n"
        f"#define ZED_SDK_PATCH_VERSION {patch_}\n"
    )


class PinTests(unittest.TestCase):
    def test_every_driver_l4t_has_an_sdk_pin(self) -> None:
        self.assertEqual(
            {v.l4t for v in driver._VARIANTS},  # noqa: SLF001
            set(sdk._RELEASES_BY_L4T),  # noqa: SLF001
        )

    def test_pins_are_consistent(self) -> None:
        for release in sdk._RELEASES:  # noqa: SLF001
            with self.subTest(release.l4t):
                l4t = ".".join(release.l4t)
                self.assertRegex(release.sha256, r"^[0-9a-f]{64}$")
                self.assertEqual(
                    release.installer_name,
                    f"ZED_SDK_Tegra_L4T{l4t}_v{release.version}.zstd.run",
                )
                self.assertTrue(release.url.startswith("https://downloads.almond.bot/"))
                self.assertEqual(
                    release.fallback_url,
                    f"https://download.stereolabs.com/zedsdk/{release.version}"
                    f"/l4t{l4t}/jetsons",
                )


class EnsureTests(unittest.TestCase):
    def _host(
        self,
        *,
        sdk_version: str | None,
        drivers: dict[str, str],
        current: bool = True,
        euid: int = 0,
    ) -> contextlib.ExitStack:
        stack = contextlib.ExitStack()
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        header = directory / "Camera.hpp"
        if sdk_version is not None:
            header.write_text(_header(sdk_version))
        release_file = directory / "nv_tegra_release"
        release_file.write_text(_L4T_39_2)
        self.install = Mock()
        self.run_root = Mock()
        for target, name, value in (
            (sdk, "_VERSION_HEADER", header),
            (sdk, "_ROOT_CACHE_DIR", directory / "cache"),
            (driver, "_L4T_RELEASE_FILE", release_file),
            (driver, "_installed_driver_packages", Mock(return_value=drivers)),
            (driver, "drivers_current", Mock(return_value=current)),
            (sdk.os, "geteuid", Mock(return_value=euid)),
            (sdk, "_install_as_root", self.install),
            (sdk, "run_root", self.run_root),
            (sdk.sys, "stdout", Mock()),
            (sdk.sys, "stderr", Mock()),
        ):
            stack.enter_context(patch.object(target, name, value))
        return stack

    def test_no_sdk_and_no_driver_is_left_alone(self) -> None:
        with self._host(sdk_version=None, drivers={}):
            self.assertFalse(sdk.ensure())
        self.install.assert_not_called()

    def test_current_or_newer_sdk_is_never_reinstalled(self) -> None:
        for version in (_THOR.version, "5.7.0", "6.0.0"):
            with self.subTest(version), self._host(sdk_version=version, drivers={}):
                self.assertFalse(sdk.ensure())
                self.install.assert_not_called()

    def test_an_install_cut_short_after_the_header_is_done_again(self) -> None:
        with self._host(sdk_version=_THOR.version, drivers={}):
            sdk._ROOT_CACHE_DIR.mkdir()  # noqa: SLF001
            (sdk._ROOT_CACHE_DIR / _THOR.installer_name).touch()  # noqa: SLF001
            self.assertTrue(sdk.ensure())
        self.install.assert_called_once_with(_THOR)

    def test_older_sdk_is_upgraded_to_the_pin(self) -> None:
        drivers = {"stereolabs-advantech-mic742": "1.5.0-L4T39.2.0"}
        with self._host(sdk_version="5.5.0", drivers=drivers):
            self.assertTrue(sdk.ensure())
        self.install.assert_called_once_with(_THOR)

    def test_driver_only_host_gets_the_sdk(self) -> None:
        drivers = {"stereolabs-zedlink-duo": "1.5.1-LI-MAX96712-L4T39.2.0"}
        with self._host(sdk_version=None, drivers=drivers):
            self.assertTrue(sdk.ensure())
        self.install.assert_called_once_with(_THOR)

    def test_sdk_waits_for_an_outdated_driver(self) -> None:
        drivers = {"stereolabs-advantech-mic742": "1.4.3-L4T39.2.0"}
        with self._host(sdk_version="5.5.0", drivers=drivers, current=False):
            self.assertFalse(sdk.ensure())
        self.install.assert_not_called()

    def test_operator_run_escalates_the_whole_install(self) -> None:
        with self._host(sdk_version="5.5.0", drivers={}, euid=1000):
            self.assertTrue(sdk.ensure())
        self.install.assert_not_called()
        command = self.run_root.call_args.args[0]
        self.assertEqual(
            command[1:], ["-m", "almond_axol.cli.zed.sdk", "--install-pinned"]
        )

    def test_unpinned_l4t_is_left_alone(self) -> None:
        with self._host(sdk_version="5.5.0", drivers={}):
            driver._L4T_RELEASE_FILE.write_text(  # noqa: SLF001
                "# R38 (release), REVISION: 1.0, GCID: 1, BOARD: generic\n"
            )
            self.assertFalse(sdk.ensure())
        self.install.assert_not_called()


class InstallerTests(unittest.TestCase):
    def test_changed_installer_bytes_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            installer = Path(directory) / _THOR.installer_name
            installer.write_bytes(b"changed upstream")
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                sdk._check_installer(installer, _THOR)  # noqa: SLF001

    def test_install_runs_the_verified_installer_and_restores_the_owner(self) -> None:
        payload = b"""\
[ "$*" = "--nox11 --accept -- silent skip_python" ] || exit 9
[ ! -e "$ROOT/fail" ] || { echo broken; exit 3; }
cp "$ROOT/new.hpp" "$ROOT/Camera.hpp"
"""
        release = sdk._Release(  # noqa: SLF001
            l4t=("39", "2"),
            version="5.6.1",
            url="https://downloads.almond.bot/x/ZED_SDK.run",
            fallback_url="https://download.stereolabs.com/x",
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            zed = root / "zed"
            zed.mkdir()
            header = root / "Camera.hpp"
            (root / "new.hpp").write_text(_header("5.6.1"))
            during: list[bool] = []

            def fetch(url: str, destination: Path, **_: object) -> None:
                destination.write_bytes(payload)
                during.append(sdk.installing())

            with (
                patch.object(sdk, "_ROOT_CACHE_DIR", cache),
                patch.object(sdk, "_ZED_DIR", zed),
                patch.object(sdk, "_VERSION_HEADER", header),
                patch.object(sdk, "_LOCK", root / "lock"),
                patch.object(sdk.os, "geteuid", return_value=0),
                patch.object(sdk, "package_manager_command", lambda cmd: cmd),
                patch.dict(sdk.os.environ, {"ROOT": directory}),
                patch.object(
                    sdk,
                    "secure_ensure_directory",
                    lambda p, mode: p.mkdir(exist_ok=True),
                ),
                patch.object(sdk, "atomic_https_download", side_effect=fetch),
                patch.object(sdk.sys, "stdout"),
            ):
                self.assertFalse(sdk.installing())
                (root / "fail").touch()
                with self.assertRaisesRegex(RuntimeError, "broken"):
                    sdk._install_as_root(release)  # noqa: SLF001
                # Kept for the next try, and the sign that one is needed.
                self.assertTrue(sdk._unfinished(release))  # noqa: SLF001
                (root / "fail").unlink()
                sdk._install_as_root(release)  # noqa: SLF001
                self.assertFalse(sdk._unfinished(release))  # noqa: SLF001
                self.assertEqual(sdk.installed_version(), "5.6.1")
                self.assertFalse(sdk.installing())
            self.assertEqual(during, [True])  # one download for both tries

    def test_install_refuses_without_root(self) -> None:
        with (
            patch.object(sdk.os, "geteuid", return_value=1000),
            self.assertRaises(PermissionError),
        ):
            sdk._install_as_root(_THOR)  # noqa: SLF001


if __name__ == "__main__":
    unittest.main()
