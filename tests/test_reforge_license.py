"""Tests for finding the Reforge license that Joint Tracker setup saved."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from almond_axol.utils import reforge_license as lic


class UseSavedLicenseTest(unittest.TestCase):
    """Which license reforge-core is pointed at."""

    def setUp(self) -> None:
        """A run account with a saved license, and a clean environment."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.license = self.home / "robot.env"
        self.license.write_text("REFORGE_ROBOT_PROFILES=AXOL\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("REFORGE_")}
        self.enterContext(mock.patch.dict(os.environ, env, clear=True))
        self.enterContext(
            mock.patch.object(lic, "run_account", return_value=("almond", self.home))
        )

    def _reforge_env(self) -> dict[str, str]:
        return {k: v for k, v in os.environ.items() if k.startswith("REFORGE_")}

    def test_the_root_service_uses_the_accounts_license_and_host_id(self) -> None:
        with mock.patch("os.geteuid", return_value=0):
            lic.use_saved_license()
        self.assertEqual(
            self._reforge_env(),
            {
                "REFORGE_ENV_FILE": str(self.license),
                "REFORGE_ROBOT_PROFILE": "AXOL",
                "REFORGE_CONTROL_CONFIG_PATH": str(
                    self.home / ".config/reforge/control_settings.json"
                ),
            },
        )

    def test_the_account_itself_keeps_its_own_host_id_folder(self) -> None:
        with mock.patch("os.geteuid", return_value=1000):
            lic.use_saved_license()
        self.assertNotIn("REFORGE_CONTROL_CONFIG_PATH", os.environ)
        self.assertEqual(os.environ["REFORGE_ENV_FILE"], str(self.license))

    def test_a_license_named_in_the_environment_wins(self) -> None:
        with mock.patch.dict(os.environ, {"REFORGE_ENV_FILE": "/etc/other.env"}):
            lic.use_saved_license()
            self.assertEqual(
                self._reforge_env(), {"REFORGE_ENV_FILE": "/etc/other.env"}
            )

    def test_nothing_changes_without_a_saved_license(self) -> None:
        self.license.unlink()
        lic.use_saved_license()
        self.assertEqual(self._reforge_env(), {})

    def test_an_unknown_account_is_not_an_error(self) -> None:
        with mock.patch.object(lic, "run_account", side_effect=KeyError("user")):
            lic.use_saved_license()
        self.assertEqual(self._reforge_env(), {})

    def test_a_license_root_rewrote_goes_back_to_its_account(self) -> None:
        account = mock.Mock(pw_uid=1000, pw_gid=1001)
        real_stat = Path.stat

        def owned_by(uid: int):
            def stat(path: Path, **kwargs: object) -> object:
                values = list(real_stat(path, **kwargs))
                values[4] = uid
                return os.stat_result(values)

            return mock.patch.object(Path, "stat", stat)

        with (
            mock.patch("os.geteuid", return_value=0),
            mock.patch("pwd.getpwnam", return_value=account),
            mock.patch("os.chown") as chown,
        ):
            with owned_by(1000):
                lic.return_license_to("almond", self.home)
            chown.assert_not_called()
            with owned_by(0):
                lic.return_license_to("almond", self.home)
            chown.assert_called_once_with(
                self.license, 1000, 1001, follow_symlinks=False
            )


if __name__ == "__main__":
    unittest.main()
