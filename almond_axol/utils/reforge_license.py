"""Find the Reforge license that Joint Tracker setup saved on this robot.

``axol reforge.setup`` registers the robot and saves its license to
``~/robot.env`` of the account Axol was installed for, bound to a host ID in that
account's Reforge folder. The ``axol serve`` service runs as root, so reforge-core
would look in root's home, find neither, and ask Reforge for a new robot, which
Reforge refuses. :func:`use_saved_license` points it at the saved ones.
"""

from __future__ import annotations

import os
import pwd
from pathlib import Path

RUN_USER_ENV = "AXOL_RUN_USER"
# The account the setup script drops to when started as root, when nothing better
# is known (the script's own default).
DEFAULT_RUN_USER = "user"
# The installer points the root service's dataset cache at the installing
# user's home (HF_LEROBOT_HOME=/home/<user>/.cache/...), so its owner is the
# operator account.
LEROBOT_HOME_ENV = "HF_LEROBOT_HOME"
# Names shared with reforge_setup.sh and reforge-core.
LICENSE_FILENAME = "robot.env"
LICENSE_FILE_ENV = "REFORGE_ENV_FILE"
PROFILE_ENV = "REFORGE_ROBOT_PROFILE"
PROFILE = "AXOL"
# reforge-core keeps the host ID next to its control settings.
CONTROL_CONFIG_ENV = "REFORGE_CONTROL_CONFIG_PATH"


def installing_user() -> str | None:
    """The non-root owner of the service's dataset cache, when it has one."""
    raw = os.environ.get(LEROBOT_HOME_ENV)
    if not raw:
        return None
    path = Path(raw)
    for candidate in (path, *path.parents):
        try:
            uid = candidate.stat().st_uid
        except OSError:
            continue
        if uid == 0:
            return None
        try:
            return pwd.getpwuid(uid).pw_name
        except KeyError:
            return None
    return None


def run_account() -> tuple[str, Path]:
    """The account Reforge's tools run under and its home directory.

    Root (the installed service) uses ``AXOL_RUN_USER``, else the account Axol was
    installed for (:func:`installing_user`), else ``user``. Anyone else is
    themselves.

    Raises:
        KeyError: If root's choice names no account on this computer.
    """
    if os.geteuid() != 0:
        entry = pwd.getpwuid(os.geteuid())
        return entry.pw_name, Path(entry.pw_dir)
    name = os.environ.get(RUN_USER_ENV) or installing_user() or DEFAULT_RUN_USER
    return name, Path(pwd.getpwnam(name).pw_dir)


def use_saved_license() -> None:
    """Point reforge-core in this process at the license setup saved, if any.

    A license file named in the environment wins. Without a saved license nothing
    changes, and reforge-core reports what is missing.
    """
    if os.environ.get(LICENSE_FILE_ENV, "").strip():
        return
    try:
        _, home = run_account()
        license_file = home / LICENSE_FILENAME
        if not license_file.is_file():
            return
    except (KeyError, OSError):
        return
    os.environ[LICENSE_FILE_ENV] = str(license_file)
    os.environ.setdefault(PROFILE_ENV, PROFILE)
    if os.geteuid() == 0:
        # The license is bound to that account's host ID, not root's.
        os.environ.setdefault(
            CONTROL_CONFIG_ENV,
            str(home / ".config" / "reforge" / "control_settings.json"),
        )


def return_license_to(user: str, home: Path) -> None:
    """Give a license file that root rewrote back to its account.

    reforge-core replaces the file when it renews the license. From the root
    service that leaves it owned by root, and the setup script, which runs as the
    account, refuses a file it doesn't own.
    """
    license_file = home / LICENSE_FILENAME
    if os.geteuid() != 0 or not license_file.is_file() or license_file.is_symlink():
        return
    if license_file.stat().st_uid == 0:
        entry = pwd.getpwnam(user)
        os.chown(license_file, entry.pw_uid, entry.pw_gid, follow_symlinks=False)
