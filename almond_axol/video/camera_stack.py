"""Reset the ZED X camera stack when a new relay can't open the cameras.

On a Jetson with ZED X cameras, a camera link that drops (the kernel logs
``bmi_spsc spsc_bmiN: I/O error, stopping acquisition`` for that camera's IMU)
makes Stereolabs' ``ZEDX_Daemon`` restart ``nvargus-daemon``. That ends every
capture session, and the relay starts a new one (``video_proc``). But a
restart of ``nvargus-daemon`` alone doesn't bring back a camera whose link or
IMU is still wedged: the new relay times out opening the cameras (``did not
start streaming within 15s``, ``Failed to start timer: -5``) on every attempt.

Restarting ``zed_x_daemon`` does: it needs ``driver_zed_loader``, which runs
``ZEDX_Driver`` again, and that unbinds and reloads the camera and IMU drivers
and re-initialises the links. :func:`reset` does that, the way an operator
did by hand, once the relay has exited and no camera is open in this process.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from typing import Callable

_logger = logging.getLogger(__name__)

# Restarted in this order: Argus first, then the ZED X daemon, whose start
# reloads the camera drivers (driver_zed_loader) and restarts Argus again.
UNITS = ("nvargus-daemon.service", "zed_x_daemon.service")
# The daemon that reloads the drivers; without it there is nothing to reset.
ZEDX_UNIT = "zed_x_daemon.service"
# How long the cameras take to come back after a reset (s): the drivers
# re-probe every link and Argus enumerates the sensors again (about 12 s on a
# Jetson Thor with three cameras).
SETTLE_S = 15.0
_TIMEOUT_S = 90.0


def _unit_exists(unit: str, run: Callable[..., subprocess.CompletedProcess]) -> bool:
    try:
        done = run(
            ["systemctl", "cat", unit],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def reset(
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    euid: Callable[[], int] = os.geteuid,
) -> bool:
    """Restart the ZED X camera stack. True when it was restarted.

    Only on a host with ``zed_x_daemon`` and only as root (the installed
    service); anywhere else it logs why and does nothing.
    """
    if shutil.which("systemctl") is None:
        return False
    if not _unit_exists(ZEDX_UNIT, run):
        return False
    if euid() != 0:
        _logger.warning(
            "camera stack: can't restart %s without root. Run `sudo systemctl "
            "restart nvargus-daemon zed_x_daemon` to bring the cameras back.",
            ZEDX_UNIT,
        )
        return False
    _logger.warning(
        "camera stack: the cameras didn't come back after a relay restart; "
        "restarting %s (this reloads the camera drivers)",
        " and ".join(UNITS),
    )
    for unit in UNITS:
        try:
            done = run(
                ["systemctl", "restart", unit],
                capture_output=True,
                text=True,
                timeout=_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            _logger.error("camera stack: restarting %s failed: %s", unit, exc)
            return False
        if done.returncode != 0:
            _logger.error(
                "camera stack: restarting %s failed: %s",
                unit,
                (done.stderr or done.stdout or "").strip() or done.returncode,
            )
            return False
    return True
