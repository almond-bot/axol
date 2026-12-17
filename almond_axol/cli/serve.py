"""
axol serve

Run the Axol web control panel: a small local server that wraps the CLI so the
robot can be driven from a browser instead of a terminal. It serves the built
web UI (shipped in release wheels, or built in a checkout's web/app/dist) and
a JSON/WebSocket API that launches robot operations,
streams their output, and stops them. The four core operations (teleop,
gravity-comp, collect-data, run-policy) run in-process so they share one robot
connection; the setup/calibration commands run as ``axol`` subprocesses.

Run as the installed service it also keeps the robot connected: it identifies
the CAN adapters and connects Axol and Jelly with no browser open
(``--keep-ready``, see ``almond_axol/serve/ready.py``). It never turns the
motors on: Teleop starts when an operator turns on Motors on the page. A
hand-run server leaves the hardware alone until it is asked.

    axol serve                  # serve on https://localhost:8001
    axol serve --port 9000
    axol serve --open           # also open a browser window on startup
    axol serve --host 127.0.0.1 # localhost only
    axol serve --keep-ready     # keep Axol and Jelly connected
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import threading
import time
import webbrowser
from pathlib import Path

from ..utils.certs import CERTFILE, KEYFILE, PreparedTLSFiles, prepare_tls_files
from ..utils.ports import CONTROL_PORT

logger = logging.getLogger(__name__)

# The VR server and this control-panel API share one self-signed certificate
# (see ``almond_axol.utils.certs``) so a single browser cert acceptance covers both.


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``serve`` subcommand."""
    parser = subparsers.add_parser(
        "serve",
        help="Serve the control panel, the agent page and their API.",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Interface to bind (default: 0.0.0.0, reachable on the LAN).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=CONTROL_PORT,
        help=f"Port to listen on (default: {CONTROL_PORT}).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open a browser window on startup (off by default).",
    )
    parser.add_argument(
        "--no-tls",
        action="store_true",
        help=(
            "Serve plain HTTP instead of HTTPS. TLS is on by default so a "
            "browser on an HTTPS site (e.g. axol.almond.bot) can reach this "
            "machine without mixed-content blocking."
        ),
    )
    parser.add_argument(
        "--keep-ready",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Keep Teleop running with no browser open, with the arm motors "
            "off: the cameras, the 3D scene and the IK solver stay up. The "
            "Motors switch turns the arm motors on. When run as the installed "
            "service the Keep Teleop ready setting decides (auto: on for Axol "
            "on Jelly v2); off when run by hand."
        ),
    )
    parser.set_defaults(func=run)


def _keep_ready_setting() -> bool:
    """The saved **Keep Teleop ready** setting: auto keeps Teleop ready on
    Axol on Jelly v2 only, which the agent page is made for. Every other
    robot serves the control panel with nothing running until it is asked."""
    from ..serve.settings import keep_teleop_ready
    from ..settings import load_store

    try:
        values = load_store(strict=False).snapshot()["values"]
    except Exception:  # noqa: BLE001 - an unreadable file keeps main's default
        logger.warning(
            "could not read the settings; not keeping Teleop ready", exc_info=True
        )
        return False
    return keep_teleop_ready(values)


def _runs_as_service() -> bool:
    """Whether systemd started this process as a unit's main process.

    Decides the ``--keep-ready`` default. A robot installed before the flag
    existed keeps its old unit file through a self-update, so the service has
    to be recognized without the flag. systemd sets ``INVOCATION_ID`` for
    everything it starts. That variable also reaches processes a service
    spawns (a shell in a terminal that runs as a user service, say), so where
    systemd names the process it started (``SYSTEMD_EXEC_PID``, systemd 248
    and later) that must be this one. A developer's hand-run server must never
    open the robot's buses by itself.
    """
    if not os.environ.get("INVOCATION_ID"):
        return False
    exec_pid = os.environ.get("SYSTEMD_EXEC_PID")
    return exec_pid is None or exec_pid == str(os.getpid())


def _static_dir_candidates() -> tuple[Path, ...]:
    """Where a built web bundle may live, in preference order.

    A repo checkout's own build (web/app/dist) wins, so a developer always sees
    the UI they just built. Otherwise use the bundle the release workflow
    stages into the package (almond_axol/serve/ui), which is how a PyPI
    install serves the control panel and VR app.
    """
    package_root = Path(__file__).resolve().parents[1]
    # almond_axol/cli/serve.py -> repo root is two parents up from the package.
    repo_root = package_root.parent
    return (
        repo_root / "web" / "app" / "dist",
        package_root / "serve" / "ui",
    )


def _find_static_dir() -> Path | None:
    """Locate the built web bundle, if one exists."""
    for candidate in _static_dir_candidates():
        if (candidate / "index.html").is_file():
            return candidate
    return None


def _local_ip() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def run(args: argparse.Namespace) -> None:
    """Start the control-panel server."""
    # Explicit process marker: security gates must remain active for a manual
    # root ``axol serve`` even when the installer did not set ALMOND_HOME.
    from ..utils.state_files import mark_privileged_service

    mark_privileged_service()

    # Before anything imports huggingface_hub: it reads HF_TOKEN_PATH once.
    from ..recording.hub_auth import use_operator_hub_login

    use_operator_hub_login()

    # The ZED SDK caches calibration files as whoever opens a camera first. A
    # root service and an operator's dev `axol serve` share one box, so make
    # the cache group-shared up front (root: always; operator: only when a
    # root-written file is already unreadable, which may prompt for sudo on a
    # tty). Otherwise the first camera open fails with CALIBRATION FILE NOT
    # AVAILABLE and looks like a cable/camera fault.
    from ..zed import ensure_calibration_readable

    ensure_calibration_readable()

    import uvicorn

    from ..serve import create_app

    tls = not args.no_tls
    scheme = "https" if tls else "http"
    lan_ip = _local_ip() if args.host in {"0.0.0.0", "::"} else args.host

    static_dir = _find_static_dir()
    keep_ready = getattr(args, "keep_ready", None)
    if keep_ready is None:
        keep_ready = _runs_as_service() and _keep_ready_setting()
    app = create_app(static_dir, keep_ready=keep_ready)

    local = f"{scheme}://localhost:{args.port}"
    print("Axol control panel:")
    print(f"  Local : {local}")
    if args.host == "0.0.0.0":
        print(f"  LAN   : {scheme}://{lan_ip}:{args.port}")
    if static_dir is not None and (static_dir / "agent" / "index.html").is_file():
        print(f"  Agent page (Axol on Jelly v2): {local}/agent/")
    if tls:
        print(
            "  (self-signed TLS — to connect from a browser on another machine, "
            "open the LAN URL once and accept the certificate; --no-tls disables)"
        )
    if static_dir is None:
        print(
            "  (no web UI found, serving the API only. Open "
            "https://axol.almond.bot to drive this computer. To serve the UI "
            "here, run `axol web.install`, or `npm ci && npm run build` in "
            "web/ in a checkout)"
        )
    if keep_ready:
        print(
            "  Keeping Teleop running with the arm motors off. Turn on Motors "
            "on the control panel or the agent page to move the arms."
        )

    if args.open:
        _open_browser_when_ready(local)

    # Bind the port ourselves — reclaiming it from a stale/leftover listener —
    # before handing the socket to uvicorn, so a restart (or a crashed previous
    # instance that didn't release the socket) doesn't fail with "address
    # already in use". uvicorn still installs its own SIGINT/SIGTERM handlers
    # and closes the adopted socket on exit.
    from ..utils.ports import open_listen_socket

    tls_files: PreparedTLSFiles | None = None
    sock = open_listen_socket(args.host, args.port)
    try:
        ssl_kwargs: dict[str, str] = {}
        if tls:
            tls_files = prepare_tls_files(CERTFILE, KEYFILE)
            if tls_files.generated:
                print("Generating self-signed TLS certificate ...")
            ssl_kwargs = {
                "ssl_certfile": tls_files.certfile,
                "ssl_keyfile": tls_files.keyfile,
            }
        config = uvicorn.Config(
            app,
            host=args.host,
            port=args.port,
            log_level="info",
            # Without a bound uvicorn waits forever for open streaming
            # WebSockets, so `systemctl stop axol` sat until its 240s kill.
            timeout_graceful_shutdown=5,
            **ssl_kwargs,
        )
        server = uvicorn.Server(config)
        server.run(sockets=[sock])
    finally:
        sock.close()
        if tls_files is not None:
            tls_files.close()


def _open_browser_when_ready(url: str) -> None:
    def _open() -> None:
        time.sleep(1.0)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_open, daemon=True).start()
