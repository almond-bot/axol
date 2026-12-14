"""
axol can.ethernet

Runs the CAN buses of an Almond CAN Hub rev 2 over Ethernet instead of USB.

``axol-rt hub-bridge`` (a systemd service, ``axol-hub-bridge.service``)
opens the hub's buses over UDP and presents each one as a local virtual CAN
interface with the usual name, so everything that drives the arms and Jelly
works unchanged:

    bus 0 -> can_alm_axol_l   (left arm)
    bus 1 -> can_alm_axol_r   (right arm)
    bus 3 -> can_alm_axol_b or can_alm_axol_c, by probing what answers on
             the hub's Jelly port (as can.setup does for a USB adapter)

Bus 2 (the head bus) is not bridged. The bridge keeps each bus's lease alive;
if it stops, the hub releases the buses within a second (listen-only,
termination off).

The choice is stored in :data:`CONFIG_FILE`; :mod:`almond_axol.cli.can.setup`
reads it to leave a bridged hub's USB interfaces alone and to bring bridged
interfaces up by starting the service instead of configuring a CAN
controller.

    axol can.ethernet                    # find the hub by broadcast
    axol can.ethernet --hub 192.168.77.2
    axol can.ethernet --status
    axol can.ethernet --remove
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from ...constants import CAN_BASE, CAN_CHEST, CAN_LEFT, CAN_RIGHT
from ...hub import firmware as hub_fw
from ...hub import net as hub_net
from ...utils.sudo import run_root

CONFIG_FILE = Path("/etc/almond-axol/can-ethernet.json")
UNIT = "axol-hub-bridge.service"
UNIT_FILE = Path("/etc/systemd/system") / UNIT
STATUS_DIR = Path("/run/almond-axol")
_NET_CLASS = Path("/sys/class/net")

#: Hub bus -> interface for the arm buses; bus 3 is probed.
ARM_BUSES = {0: CAN_LEFT, 1: CAN_RIGHT}
JELLY_BUS = 3
#: Bus 3's interface while its role is not known yet (15-character limit).
_PROBE_IFACE = "can_hub_jelly"
_IFACE_WAIT_S = 5.0


def _die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def load_config(path: Path | None = None) -> dict | None:
    """The stored Ethernet setup, or None when the hub runs over USB."""
    try:
        config = json.loads((path or CONFIG_FILE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict) or not isinstance(config.get("buses"), dict):
        return None
    return config


def bridged_interfaces(path: Path | None = None) -> set[str]:
    """Interface names the Ethernet bridge provides."""
    config = load_config(path)
    return set(config["buses"].values()) if config else set()


def bridged_serial(path: Path | None = None) -> str | None:
    """USB serial of the hub set up over Ethernet; its USB interfaces stay unnamed."""
    config = load_config(path)
    serial = config.get("serial") if config else None
    return serial if isinstance(serial, str) and serial else None


def is_virtual(iface: str) -> bool:
    """Whether ``iface`` exists and has no device behind it (a vcan)."""
    path = _NET_CLASS / iface
    return path.exists() and not (path / "device").exists()


def unit_text(binary: str, hub_ip: str, buses: dict[int, str]) -> str:
    """The systemd unit that runs the bridge for ``buses`` (hub bus -> name)."""
    args = " ".join(f"--bus {bus}={name}" for bus, name in sorted(buses.items()))
    return (
        "[Unit]\n"
        "Description=Almond CAN Hub rev 2 Ethernet bridge (axol can.ethernet)\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n"
        "\n"
        "[Service]\n"
        f"ExecStart={binary} hub-bridge --hub {hub_ip} {args} "
        f"--status-dir {STATUS_DIR}\n"
        "Restart=always\n"
        "RestartSec=2\n"
        "\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )


def _publish(path: Path, content: str) -> None:
    from .setup import _publish_privileged_text

    _publish_privileged_text(path, content)


def _install(binary: str, hub: hub_net.HubInfo, buses: dict[int, str]) -> None:
    """Write the config and unit, then (re)start the bridge."""
    config = {
        "hub": hub.ip,
        "serial": hub.serial,
        "buses": {str(bus): name for bus, name in sorted(buses.items())},
    }
    _publish(CONFIG_FILE, json.dumps(config, indent=2) + "\n")
    _publish(UNIT_FILE, unit_text(binary, hub.ip, buses))
    run_root(["systemctl", "daemon-reload"], check=True)
    run_root(["systemctl", "enable", UNIT], check=True)
    run_root(["systemctl", "restart", UNIT], check=True)


def wait_for_interfaces(names: list[str], timeout: float = _IFACE_WAIT_S) -> bool:
    """Wait until every bridged interface exists and is up."""
    from .setup import iface_up

    deadline = time.monotonic() + timeout
    while True:
        if all(is_virtual(name) and iface_up(name) for name in names):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


def start_bridge(timeout: float = _IFACE_WAIT_S) -> bool:
    """Start the configured bridge (if it is not running) and wait for its interfaces."""
    names = sorted(bridged_interfaces())
    if not names:
        return False
    if wait_for_interfaces(names, timeout=0):
        return True
    run_root(["systemctl", "start", UNIT], check=False)
    return wait_for_interfaces(names, timeout)


def _find_hub(address: str | None) -> hub_net.HubInfo:
    if address:
        hub = hub_net.query_info(address)
        if hub is None:
            _die(
                f"No CAN hub answered at {address}. Check the Ethernet cable and "
                "that this computer has an address on the hub's network."
            )
        return hub
    hubs = [hub for hub in hub_net.discover() if hub.is_rev2]
    if not hubs:
        _die(
            "No Almond CAN Hub rev 2 answered on Ethernet. Connect it, give "
            "this computer an address on the hub's network (the hub's default "
            f"address is {hub_net.DEFAULT_HUB_IP}/24, so for example "
            "192.168.77.1/24), then retry."
        )
    if len(hubs) > 1:
        listing = ", ".join(f"{hub.ip} (serial {hub.serial})" for hub in hubs)
        _die(f"Several hubs answered: {listing}. Pick one with --hub.")
    return hubs[0]


def _jelly_role_name(iface: str) -> str | None:
    """Probe the hub's Jelly port; the interface name for what answered."""
    from .setup import _probe_jelly_bus, _stdin_is_tty

    print(f"Probing the hub's Jelly port ({iface}) for the wheels and the lift...")
    found = None
    for _ in range(3):
        found = _probe_jelly_bus(iface)
        if found is not None:
            break
    if found in ("wheels", "shared"):
        detail = "wheels and lift" if found == "shared" else "wheels"
        print(f"  {detail} answered: {CAN_BASE}")
        return CAN_BASE
    if found == "chest":
        print(f"  lift answered: {CAN_CHEST}")
        return CAN_CHEST
    print("  Nothing answered on the Jelly port.")
    if not _stdin_is_tty():
        print("  Leaving it out. Power Jelly and run `axol can.ethernet` again.")
        return None
    choice = (
        input("  Use it for the [w]heels, the [c]hest lift, or leave blank to skip: ")
        .strip()
        .lower()
    )
    return {"w": CAN_BASE, "c": CAN_CHEST}.get(choice)


def _refuse_usb_names(names: list[str]) -> None:
    taken = [
        name for name in names if (_NET_CLASS / name).exists() and not is_virtual(name)
    ]
    if taken:
        _die(
            f"{', '.join(taken)} already exist as USB CAN interfaces. Each bus "
            "runs over one link: unplug the USB CAN adapter that provides them "
            "and retry."
        )


def setup(address: str | None) -> None:
    from ...rt.link import find_binary

    hub = _find_hub(address)
    if not hub.is_rev2:
        _die(f"The device at {hub.ip} is not an Almond CAN Hub rev 2.")
    print(
        f"Almond CAN Hub rev 2 {hub.serial} at {hub.ip}, firmware "
        f"{hub_fw.format_version(hub.fw_version)}"
    )
    if hub.fw_version < hub_fw.REV2_FIRMWARE_VERSION:
        print(
            f"  WARNING: this axol ships firmware "
            f"{hub_fw.format_version(hub_fw.REV2_FIRMWARE_VERSION)} for the hub. "
            "Connect its USB port and run `axol hub.flash` to update it."
        )
    try:
        binary = str(Path(find_binary()).resolve())
    except FileNotFoundError:
        _die("The realtime core is not installed. Run `axol rt.install`, then retry.")

    _refuse_usb_names(list(ARM_BUSES.values()))
    buses = dict(ARM_BUSES)
    print(f"Starting the bridge ({UNIT})...")
    _install(binary, hub, {**buses, JELLY_BUS: _PROBE_IFACE})
    if not wait_for_interfaces([*buses.values(), _PROBE_IFACE]):
        _die(f"The bridge did not come up. See `journalctl -u {UNIT}`.")
    jelly = _jelly_role_name(_PROBE_IFACE)
    if jelly is not None and (_NET_CLASS / jelly).exists() and not is_virtual(jelly):
        print(
            f"  {jelly} is already a USB CAN adapter. Leaving the hub's Jelly port "
            "out; unplug that adapter and run `axol can.ethernet` again to use the "
            "hub's port."
        )
        jelly = None
    if jelly is not None:
        buses[JELLY_BUS] = jelly
    _install(binary, hub, buses)
    run_root(["ip", "link", "del", _PROBE_IFACE], check=False)
    # The bring-up and reset scripts leave bridged interfaces alone; with
    # them installed, a purge after a stalled bus never cycles a bridged one.
    from .setup import _write_cron_script, _write_reset_script, drop_bridged_usb_rules

    _write_cron_script()
    _write_reset_script()
    # A USB adapter that held one of these roles before (an old wheel-bus
    # adapter, a rev 1 hub) must not keep a rule naming it after the bridge's
    # interface.
    drop_bridged_usb_rules()
    if not wait_for_interfaces(list(buses.values())):
        _die(f"The bridge did not come up. See `journalctl -u {UNIT}`.")
    for bus, name in sorted(buses.items()):
        print(f"  hub bus {bus} -> {name}")
    print("Done. The bridge starts on every boot.")


def remove() -> None:
    config = load_config()
    run_root(["systemctl", "disable", "--now", UNIT], check=False)
    run_root(["rm", "-f", str(UNIT_FILE), str(CONFIG_FILE)], check=False)
    run_root(["systemctl", "daemon-reload"], check=False)
    for name in sorted(set((config or {}).get("buses", {}).values()) | {_PROBE_IFACE}):
        if is_virtual(name):
            run_root(["ip", "link", "del", name], check=False)
    print("Removed the Ethernet bridge. Run `axol can.setup` to use the hub over USB.")


def _pid_alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # the bridge runs as root
    return True


def status() -> None:
    config = load_config()
    if config is None:
        print("No hub is set up over Ethernet.")
        return
    print(f"Hub {config.get('serial', '?')} at {config.get('hub', '?')}")
    state: dict = {}
    try:
        state = json.loads(
            (STATUS_DIR / f"hub-bridge-{config.get('serial', '')}.json").read_text()
        )
    except (OSError, ValueError):
        pass
    if not isinstance(state, dict) or not _pid_alive(state.get("pid")):
        # After a crash the file still says the buses are open.
        print(f"  The bridge is not running. See `journalctl -u {UNIT}`.")
        state = {}
    states = state.get("buses", {})
    for bus, name in sorted(config["buses"].items()):
        bus_state = states.get(bus, {}).get("state", "unknown")
        print(f"  hub bus {bus} -> {name}: {bus_state}")


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``can.ethernet`` subcommand."""
    parser = subparsers.add_parser(
        "can.ethernet",
        help="Run the buses of an Almond CAN Hub rev 2 over Ethernet (sudo).",
    )
    parser.add_argument(
        "--hub",
        default=None,
        help="The hub's IP address. Default: find it by broadcast.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--status", action="store_true", help="Show the bridge and its buses."
    )
    group.add_argument(
        "--remove",
        action="store_true",
        help="Stop the bridge and go back to USB.",
    )
    parser.set_defaults(func=run)


def run(args) -> None:  # noqa: ANN001
    if args.status:
        status()
    elif args.remove:
        remove()
    else:
        setup(args.hub)
