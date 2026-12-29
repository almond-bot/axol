"""
axol can.setup

Sets persistent CAN interface names for the Almond Axol CAN bus adapters,
registers a root crontab @reboot entry to bring up the interfaces, and
installs a udev-triggered systemd unit that re-runs the bring-up whenever an
adapter (re-)enumerates — so a mid-session USB drop of the hub (EMI from the
arms can kick it off the bus, most visibly on Raspberry Pi 5 hosts) heals
itself without operator action.

Up to four Axol buses, every one of them optional and independent:

  - The Almond Axol arm hub adapter (VID 0x1D50 / PID 0x606F) exposes two
    CAN channels on a single USB device:
      channel 0 (dev_id 0x0) -> can_alm_axol_l  (left arm)
      channel 1 (dev_id 0x1) -> can_alm_axol_r  (right arm)
  - Jelly's wheel bus: a single-channel candlelight adapter
    (same generic VID/PID) carrying the four Damiao wheel motors at CAN
    IDs 0x01-0x04, named can_alm_axol_b.
  - The chest bus: another single-channel adapter, carrying the jelly_legs
    lift controller (listens on 0x420, answers on 0x421 — see
    ``almond_axol.robot.lift``), named can_alm_axol_c.

Jelly's lift may also share the wheel bus instead of having its own chest
adapter: the jelly_legs IDs (0x420-0x422) are clear of every Damiao range,
so one single-channel adapter then carries both. That topology is detected
too (wheels *and* lift answer on the same bus) — the adapter is pinned as
can_alm_axol_b, no chest interface is configured, and the lift driver
follows (``almond_axol.robot.lift.resolve_lift_channel``).

The hub is told apart from the single-channel adapters by channel count: it
always enumerates both channels under one serial, the others exactly one.
The two single-channel adapters are physically identical, so they are told
apart by *probing*: a bus whose shoulder motor answers is an Axol arm (below),
one whose jelly_legs board answers a GET_STATUS is the
chest, one whose Damiao motors answer a register read is the wheels, one
where both answer is the shared wheel+lift bus; a bus where nothing answers
(devices unpowered) falls back to asking the operator. A Jetson host's
built-in system CAN controller (mttcan) has no USB serial and is never
touched.

Axol's arms may also be wired to two single-channel adapters instead of the
hub. An arm's bus is recognized by its shoulder motor, but the two arms carry
identical motor chains, so nothing on the bus says which is left. The operator
moves one arm by hand and the bus whose joints moved is that arm (see
:mod:`.arm_motion`). Each adapter is then pinned by its serial to
can_alm_axol_l / can_alm_axol_r. Kernel names (can0, can1) are never used to
decide a side. The hub and separate arm adapters are alternatives: an attached
hub that carries the arms wins.

The arm hub comes in two boards, told apart by their USB product string
(:mod:`almond_axol.hub.models`); both enumerate as 1d50:606f:

  - The Axol hub (rev 1): the two channels above, one USB serial.
  - The Almond CAN Hub rev 2: four channels under one USB serial.
      channels 0/1 -> the arm buses, exactly like the rev 1 hub's two
                      (Axol arms or Mantis grippers, decided by probing)
      channel 2    -> the head bus (the pan and tilt motors). It belongs to
                      the hub rather than to a probed role: whenever the hub
                      carries the arms or Jelly it is named can_alm_axol_h
                      and brought up, whether or not a head is fitted. It is
                      never probed here, and a Mantis setup leaves it alone.
      channel 3    -> the port marked "Jelly". It is treated exactly like a
                      single-channel adapter (probed for the wheels, the
                      lift or both, then named can_alm_axol_b or _c).
    Every single-bus assignment is keyed by USB serial; the Jelly port is
    keyed ``<serial>#3`` (``#`` cannot occur in a USB serial here), and its
    udev rule matches that serial plus ``dev_id`` 0x3. When the Jelly port
    answers for a role, it takes that role over a separate single-channel
    adapter answering for the same one. A rev 2 hub showing any channel set
    other than exactly 0-3 is left unresolved. The rev 2 firmware drops what
    it queued for a channel when the channel closes, so its arm channels are
    recovered with a down/up cycle and the hub is never USB-reset (that
    would also drop its head and Jelly buses).

On Raspberry Pi 5 hosts the setup additionally raises the RP1 USB
controllers' EMI tolerance (see :func:`_setup_rp1_usb_quirk`), which targets
the disconnects at their source; the hotplug bring-up covers whatever still
gets through.

The Mantis handheld data-collection rig uses the **same dual-channel board**
as the arm hub (one USB device, keyed by its serial), with one gripper bus per
channel:
  channel 0 (dev_id 0x0) -> can_mantis_l  (left gripper: motor + trigger)
  channel 1 (dev_id 0x1) -> can_mantis_r  (right gripper)
``can.setup`` distinguishes them by probing the attached devices: a Mantis
trigger publishes valid frames on CAN ID 0x009, while an Axol arm has a
MyActuator shoulder motor at ID 0x001. An unpowered/unidentified adapter is
offered to the operator rather than guessed. The two profiles use separate
udev rule files, startup scripts, and hotplug units, so a machine can have both
configured at once.
"""

import contextlib
import fcntl
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

from ...constants import (
    CAN_BASE,
    CAN_BRINGUP_SCRIPT,
    CAN_CHEST,
    CAN_DIRECT_LIST,
    CAN_HEAD,
    CAN_LEFT,
    CAN_MANTIS_LEFT,
    CAN_MANTIS_RIGHT,
    CAN_RESET_SCRIPT,
    CAN_RIGHT,
    Joint,
)
from ...hub.models import (
    CAN_HUB_REV2,
    REV2_HEAD_CHANNEL,
    REV2_JELLY_CHANNEL,
    HubModel,
    model_for,
    model_of_interface,
    model_of_usb_device,
)
from ...robot.identity import select_hub_serial
from ...tracker.trigger import TRIGGER_CAN_ID, decode_trigger_payload
from ...utils.can_channels import require_distinct_axol_channels
from ...utils.paths import almond_path
from ...utils.sudo import run_root
from . import driver, ethernet
from .arm_motion import (
    ArmIdentification,
    ArmMotionDetector,
    ArmMotionError,
    ArmSide,
    other_side,
    watch_for_motion,
)

_VID = "1d50"
_PID = "606f"
_USB_DEVICES = Path("/sys/bus/usb/devices")
_HUB_ENUMERATION_TIMEOUT_S = 2.0
_HUB_ENUMERATION_POLL_S = 0.05
_CAN_L = CAN_LEFT
_CAN_R = CAN_RIGHT
_CAN_B = CAN_BASE
_CAN_C = CAN_CHEST
_CAN_H = CAN_HEAD
_BITRATE = 1_000_000
_TXQUEUELEN = 512

_UDEV_RULES_FILE = Path("/etc/udev/rules.d/90-can.rules")
_CAN_DIR = CAN_BRINGUP_SCRIPT.parent
_CRON_SCRIPT = CAN_BRINGUP_SCRIPT
_LEGACY_CAN_DIRS = {almond_path("can"), Path("/root/.almond/can")}

# All persistent CAN mutation and every generated hotplug bring-up share this
# fixed lock before taking a profile lock.  Keeping the files under the
# root-owned configuration directory avoids following predictable lock names
# from the world-writable /run/lock directory.  The files themselves are 0644:
# interactive non-root setup can take a read-only flock after sudo creates
# them, while only root can replace or modify their paths.
_GLOBAL_LOCK_FILE = _CAN_DIR / "setup.lock"
_GLOBAL_LOCK_ENV = "AXOL_CAN_GLOBAL_LOCK_HELD"
_LOCK_LOCAL = threading.local()

_USB_SERIAL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:+-]{0,127}\Z")

DualHubIdentity = Literal["axol", "mantis", "silent", "conflict"]
# What a single-channel adapter's bus turned out to carry: the Damiao wheel
# motors, the jelly_legs lift controller, or both on one shared bus.
SingleBusIdentity = Literal["wheels", "chest", "shared", "arm"]


class ArmAdapters(NamedTuple):
    """The single-channel adapters carrying the arms, when no hub does."""

    left: str | None = None
    right: str | None = None

    @property
    def serials(self) -> tuple[str, ...]:
        return tuple(serial for serial in self if serial is not None)


class SingleBusRoles(NamedTuple):
    """Single-channel adapter assignment: ``(wheels serial, chest serial, shared)``.

    ``lift_on_wheel_bus`` is True when the jelly_legs lift controller answered
    on the wheel bus itself, i.e. the lift shares ``can_alm_axol_b`` and no
    chest adapter is expected.
    """

    wheels: str | None
    chest: str | None
    lift_on_wheel_bus: bool = False


@dataclass(frozen=True)
class _Profile:
    """One adapter's persistent-naming setup (rule file, names, bring-up script).

    Both profiles describe the same dual-channel gs_usb board: channel 0
    (``dev_id`` 0x0) is the left interface, channel 1 the right.
    """

    label: str
    left: str
    right: str
    rules_file: Path
    cron_script: Path
    # Joint whose motor the post-bring-up RX probe queries (see rx_alive).
    probe_joint: Joint
    # Lock file serializing runs of the bring-up script (boot and hotplug
    # triggers can race; see _write_cron_script).
    lock_name: str
    # Hotplug bring-up: pulled in via the udev rules (SYSTEMD_WANTS) whenever
    # the adapter (re-)enumerates, so interfaces recreated by a mid-session
    # USB drop come back configured and up without operator action.
    hotplug_unit: str

    @property
    def hotplug_unit_file(self) -> Path:
        return Path("/etc/systemd/system") / self.hotplug_unit

    @property
    def lock_file(self) -> Path:
        return _CAN_DIR / self.lock_name


_AXOL_PROFILE = _Profile(
    label="Almond Axol arm",
    left=_CAN_L,
    right=_CAN_R,
    rules_file=_UDEV_RULES_FILE,
    cron_script=_CRON_SCRIPT,
    probe_joint=Joint.SHOULDER_1,
    lock_name="axol-can-up.lock",
    hotplug_unit="axol-can-up.service",
)

_MANTIS_PROFILE = _Profile(
    label="Almond Mantis",
    left=CAN_MANTIS_LEFT,
    right=CAN_MANTIS_RIGHT,
    rules_file=Path("/etc/udev/rules.d/91-can-mantis.rules"),
    cron_script=_CAN_DIR / "startup_mantis.sh",
    probe_joint=Joint.GRIPPER,
    lock_name="axol-can-mantis-up.lock",
    hotplug_unit="axol-can-mantis-up.service",
)

# Configuration written before the product was consistently named Mantis.
# These values are assembled so the retired name is not exposed in source,
# logs, help, or generated configuration. They are read only for one-way
# migration when ``can.setup`` next runs.
_PRE_MANTIS_NAME = "u" + "mi"
_PRE_MANTIS_LEFT = f"can_alm_{_PRE_MANTIS_NAME}_l"
_PRE_MANTIS_RIGHT = f"can_alm_{_PRE_MANTIS_NAME}_r"
_PRE_MANTIS_RULES_FILE = Path(f"/etc/udev/rules.d/91-can-{_PRE_MANTIS_NAME}.rules")
_PRE_MANTIS_CRON_SCRIPT = _CAN_DIR / f"startup_{_PRE_MANTIS_NAME}.sh"
_PRE_MANTIS_HOTPLUG_UNIT = f"axol-can-{_PRE_MANTIS_NAME}-up.service"
_PRE_MANTIS_HOTPLUG_UNIT_FILE = Path("/etc/systemd/system") / _PRE_MANTIS_HOTPLUG_UNIT

# Raspberry Pi 5 RP1 USB EMI-tolerance quirk (see _setup_rp1_usb_quirk).
_RP1_QUIRK_SCRIPT = _CAN_DIR / "rp1-usb-quirk.sh"
_RP1_QUIRK_UNIT = "axol-rp1-usb-quirk.service"
_RP1_QUIRK_UNIT_FILE = Path("/etc/systemd/system") / _RP1_QUIRK_UNIT
# GUCTL1 register of each RP1 xHCI controller (DWC3 global registers live at
# base + 0xc100; the Pi 5 has one controller per USB-A port pair).
_RP1_GUCTL1_REGS = ("0x1f0020c11c", "0x1f0030c11c")


@dataclass(frozen=True)
class AttachedHubState:
    """Read-only snapshot used by the hosted CAN discovery API.

    Physical identities and serials deliberately stay in the backend.  The API
    exposes only their count plus an opaque generation maintained by the serve
    process.
    """

    configured_profiles: frozenset[str]
    candidate_identities: tuple[tuple[str, str], ...]
    validation_identity: tuple[tuple[str, ...], ...]
    # True when an unresolved device could be (or could affect) Jelly's wheel
    # or chest/lift adapter. False when the only unresolved hardware is a live
    # dual-channel hub (Axol or Mantis), or nothing is unresolved: a retry of
    # that hub's identity then has no reason to touch a pinned Jelly bus.
    # Defaults to True so a snapshot built without it is treated cautiously.
    jelly_bus_unresolved: bool = True
    # An arm saved on its own adapter is attached, so the operator can show
    # which arm is which at any time.
    separate_arms: bool = False

    @property
    def candidate_count(self) -> int:
        return len(self.candidate_identities)


@dataclass(frozen=True)
class HeadlessHubSetupResult:
    """Outcome of one noninteractive, positive-identity setup pass."""

    status: Literal["ready", "configured", "partial", "unidentified", "identify_arms"]
    configured_count: int
    message: str | None = None
    # Exact private epoch this result classified. The serve cache compares it
    # with its post-call rescan so hardware arriving in that narrow gap is not
    # accidentally stamped as already validated. Never serialized to clients.
    validation_identity: tuple[tuple[str, ...], ...] = ()
    # Serials of the leftover single-channel adapters, when nothing answered on
    # any of them. Clients only get the end of each serial.
    silent_adapters: tuple[str, ...] = ()


def _die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def _validated_usb_serial(serial: str) -> str:
    """Return one serial safe for generated udev syntax and comments.

    USB strings are supplied by attached firmware.  Never interpolate quotes,
    escapes, substitutions, control characters, or unbounded text into a
    root-owned rule file merely because a device reported them.
    """
    if not isinstance(serial, str) or _USB_SERIAL_RE.fullmatch(serial) is None:
        raise ValueError("CAN adapter serial is not a supported safe ASCII identifier")
    return serial


# Single-bus keys. A single-channel adapter's bus is keyed by its USB serial;
# the Jelly port (channel 3) of an Almond CAN Hub rev 2 by "<serial>#3". "#"
# is outside _USB_SERIAL_RE, so a key can never collide with a real serial.
_BUS_KEY_SEPARATOR = "#"


def _jelly_port_key(serial: str) -> str:
    """Bus key of the Jelly port of the rev 2 hub with USB ``serial``."""
    return f"{_validated_usb_serial(serial)}{_BUS_KEY_SEPARATOR}{REV2_JELLY_CHANNEL}"


def _split_bus_key(key: str) -> tuple[str, int | None]:
    """``(USB serial, hub channel)`` of a single-bus key.

    The channel is None for a whole single-channel adapter keyed by its
    serial. Raises ValueError for anything that is not a valid key.
    """
    if not isinstance(key, str):
        raise ValueError("CAN adapter serial is not a supported safe ASCII identifier")
    serial, separator, channel = key.partition(_BUS_KEY_SEPARATOR)
    if not separator:
        return _validated_usb_serial(serial), None
    if channel != str(REV2_JELLY_CHANNEL):
        raise ValueError("CAN bus key names an unsupported hub channel")
    return _validated_usb_serial(serial), REV2_JELLY_CHANNEL


def _validated_bus_key(key: str) -> str:
    """Return one single-bus key safe for generated udev syntax and comments."""
    _split_bus_key(key)
    return key


def _is_hub_port_key(key: object) -> bool:
    """True for a rev 2 hub's Jelly port key (not a whole adapter's serial)."""
    return isinstance(key, str) and _BUS_KEY_SEPARATOR in key


def _usb_serial_of_key(key: str) -> str:
    """USB serial of the device carrying single bus ``key`` (no validation)."""
    return key.partition(_BUS_KEY_SEPARATOR)[0]


def _bus_label(key: str) -> str:
    """How a single-bus key reads in setup output."""
    if _is_hub_port_key(key):
        return f"{_usb_serial_of_key(key)} (Jelly port)"
    return key


def _prefer_hub_ports(matches: list[str]) -> list[str]:
    """Narrow same-role responders to rev 2 Jelly ports when any answered.

    A hub's Jelly port that answers for a role takes it over a separate
    single-channel adapter answering for the same role.
    """
    return [key for key in matches if _is_hub_port_key(key)] or matches


def _hub_model_of_interface(iface: str) -> HubModel | None:
    """The hub model behind CAN netdev ``iface`` (sysfs), if it is a hub."""
    return model_of_interface(iface)


def _validate_root_directory(path: Path) -> None:
    """Require every existing component of ``path`` to be root controlled."""
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            return
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != 0
            or stat.S_IMODE(metadata.st_mode) & 0o022
        ):
            raise RuntimeError(f"CAN lock directory is not root controlled: {current}")


def _open_root_lock_file(path: Path) -> int:
    """Open and verify a fixed root-owned regular lock file without links."""
    descriptor = os.open(
        path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    )
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != 0
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o022
        ):
            raise RuntimeError(f"CAN lock file is not root controlled: {path}")
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _ensure_root_lock_file(path: Path) -> None:
    """Create a persistent root-controlled lock file if it does not exist."""
    _validate_root_directory(path.parent)
    try:
        descriptor = _open_root_lock_file(path)
    except FileNotFoundError:
        # The nearest existing ancestor was proven root-controlled above, so an
        # unprivileged process cannot race these fixed descendants into links.
        run_root(
            [
                "install",
                "-d",
                "-o",
                "root",
                "-g",
                "root",
                "-m",
                "0755",
                str(path.parent),
            ],
            check=True,
        )
        _validate_root_directory(path.parent)
        run_root(["touch", str(path)], check=True)
        run_root(["chown", "root:root", str(path)], check=True)
        run_root(["chmod", "0644", str(path)], check=True)
        descriptor = _open_root_lock_file(path)
    os.close(descriptor)


@contextlib.contextmanager
def _global_setup_lock() -> Iterator[None]:
    """Serialize every persistent setup and hub bring-up across processes.

    The context is re-entrant within one thread.  This lets ``ensure_setup``
    hold the global lock across all publication steps while ``bring_up_can``
    takes the same logical lock and then the profile lock without deadlocking.
    """
    depth = int(getattr(_LOCK_LOCAL, "depth", 0))
    if depth:
        _LOCK_LOCAL.depth = depth + 1
        try:
            yield
        finally:
            _LOCK_LOCAL.depth -= 1
        return

    _ensure_root_lock_file(_GLOBAL_LOCK_FILE)
    descriptor = _open_root_lock_file(_GLOBAL_LOCK_FILE)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        _LOCK_LOCAL.depth = 1
        yield
    finally:
        _LOCK_LOCAL.depth = 0
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _udev_attr(info: str, attr: str) -> str:
    """First value of ``attr`` in ``udevadm info -a`` output ('' if absent)."""
    return next(
        (line.split('"')[1] for line in info.splitlines() if attr in line),
        "",
    )


def _interface_usb_device_identity(iface_path: Path) -> tuple[str, str] | None:
    """Physical USB parent ``(sysfs name, safe serial)`` for a netdev."""
    try:
        resolved = iface_path.resolve(strict=True)
    except OSError:
        return None
    for device in (resolved, *resolved.parents):
        try:
            vendor = device.joinpath("idVendor").read_text().strip().lower()
            product = device.joinpath("idProduct").read_text().strip().lower()
            serial = device.joinpath("serial").read_text().strip()
        except OSError:
            continue
        if not vendor or not product:
            continue
        try:
            serial = _validated_usb_serial(serial)
        except ValueError:
            return None
        return device.name, serial
    return None


class _BusChannel(NamedTuple):
    """One serial-bearing CAN netdev and the bus it belongs to.

    ``key`` is what the adapter and role logic assigns: the USB serial for a
    whole adapter (a hub's arm pair, a single-channel adapter), or
    ``<serial>#3`` for a rev 2 hub's Jelly port. ``channel`` is the channel
    within that key (0/1 of an arm pair, 0 of a single bus). A rev 2 head
    channel has ``key`` None: no role is ever probed or assigned to it, its
    name follows from its hub (see :func:`_head_hub_serials`). ``resolved`` is False for
    every channel of a rev 2 hub that does not show exactly channels 0-3.
    """

    path: Path
    name: str
    serial: str
    dev_id: int
    key: str | None
    channel: int
    vid: str
    pid: str
    gs_usb: bool
    model: HubModel | None
    resolved: bool


def _scan_bus_channels() -> list[_BusChannel]:
    """Classify every serial-bearing ``can*`` netdev into its bus.

    The single netdev scan the role logic shares. A rev 2 hub showing
    exactly channels 0-3 splits into its arm pair (channels 0/1, keyed by the
    serial), its Jelly port (channel 3, keyed ``<serial>#3``) and its head
    channel (2, no key). Every other device keeps its serial as the key and
    its ``dev_id`` as the channel, exactly as before the rev 2 hub existed. A
    rev 2 hub with any other channel set keeps that layout too but is marked
    unresolved, so no role is assigned from it.
    """
    raw: list[tuple[Path, str, int, str, str, bool, HubModel | None]] = []
    # A hub set up over Ethernet (`axol can.ethernet`) may also be on USB;
    # its USB channels keep their kernel names and get no role.
    bridged = ethernet.bridged_serial()
    for iface_path in sorted(Path("/sys/class/net").glob("can*")):
        info = subprocess.run(
            ["udevadm", "info", "-a", "-p", str(iface_path)],
            capture_output=True,
            text=True,
        ).stdout
        serial = _udev_attr(info, "ATTRS{serial}")
        try:
            serial = _validated_usb_serial(serial)
        except ValueError:
            continue
        if serial == bridged:
            continue
        try:
            dev_id = int(_udev_attr(info, "ATTR{dev_id}"), 16)
        except ValueError:
            continue
        vid = _udev_attr(info, "ATTRS{idVendor}").lower()
        pid = _udev_attr(info, "ATTRS{idProduct}").lower()
        model = (
            model_for(
                _udev_attr(info, "ATTRS{manufacturer}") or None,
                _udev_attr(info, "ATTRS{product}") or None,
            )
            if (vid, pid) == (_VID, _PID)
            else None
        )
        raw.append(
            (iface_path, serial, dev_id, vid, pid, 'DRIVERS=="gs_usb"' in info, model)
        )

    rev2_dev_ids: dict[str, list[int]] = {}
    for _path, serial, dev_id, _vid, _pid, _gs_usb, model in raw:
        if model is CAN_HUB_REV2:
            rev2_dev_ids.setdefault(serial, []).append(dev_id)
    complete_rev2 = {
        serial
        for serial, dev_ids in rev2_dev_ids.items()
        if sorted(dev_ids) == list(range(CAN_HUB_REV2.channels))
    }

    channels: list[_BusChannel] = []
    for path, serial, dev_id, vid, pid, gs_usb, model in raw:
        key: str | None = serial
        channel = dev_id
        resolved = True
        if model is CAN_HUB_REV2:
            resolved = serial in complete_rev2
            if dev_id == REV2_HEAD_CHANNEL:
                key = None
            elif resolved and dev_id == REV2_JELLY_CHANNEL:
                key, channel = _jelly_port_key(serial), 0
        channels.append(
            _BusChannel(
                path=path,
                name=path.name,
                serial=serial,
                dev_id=dev_id,
                key=key,
                channel=channel,
                vid=vid,
                pid=pid,
                gs_usb=gs_usb,
                model=model,
                resolved=resolved,
            )
        )
    return channels


def _scan_adapters() -> dict[str, dict]:
    """Every attached gs_usb CAN bus: key -> {vid, pid, dev_ids, ...}.

    Dual-channel boards (the Axol arm hub, the Mantis) show up as one
    serial with dev_ids {0, 1}; a single-channel adapter (Jelly's
    wheel-bus CANable) as one serial with {0}. An Almond CAN Hub rev 2 shows
    up as its serial with {0, 1} (the arm pair) plus ``<serial>#3`` with {0}
    (its Jelly port); its head channel is left out. Matched on the gs_usb
    driver rather than a VID/PID so CANable firmware variants that don't use
    the candlelight 1d50:606f IDs still count; the Jetson's built-in mttcan
    controller has no USB serial and is excluded either way. An unresolved
    rev 2 hub is flagged ``unresolved`` and has no physical identity, so no
    exact-topology check accepts it.
    """
    adapters: dict[str, dict] = {}
    for bus in _scan_bus_channels():
        if bus.key is None:
            continue
        if not bus.gs_usb and (bus.vid, bus.pid) != (_VID, _PID):
            continue
        entry = adapters.setdefault(
            bus.key,
            {
                "vid": bus.vid,
                "pid": bus.pid,
                "dev_ids": set(),
                "interfaces": [],
                "physical_identities": [],
            },
        )
        if bus.model is not None:
            entry["model"] = bus.model.key
        if not bus.resolved:
            entry["unresolved"] = True
        entry["dev_ids"].add(bus.channel)
        entry["interfaces"].append((bus.name, bus.channel))
        physical = _interface_usb_device_identity(bus.path) if bus.resolved else None
        entry["physical_identities"].append(
            (bus.name, bus.channel, physical[0])
            if physical is not None and physical[1] == bus.serial
            else (bus.name, bus.channel, None)
        )
    return adapters


def _adapter_channel_records(adapter: dict) -> tuple[tuple[str, int], ...]:
    """Validated ``(netdev, dev_id)`` records retained by one adapter scan."""
    raw = adapter.get("interfaces")
    if not isinstance(raw, list):
        return ()
    records: list[tuple[str, int]] = []
    for record in raw:
        if (
            not isinstance(record, tuple)
            or len(record) != 2
            or not isinstance(record[0], str)
            or not isinstance(record[1], int)
        ):
            return ()
        records.append(record)
    if len({name for name, _dev_id in records}) != len(records):
        return ()
    return tuple(sorted(records, key=lambda item: (item[1], item[0])))


def _adapter_has_exact_channels(adapter: dict, expected: tuple[int, ...]) -> bool:
    """True only for one non-duplicated netdev record per expected channel."""
    if adapter.get("unresolved"):
        return False
    records = _adapter_channel_records(adapter)
    observed = tuple(dev_id for _name, dev_id in records)
    return observed == expected and set(adapter.get("dev_ids", set())) == set(expected)


def _adapter_belongs_to_physical_device(adapter: dict, identity: str) -> bool:
    """True when every retained netdev descends from one supported USB node."""
    sysfs_name = identity.partition("@dev")[0]
    physical = adapter.get("physical_identities")
    records = _adapter_channel_records(adapter)
    if not isinstance(physical, list) or len(physical) != len(records):
        return False
    normalized = sorted(physical, key=lambda item: (item[1], item[0]))
    return all(
        isinstance(record, tuple) and len(record) == 3 and record[2] == sysfs_name
        for record in normalized
    )


def _adapter_has_one_physical_device(adapter: dict) -> bool:
    """True when all retained channels share one known physical USB parent."""
    physical = adapter.get("physical_identities")
    records = _adapter_channel_records(adapter)
    if not isinstance(physical, list) or len(physical) != len(records):
        return False
    identities = {
        record[2]
        for record in physical
        if isinstance(record, tuple) and len(record) == 3 and record[2] is not None
    }
    return len(identities) == 1 and all(
        isinstance(record, tuple) and len(record) == 3 and record[2] in identities
        for record in physical
    )


def _detect_serials() -> list[str]:
    """Serials of every attached *dual-channel* Axol adapter.

    Candidates for the arm hub or the Mantis (same board — the caller
    disambiguates via the other profile's claimed serials). Single-channel
    devices (Jelly's wheel-bus adapter) share the generic VID/PID but can
    never be either, so they are excluded rather than left to make the scan
    ambiguous.
    """
    physical = _attached_supported_usb_devices()
    physical_counts = Counter(serial for _identity, serial in physical)
    physical_by_serial = {serial: identity for identity, serial in physical}
    return [
        serial
        for serial, a in _scan_adapters().items()
        if physical_counts[serial] == 1
        and _adapter_has_exact_channels(a, (0, 1))
        and _adapter_belongs_to_physical_device(a, physical_by_serial[serial])
        and (a["vid"], a["pid"]) == (_VID, _PID)
    ]


def _detect_single_serials(exclude: set[str]) -> list[str]:
    """Keys of attached single buses: wheel/chest bus candidates.

    A single-channel adapter by its serial, a rev 2 hub's Jelly port by
    ``<serial>#3`` (excluding the hub's serial does not exclude its port).
    """
    physical = _attached_supported_usb_devices()
    physical_counts = Counter(serial for _identity, serial in physical)
    physical_by_serial = {serial: identity for identity, serial in physical}
    return [
        serial
        for serial, a in _scan_adapters().items()
        if physical_counts[serial] <= 1
        and _adapter_has_exact_channels(a, (0,))
        and (
            _adapter_belongs_to_physical_device(a, physical_by_serial[serial])
            if physical_counts[serial] == 1
            else _adapter_has_one_physical_device(a)
        )
        and serial not in exclude
    ]


def _serials_in_rules(rules_file: Path) -> set[str]:
    """Every adapter serial a previously-written rules file is keyed on."""
    try:
        content = rules_file.read_text()
    except OSError:
        return set()
    serials: set[str] = set()
    for line in content.splitlines():
        if 'ATTRS{serial}=="' in line:
            serial = line.split('ATTRS{serial}=="')[1].split('"')[0]
            try:
                serials.add(_validated_usb_serial(serial))
            except ValueError:
                continue
    return serials


def _serial_of_interface(iface: str) -> str | None:
    """The USB serial behind a named CAN interface, or None if it's absent."""
    iface_path = Path("/sys/class/net") / iface
    if not iface_path.exists():
        return None
    info = subprocess.run(
        ["udevadm", "info", "-a", "-p", str(iface_path)],
        capture_output=True,
        text=True,
    ).stdout
    serial = next(
        (line.split('"')[1] for line in info.splitlines() if "ATTRS{serial}" in line),
        None,
    )
    if serial is None:
        return None
    try:
        return _validated_usb_serial(serial)
    except ValueError:
        return None


def _rules_serial_for(name: str, rules_file: Path | None = None) -> str | None:
    """The serial pinned to interface ``name`` in a profile's udev rules.

    For the wheel and chest names, a rule that also matches ``dev_id`` 0x3
    pins a rev 2 hub's Jelly port and reads back as its ``<serial>#3`` key.
    """
    try:
        rules = (rules_file or _UDEV_RULES_FILE).read_text()
    except OSError:
        return None
    match = re.search(
        r'ATTRS\{serial\}=="([^"]+)"([^\n]*)NAME="' + re.escape(name) + '"', rules
    )
    if match is None:
        return None
    try:
        serial = _validated_usb_serial(match.group(1))
    except ValueError:
        return None
    jelly_port = f'ATTR{{dev_id}}=="{REV2_JELLY_CHANNEL:#x}"'
    if name in (_CAN_B, _CAN_C) and jelly_port in match.group(2):
        return _jelly_port_key(serial)
    return serial


def _bus_key_of_interface(iface: str) -> str | None:
    """The single-bus key behind a named CAN interface, or None if absent.

    The USB serial, as :func:`_serial_of_interface` reports it, except that a
    rev 2 hub's Jelly port reads as ``<serial>#3`` and its head channel as
    None.
    """
    serial = _serial_of_interface(iface)
    if serial is None:
        return None
    for bus in _scan_bus_channels():
        if bus.name == iface and bus.serial == serial:
            return bus.key
    return serial


def _dual_channel_rule_serial(
    rules_file: Path, left_name: str, right_name: str
) -> str | None:
    """Serial claimed by one complete, generated dual-channel rule block.

    This is intentionally narrower than :func:`_rules_serial_for`: load-time
    hardware discovery may use it as authority while the driver is unloaded
    and no netdev exists yet, so both expected names, VID/PID, and dev IDs must
    agree on one serial. Partial or hand-written rules fail closed.
    """
    try:
        lines = rules_file.read_text().splitlines()
    except OSError:
        return None

    serials: list[str] = []
    for dev_id, name in (("0x0", left_name), ("0x1", right_name)):
        matches: list[str] = []
        generated_rule = re.compile(
            r'\s*SUBSYSTEM=="net",\s*ACTION=="add",\s*'
            rf'ATTRS\{{idVendor\}}=="{re.escape(_VID)}",\s*'
            rf'ATTRS\{{idProduct\}}=="{re.escape(_PID)}",\s*'
            r'ATTRS\{serial\}=="([^"\r\n]+)",\s*'
            rf'ATTR\{{dev_id\}}=="{re.escape(dev_id)}",\s*'
            rf'NAME="{re.escape(name)}"\s*'
        )
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            match = generated_rule.fullmatch(line)
            if match is not None:
                matches.append(match.group(1))
        if len(matches) != 1:
            return None
        try:
            serials.append(_validated_usb_serial(matches[0]))
        except ValueError:
            return None
    return serials[0] if serials[0] == serials[1] else None


def _configured_profile_usb_serials() -> dict[str, str | None]:
    """Strict persisted USB identity for each dual-channel hardware profile."""
    axol = _dual_channel_rule_serial(
        _AXOL_PROFILE.rules_file, _AXOL_PROFILE.left, _AXOL_PROFILE.right
    )
    mantis = _dual_channel_rule_serial(
        _MANTIS_PROFILE.rules_file, _MANTIS_PROFILE.left, _MANTIS_PROFILE.right
    )
    if mantis is None and not _MANTIS_PROFILE.rules_file.exists():
        # A legacy Mantis install is still an explicit operator-confirmed role.
        # Its next normal setup migrates the retired names to the current ones.
        mantis = _dual_channel_rule_serial(
            _PRE_MANTIS_RULES_FILE, _PRE_MANTIS_LEFT, _PRE_MANTIS_RIGHT
        )
    return {"axol": axol, "mantis": mantis}


def _attached_supported_usb_devices() -> tuple[tuple[str, str], ...]:
    """Attached ``(physical sysfs identity, serial)`` hub candidates.

    Keep physical identities until role assignment: two malicious or broken
    devices reporting the same serial must not collapse into one trusted hub.
    The 1d50:606f USB identity is visible before ``gs_usb`` is loaded, although
    only the driver-created netdev topology can later prove it has two channels.

    An Almond CAN Hub rev 2 (known from its USB product string, also before
    ``gs_usb`` is loaded) carries two buses axol assigns separately, so it is
    listed twice with the same physical identity: once by its serial (the arm
    pair) and once by its Jelly port key ``<serial>#3``.
    """
    devices: list[tuple[str, str]] = []
    bridged = ethernet.bridged_serial()
    for vendor_file in _USB_DEVICES.glob("*/idVendor"):
        device = vendor_file.parent
        try:
            vendor = vendor_file.read_text().strip().lower()
            product = device.joinpath("idProduct").read_text().strip().lower()
            serial = device.joinpath("serial").read_text().strip()
        except OSError:
            continue
        if (vendor, product) != (_VID, _PID):
            continue
        try:
            serial = _validated_usb_serial(serial)
        except ValueError:
            continue
        if serial == bridged:
            continue  # set up over Ethernet (axol can.ethernet)
        try:
            devnum = device.joinpath("devnum").read_text().strip()
        except OSError:
            devnum = ""
        identity = f"{device.name}@dev{devnum}" if devnum.isdecimal() else device.name
        devices.append((identity, serial))
        if model_of_usb_device(device) is CAN_HUB_REV2:
            devices.append((identity, _jelly_port_key(serial)))
    return tuple(sorted(devices))


def _attached_supported_usb_serials() -> set[str]:
    """Unique serial values of attached supported USB candidates."""
    return {serial for _identity, serial in _attached_supported_usb_devices()}


def _attached_configured_hub_serials() -> dict[str, str]:
    """Exact persisted profile claims whose supported USB device is attached."""
    claims = _configured_profile_usb_serials()
    attached_counts = Counter(
        serial for _identity, serial in _attached_supported_usb_devices()
    )
    conflicts = {
        serial
        for serial in claims.values()
        if serial is not None and list(claims.values()).count(serial) > 1
    }
    return {
        profile: serial
        for profile, serial in claims.items()
        if serial is not None
        and attached_counts[serial] == 1
        and serial not in conflicts
    }


def attached_hub_state() -> AttachedHubState:
    """Atomic read-only USB snapshot for hosted discovery and inventory.

    Candidates are physical devices not covered by one exact, non-conflicting
    generated claim: an unclaimed dual-channel hub (Axol or Mantis) and an
    unclaimed single-channel adapter (Jelly's wheel bus or the chest/lift bus)
    both start hosted discovery. An Almond CAN Hub rev 2 is two candidates on
    one physical device: its arm pair, keyed by its serial, and its Jelly
    port, keyed ``<serial>#3`` like a single-channel adapter. Their identities
    remain process-local and are used only to advance the API's opaque
    generation counter.
    """
    devices = _attached_supported_usb_devices()
    claims = _configured_profile_usb_serials()
    single_claim_values = (
        _configured_named_serial(_CAN_B),
        _configured_named_serial(_CAN_C),
        *_configured_arm_adapters().serials,
    )
    single_claims = {serial for serial in single_claim_values if serial is not None}
    adapters = _scan_adapters()
    physical_by_serial = {serial: identity for identity, serial in devices}
    profile_names = {
        "axol": (_AXOL_PROFILE.left, _AXOL_PROFILE.right),
        "mantis": (_MANTIS_PROFILE.left, _MANTIS_PROFILE.right),
    }
    live_name_owners = {
        name: serial
        for serial, adapter in adapters.items()
        for name, _dev_id in _adapter_channel_records(adapter)
    }
    serial_counts = Counter(serial for _identity, serial in devices)
    claim_counts = Counter(
        serial
        for serial in (*claims.values(), *single_claim_values)
        if serial is not None
    )
    trusted = {
        profile: serial
        for profile, serial in claims.items()
        if serial is not None
        and serial_counts[serial] == 1
        and claim_counts[serial] == 1
        and (
            (
                serial not in adapters
                and not any(name in live_name_owners for name in profile_names[profile])
            )
            or (
                serial in adapters
                and _adapter_has_exact_channels(adapters[serial], (0, 1))
                and _adapter_belongs_to_physical_device(
                    adapters[serial], physical_by_serial[serial]
                )
                and tuple(
                    name for name, _dev_id in _adapter_channel_records(adapters[serial])
                )
                == profile_names[profile]
            )
        )
    }
    claimed_serials = set(trusted.values())
    # Arms on separate adapters stand in for the hub: Axol is trusted once
    # every saved arm adapter is attached under its own arm's name.
    arms = _configured_arm_adapters()
    misnamed_arms: set[str] = set()
    for serial, name in ((arms.left, _CAN_L), (arms.right, _CAN_R)):
        if serial is None or serial_counts[serial] != 1:
            continue
        names = [name for name, _ in _adapter_channel_records(adapters.get(serial, {}))]
        owner = live_name_owners.get(name)
        if (serial in adapters and names != [name]) or owner not in {None, serial}:
            misnamed_arms.add(serial)
    if arms.serials and all(
        serial_counts[serial] == 1
        and claim_counts[serial] == 1
        and serial not in misnamed_arms
        for serial in arms.serials
    ):
        profiles = {*trusted, "axol"}
    else:
        profiles = set(trusted)
    candidates: list[tuple[str, str]] = []
    # Candidates that are not a live, physically bound dual-channel hub.
    non_hub_candidates = 0
    for identity in devices:
        serial = identity[1]
        # Duplicate physical devices reporting one serial can never inherit a
        # persisted role. Keep every physical identity unresolved so the
        # headless writer refuses to collapse them into one udev match.
        if serial_counts[serial] != 1:
            candidates.append(identity)
            non_hub_candidates += 1
            continue
        if serial in claimed_serials:
            continue

        adapter = adapters.get(serial)
        if adapter is None:
            # Before gs_usb has created netdevs the supported USB identity is
            # the only signal available. An explicit wheel/chest pin remains
            # authoritative; a genuinely raw hub still starts discovery.
            if serial not in single_claims or claim_counts[serial] != 1:
                candidates.append(identity)
                non_hub_candidates += 1
            continue
        if _adapter_has_exact_channels(
            adapter, (0, 1)
        ) and _adapter_belongs_to_physical_device(adapter, physical_by_serial[serial]):
            # A live dual-channel topology overrides a stale single-bus pin;
            # positive probing will decide whether it is Axol or Mantis.
            candidates.append(identity)
            if serial in single_claims:
                # The hub now owns a serial pinned as a Jelly bus, so
                # resolving it rewrites the wheel/chest assignment too.
                non_hub_candidates += 1
        elif serial in {value for value in claims.values() if value is not None}:
            # A profile claiming a dual hub cannot be trusted when that exact
            # attached serial now enumerates as a single/incomplete device or
            # its channels descend from another USB parent.
            candidates.append(identity)
            non_hub_candidates += 1
        elif not (
            _adapter_has_exact_channels(adapter, (0,))
            and _adapter_belongs_to_physical_device(adapter, physical_by_serial[serial])
        ):
            # More than two channels, duplicated IDs, or channels from another
            # same-serial USB parent remain visibly unresolved.
            candidates.append(identity)
            non_hub_candidates += 1
        elif (
            serial not in single_claims
            or claim_counts[serial] != 1
            or serial in misnamed_arms
        ):
            # An exact raw single channel is a wheel/chest-class adapter whose
            # bus has not been identified yet (or whose serial is pinned to
            # both roles): hosted discovery probes it for the Damiao wheel
            # motors / jelly_legs lift controller. A cleanly pinned single
            # adapter is settled hardware even while its Jelly is unpowered.
            candidates.append(identity)
            non_hub_candidates += 1

    saved_singles = single_claims | set(arms.serials)
    claim_signature = tuple(
        sorted(
            (profile, serial or "")
            for profile, serial in {
                **claims,
                "wheels": single_claim_values[0],
                "chest": single_claim_values[1],
                **({"arm_l": arms.left, "arm_r": arms.right} if arms.serials else {}),
            }.items()
        )
    )
    topology_signature = tuple(
        sorted(
            (
                serial,
                ",".join(
                    f"{name}:{dev_id}:{physical or ''}"
                    for name, dev_id, physical in sorted(
                        adapter.get("physical_identities", [])
                    )
                ),
            )
            for serial, adapter in adapters.items()
            if serial_counts[serial]
        )
    )
    # A saved single-channel adapter needs checking too: its serial says
    # nothing about which cable is plugged into it. Without this, an arm whose
    # partner is unplugged leaves neither a candidate nor a profile behind.
    validation_identity: tuple[tuple[str, ...], ...] = ()
    if candidates or profiles or any(serial_counts[key] for key in saved_singles):
        validation_identity = (
            tuple(("usb", identity, serial) for identity, serial in devices)
            + tuple(("claim", *record) for record in claim_signature)
            + tuple(("topology", *record) for record in topology_signature)
        )
    return AttachedHubState(
        configured_profiles=frozenset(profiles),
        candidate_identities=tuple(candidates),
        validation_identity=validation_identity,
        jelly_bus_unresolved=bool(non_hub_candidates),
        separate_arms=any(serial_counts[serial] for serial in arms.serials),
    )


def attached_configured_hub_profiles() -> set[str]:
    """Profiles whose exact persisted dual-channel USB hub is attached.

    This supports hosted ``axol serve`` recovery before the CAN driver has
    created or renamed netdevs. A raw ``can0`` is never classified. If stale
    rules claim one serial for both Axol and Mantis, neither claim is trusted.
    """
    return set(attached_hub_state().configured_profiles)


def _wait_for_dual_channel_serial(
    serial: str,
    *,
    timeout: float = _HUB_ENUMERATION_TIMEOUT_S,
    poll_interval: float = _HUB_ENUMERATION_POLL_S,
) -> bool:
    """Wait boundedly for both gs_usb netdevs of one attached hub serial.

    ``modprobe`` may return before the USB probe and udev add events have
    exposed both channels. Polling the exact persisted serial avoids a blind
    delay and, crucially, cannot mistake another newly-enumerated hub for the
    requested Axol/Mantis profile. For an Almond CAN Hub rev 2 it also waits
    for the Jelly port, which only counts once all four channels are present.
    """
    deadline = time.monotonic() + timeout
    while True:
        adapters = _scan_adapters()
        adapter = adapters.get(serial)
        if (
            adapter is not None
            and (adapter.get("vid"), adapter.get("pid")) == (_VID, _PID)
            and _adapter_has_exact_channels(adapter, (0, 1))
            and (
                adapter.get("model") != CAN_HUB_REV2.key
                or _adapter_has_exact_channels(
                    adapters.get(_jelly_port_key(serial), {}), (0,)
                )
            )
        ):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(poll_interval, remaining))


def _configured_arm_adapters() -> ArmAdapters:
    """The per-arm adapters a previous identification pinned, if any.

    Read from the generated rules only: a hub's rules also match ``dev_id``
    and never parse as a separate arm adapter, and a live interface name is
    not evidence of which arm is behind it.
    """
    try:
        rules = _UDEV_RULES_FILE.read_text()
    except OSError:
        return ArmAdapters()

    def pinned(name: str) -> str | None:
        match = re.search(
            r'^SUBSYSTEM=="net", ACTION=="add", ATTRS\{serial\}=="([^"\n]+)", '
            rf'NAME="{re.escape(name)}"$',
            rules,
            re.MULTILINE,
        )
        if match is None:
            return None
        try:
            return _validated_usb_serial(match.group(1))
        except ValueError:
            return None

    return ArmAdapters(pinned(_CAN_L), pinned(_CAN_R))


def _resolved_arm_adapters(
    arms: ArmAdapters | None,
    hub_serial: str | None,
    wheels_serial: str | None,
    chest_serial: str | None,
) -> ArmAdapters:
    """The arm adapters to write alongside the other roles.

    ``None`` keeps the saved ones, so a rewrite of some other role can't
    forget which arm is which. A hub carries both arms and replaces them, and
    an adapter that was given another role stops being an arm's.
    """
    if hub_serial is not None:
        return ArmAdapters()
    if arms is not None:
        return arms
    taken = {wheels_serial, chest_serial} - {None}
    return ArmAdapters(
        *(None if serial in taken else serial for serial in _configured_arm_adapters())
    )


def _configured_serial(profile: _Profile = _AXOL_PROFILE) -> str | None:
    """A profile's adapter serial as pinned by a *previous* setup, if any.

    Preferred over live adapter detection: the arm hub and the Mantis use
    the same dual-channel board (same VID/PID), so a host with both attached
    is ambiguous to a fresh scan — but not to a machine that has already
    named the profile's interfaces or written its udev rules. None while the
    arms are on separate adapters (:func:`_configured_arm_adapters`): neither
    of those is a hub.
    """
    if profile is _AXOL_PROFILE and _configured_arm_adapters().serials:
        return None
    for iface in (profile.left, profile.right):
        serial = _serial_of_interface(iface)
        if serial:
            return serial
    configured = _rules_serial_for(
        profile.left, profile.rules_file
    ) or _rules_serial_for(profile.right, profile.rules_file)
    if configured or profile is not _MANTIS_PROFILE:
        return configured

    # One-way migration from the former Mantis interface/rule names.
    for iface in (_PRE_MANTIS_LEFT, _PRE_MANTIS_RIGHT):
        serial = _serial_of_interface(iface)
        if serial:
            return serial
    return _rules_serial_for(
        _PRE_MANTIS_LEFT, _PRE_MANTIS_RULES_FILE
    ) or _rules_serial_for(_PRE_MANTIS_RIGHT, _PRE_MANTIS_RULES_FILE)


def _mantis_claimed_serials() -> set[str]:
    """Serials claimed by current or pre-Mantis persistent rules."""
    return _serials_in_rules(_MANTIS_PROFILE.rules_file) | _serials_in_rules(
        _PRE_MANTIS_RULES_FILE
    )


def hub_serial() -> str | None:
    """The Axol hub adapter's USB serial — this robot's identity.

    The hub travels with the arms, so its serial keys the robot's factory
    calibration in the cloud (see :mod:`almond_axol.robot.calibration_cloud`)
    across compute-host swaps. A configured serial wins only while it is
    attached (or while no hub is attached); a different, unambiguous attached
    hub replaces a stale pin. Serials the Mantis rig's rules claim are not
    hub candidates. Pure sysfs/udev — never touches the CAN bus, so it is safe
    to call beside a running robot process (unlike :func:`_resolve_hub_serial`,
    which probes an unpinned hub's identity over CAN).

    With the arms on separate adapters the left arm's adapter serial is the
    identity (the right one's on a right-arm-only robot).
    """
    claimed = _mantis_claimed_serials()
    attached = [s for s in _detect_serials() if s not in claimed]
    arms = _configured_arm_adapters()
    return select_hub_serial(arms.left or arms.right or _configured_serial(), attached)


def _stdin_is_tty() -> bool:
    """True when an operator can answer ``input()`` prompts.

    The web dashboard launches ``can.setup`` as a subprocess with a piped
    stdin (no tty), where a prompt would block invisibly — the prompt text
    has no trailing newline, so it never even reaches the streamed log.
    """
    return sys.stdin is not None and sys.stdin.isatty()


def _configured_named_serial(name: str) -> str | None:
    """A single-channel adapter's serial as pinned by a previous setup.

    Never inferred from a bare scan: a single-channel candlelight adapter is
    indistinguishable from unrelated hardware without probing its bus, so only
    a serial an earlier setup (interactive ``axol can.setup`` or the hosted
    discovery pass) has already pinned — a live named interface or a written
    udev rule — counts here.
    """
    # Persisted rule authority wins over a transient live occupant. During a
    # stale hub rename, a dual-channel interface can temporarily own a
    # wheel/chest managed name; treating that occupant as the saved auxiliary
    # adapter would erase the real unplugged pin on the next rewrite.
    # A rev 2 hub's Jelly port reads back as its "<serial>#3" key.
    return _rules_serial_for(name) or _bus_key_of_interface(name)


def _resolve_hub_serial() -> str | None:
    """Pick the hub serial without prompting (for headless ``ensure_setup``).

    A previously configured serial (named ``can_alm_axol_*`` interfaces, or
    the pinned serial in the udev rules) wins while its adapter is attached —
    or while no dual-channel candidate is attached at all (an unplugged hub
    keeps its pin for whenever it returns) — so re-running setup on an
    already-configured host works no matter how many other candlelight
    adapters are attached.

    A configured serial that is *absent* while a different hub is attached is
    stale — this host last ran on another Axol, or the hub was replaced — and
    must not win: preferring it would re-pin the missing adapter and leave the
    attached hub unnamed on ``canX``, which is exactly what the control
    panel's Connect used to trip over. The attached hub is registered instead
    (when it's unambiguous), matching what the interactive ``axol can.setup``
    picks in the same situation. Serials the Mantis rig's rules already claim
    are excluded from live detection — the rig uses the same dual-channel
    board as the hub (1d50:606f), so with the rig plugged in it would
    otherwise make the robot's adapter ambiguous. Several attached candidates
    still raise, since that needs the interactive flow to disambiguate.
    """
    configured = _configured_serial()
    claimed = _mantis_claimed_serials()
    attached = [s for s in _detect_serials() if s not in claimed]
    if configured and not attached:
        return configured
    if configured and configured in attached:
        identity = _identify_dual_adapter(configured)
        if identity in {"mantis", "conflict"}:
            raise RuntimeError(
                "The configured Axol CAN hub did not have a safe Axol identity; "
                "run `axol can.setup` to resolve its role"
            )
        # Silence does not erase an explicit operator assignment.
        return configured
    if len(attached) == 1:
        candidate = attached[0]
        identity = _identify_dual_adapter(candidate, reset=True)
        if identity == "axol":
            return candidate
        if identity == "mantis":
            raise RuntimeError(
                "Only a Mantis hub was detected; no Axol CAN role was written"
            )
        if identity == "conflict":
            raise RuntimeError(
                "The attached CAN hub reported both Axol and Mantis signals; "
                "no role was written"
            )
        raise RuntimeError(
            "Axol not identified — power its shoulder motors, then retry or run "
            "`axol can.setup`"
        )
    if not attached:
        return None
    raise RuntimeError(
        "Multiple CAN adapters found — run `axol can.setup` once to pick the Axol's"
    )


def _find_dual_serials(*, interactive: bool = True) -> tuple[str | None, str | None]:
    """Automatically assign attached dual-channel hubs to Axol/Mantis.

    Every attached hub is probed, including hubs already pinned by udev rules.
    A positive device response overrides a stale pin. If a configured hub is
    still silent after bounded RX recovery, the normal interactive flow offers
    Axol/Mantis assignment with Enter preserving its previous role. New silent
    hardware is likewise presented. Headless callers pass ``interactive=False``
    so an invisible prompt cannot block them: a silent configured hub then
    keeps its previous role and a new silent hub is skipped. Returns
    ``(axol_serial, mantis_serial)``.
    """
    print(f"Scanning for dual-channel CAN adapters ({_VID}:{_PID})...")
    attached = set(_detect_serials())
    # Role-specific scans deliberately exclude other CAN topologies. Keep the
    # full set too so a serial that now enumerates as (say) a wheel adapter is
    # not retained as an allegedly unplugged Axol hub as well.
    scanned = _scan_adapters()
    all_attached = set(scanned) | attached
    for serial, adapter in sorted(scanned.items()):
        if adapter.get("model") == CAN_HUB_REV2.key and adapter.get("unresolved"):
            print(
                f"  {serial}: this {CAN_HUB_REV2.label} does not show all four "
                "CAN channels, so it was skipped. Set it to four USB CAN "
                "channels, then run `axol can.setup` again."
            )
    strict_before = _configured_profile_usb_serials()
    configured_axol = strict_before.get("axol") or _configured_serial(_AXOL_PROFILE)
    configured_mantis = strict_before.get("mantis") or _configured_serial(
        _MANTIS_PROFILE
    )

    # Probe configured adapters too. Otherwise an adapter incorrectly pinned
    # as Axol once is excluded forever and can.setup never sees its Mantis
    # trigger, so every subsequent run preserves the wrong interface names.
    roles: dict[str, str | None] = {}
    for serial in sorted(attached):
        print(f"  {serial}: probing Mantis trigger / Axol shoulder...")
        roles[serial] = _identify_dual_adapter(serial, reset=True)

    def detected_for(role: str, configured: str | None) -> str | None:
        matches = sorted(serial for serial, found in roles.items() if found == role)
        if not matches:
            return None
        selected = configured if configured in matches else matches[0]
        label = "Axol shoulder" if role == "axol" else "Mantis trigger"
        print(f"  {selected}: {label} answered -> {role}")
        for serial in matches:
            if serial != selected:
                print(
                    f"  {serial}: also identified as {role}, but that role is "
                    "already assigned — skipping."
                )
        return selected

    axol = detected_for("axol", configured_axol)
    mantis = detected_for("mantis", configured_mantis)

    for serial, role in sorted(roles.items()):
        if role == "conflict":
            print(
                f"  {serial}: both Axol and Mantis identity signals answered; "
                "leaving it unassigned. Disconnect mixed hardware and retry."
            )

    unidentified = [
        serial
        for serial, role in sorted(roles.items())
        if role in {None, "silent"} and serial not in (axol, mantis)
    ]
    for serial in unidentified:
        print(f"  {serial}: no identifying device answered.")
        previous_roles = [
            role
            for role, configured in (
                ("axol", configured_axol),
                ("mantis", configured_mantis),
            )
            if serial == configured
        ]
        if len(previous_roles) == 1:
            previous = previous_roles[0]
            prompt = (
                f"    Assign it to the [a]xol arm hub or [m]antis rig "
                f"([Enter] keeps {previous}): "
            )
        elif len(previous_roles) > 1:
            previous = None
            prompt = (
                "    It is currently assigned to both products. Assign it to "
                "the [a]xol arm hub or [m]antis rig (blank skips): "
            )
        else:
            previous = None
            prompt = (
                "    Assign it to the [a]xol arm hub, [m]antis rig, "
                "or leave blank to skip: "
            )
        if interactive:
            choice = input(prompt).strip().lower()
        elif previous is not None:
            print(f"    Keeping its configured {previous} role (no terminal).")
            choice = ""
        else:
            print(
                "    Skipping — power its Axol motors / Mantis triggers and "
                "reconnect, or run `axol can.setup` from a terminal to "
                "assign it manually."
            )
            continue
        if not choice and previous is not None:
            choice = previous[0]
        if choice == "a" and axol is None:
            axol = serial
        elif choice == "m" and mantis is None:
            mantis = serial
        elif choice in ("a", "m"):
            print("    That role is already assigned — skipping.")

    # If no positive probe or explicit operator choice replaced an unplugged
    # configured role, keep its pin. In particular, leaving a different silent
    # adapter blank means "skip this adapter", not "forget the hub that is
    # temporarily unplugged". Otherwise a configured wheel/chest bus later in
    # run() would cause _apply_setup() to rewrite the rules without that hub.
    for role, configured in (
        ("axol", configured_axol),
        ("mantis", configured_mantis),
    ):
        current = axol if role == "axol" else mantis
        other = mantis if role == "axol" else axol
        if (
            current is None
            and configured is not None
            and configured not in all_attached
            and configured != other
        ):
            if role == "axol":
                axol = configured
            else:
                mantis = configured
            print(
                f"  {role.capitalize()}: adapter {configured} is not attached; "
                "keeping its configured assignment."
            )
    return axol, mantis


# --------------------------------------------------------------------------
# Single-channel adapter identification (wheels vs chest)
# --------------------------------------------------------------------------

# The jelly_legs lift controller listens on 0x420 and answers on 0x421
# (see almond_axol.robot.lift); a GET_STATUS (opcode 0x04) provokes exactly
# one status frame. Both IDs are clear of every Damiao/MyActuator range.
_JELLY_CMD_ID = 0x420
_JELLY_STATUS_ID = 0x421
_JELLY_GET_STATUS = bytes([0x04])
# SET_RATE 0 (opcode 0x05, uint16 period 0): turns the 50 ms status
# broadcast off. The board starts broadcasting as soon as it has received
# *any* frame, and that stream starves the CANable's gs_usb TX path (see
# the firmware README bench note) — so every probe sequence must silence
# the board before expecting its own transmissions to get through.
_JELLY_SET_RATE_OFF = bytes([0x05, 0x00, 0x00])
# Damiao register read: 0x7FF [id_lo, id_hi, 0x33, rid, ...]; the motor
# echoes a 0x33 reply on its feedback ID (MST_ID = 0x10 + motor ID). Register
# 60 (VBUS) is read-only.
_DAMIAO_CFG_ID = 0x7FF
_DAMIAO_WHEEL_IDS = (0x01, 0x02, 0x03, 0x04)
# The wheels that prove a bus is Jelly's. The head's pan and tilt motors are
# the same kind of Damiao at 0x01 and 0x02, so those two IDs say nothing.
_DAMIAO_WHEEL_PROOF_IDS = (0x03, 0x04)
_DAMIAO_FEEDBACK_BASE = 0x10
_PROBE_ATTEMPTS = 3
_PROBE_WINDOW_S = 0.4

# Mantis gripper CAN ID. Every Mantis consumer drives the gripper as
# Joint.GRIPPER (ESC_ID 0x08, feedback on MST_ID 0x18). Damiao ships motors at
# ESC_ID 0x01, and some grippers were built at 0x07 (Joint.WRIST_3's ID), so
# can.setup moves a gripper found on either ID to 0x08 — but only when it is
# the sole Damiao on its channel, so it can never re-ID the wrong motor.
_MANTIS_GRIPPER_ID = 0x08
_MANTIS_GRIPPER_FEEDBACK_ID = _DAMIAO_FEEDBACK_BASE + _MANTIS_GRIPPER_ID
_MANTIS_GRIPPER_REMAP_IDS = frozenset({0x01, 0x07})
# Every ESC_ID the sweep reads ESC_ID (register 8) from. Replies arrive on each
# motor's MST_ID, whatever it is (a factory motor's may be 0x000), so the sweep
# matches the register-read signature rather than the arbitration ID.
_DAMIAO_SCAN_IDS = range(0x01, 0x80)
_DAMIAO_REG_MST_ID = 7
_DAMIAO_REG_ESC_ID = 8
_DAMIAO_SCAN_PASSES = 2
_DAMIAO_SCAN_WINDOW_S = 0.4

# Dual-channel hub identity probes. The Mantis trigger is the strongest
# discriminator because it does not exist on an Axol arm. Its firmware emits
# a ``<fH`` core (normalised position + 12-bit raw ADC), optionally followed
# by one opaque byte, at 100 Hz on 0x009. The arm fallback asks its
# MyActuator shoulder-1 (ID 0x01) for status frame 1.
_AXOL_SHOULDER_REQ_ID = 0x141
_AXOL_SHOULDER_RESP_ID = 0x241
_MYACTUATOR_STATUS1 = 0x9A

# Linux ORs these flags into ``can_frame.can_id``. Identity probes only accept
# standard 11-bit data frames: masking first would let an extended, RTR, or
# error frame whose low bits happen to match a device ID create a false role.
_CAN_FRAME_TYPE_FLAGS = 0xE0000000
_CAN_SFF_MASK = 0x7FF


def _standard_data_can_id(raw_can_id: int) -> int | None:
    """Return an 11-bit data-frame ID, rejecting EFF/RTR/error frames."""
    if raw_can_id & _CAN_FRAME_TYPE_FLAGS:
        return None
    return raw_can_id & _CAN_SFF_MASK


def _probe(iface: str, frames: list[tuple[int, bytes]], match) -> bool:  # noqa: ANN001
    """Send probe frames on ``iface`` and wait briefly for a matching reply.

    The Rust CAN proxy owns SocketCAN even for this one-shot setup probe; it
    delivers only standard 11-bit data frames, so an extended, RTR, or error
    frame whose low bits happen to match a device ID can never create a false
    role (see ``CanSock::recv`` in ``axol-rt``). Unanswered probes are
    harmless: the IDs used command nothing, and a frame left queued behind an
    unpowered bus is dropped by the bring-up script's interface flap.
    """
    import asyncio

    from ...motor import CanBus

    async def run_probe() -> bool:
        hit = asyncio.Event()
        bus = CanBus(iface)

        def on_message(message) -> None:  # noqa: ANN001
            if _standard_data_can_id(message.arbitration_id) is None:
                return
            if match(message.arbitration_id, bytes(message.data)):
                hit.set()

        bus._add_listener(on_message)
        try:
            async with bus:
                for _ in range(_PROBE_ATTEMPTS):
                    for can_id, data in frames:
                        if not await bus._send(can_id, data):
                            return False  # interface down / TX queue wedged
                    try:
                        await asyncio.wait_for(hit.wait(), _PROBE_WINDOW_S)
                        return True
                    except TimeoutError:
                        pass
        except Exception:  # noqa: BLE001 - unavailable/wedged means no probe reply
            return False
        return False

    return asyncio.run(run_probe())


def _send_once(iface: str, can_id: int, data: bytes) -> None:
    """Fire one frame on ``iface`` and return; no reply expected."""
    import asyncio

    from ...motor import CanBus

    async def send() -> None:
        try:
            async with CanBus(iface) as bus:
                await bus._send(can_id, data)
        except Exception:  # noqa: BLE001 - best-effort setup cleanup
            pass

    asyncio.run(send())


def _probe_chest(iface: str) -> bool:
    """True when a jelly_legs board answers a GET_STATUS on ``iface``.

    Each attempt sends SET_RATE 0 before the GET_STATUS so the board's
    status broadcast stays off — both for the probe's own reply and for
    whatever runs on this bus next.
    """
    return _probe(
        iface,
        [
            (_JELLY_CMD_ID, _JELLY_SET_RATE_OFF),
            (_JELLY_CMD_ID, _JELLY_GET_STATUS),
        ],
        lambda can_id, _data: can_id == _JELLY_STATUS_ID,
    )


def _probe_wheels(iface: str) -> bool:
    """True when a back wheel's Damiao motor (ID 0x03 or 0x04) answers on ``iface``.

    Only the back pair is asked: the head's motors sit at 0x01 and 0x02, and
    a head on its own adapter must never be named, and then driven, as wheels.

    The reply must arrive on the motor's own feedback ID as well as carry the
    register-read signature: on a bus shared with the jelly_legs board, a
    status frame (0x421) whose position/velocity bytes happened to spell
    ``[id, 0x00, 0x33, ...]`` must not pass as a wheel.
    """
    frames = [
        (_DAMIAO_CFG_ID, bytes([mid, 0x00, 0x33, 60, 0, 0, 0, 0]))
        for mid in _DAMIAO_WHEEL_PROOF_IDS
    ]

    def is_reply(can_id: int, data: bytes) -> bool:
        return (
            len(data) == 8
            and data[2] == 0x33
            and data[1] == 0x00
            and data[0] in _DAMIAO_WHEEL_PROOF_IDS
            and can_id == _DAMIAO_FEEDBACK_BASE + data[0]
        )

    return _probe(iface, frames, is_reply)


def _probe_mantis_trigger(iface: str) -> bool:
    """True when a valid Mantis trigger broadcast is observed on ``iface``."""

    def is_trigger(can_id: int, data: bytes) -> bool:
        if can_id != TRIGGER_CAN_ID:
            return False
        decoded = decode_trigger_payload(data)
        if decoded is None:
            return False
        position, raw = decoded
        # Validate the otherwise-unused ADC field too so unrelated traffic
        # sharing 0x009 cannot identify a hub.
        return 0.0 <= position <= 1.0 and raw <= 0x0FFF

    # No request is necessary: the trigger publishes continuously at 100 Hz.
    return _probe(iface, [], is_trigger)


def _probe_axol_shoulder(iface: str) -> bool:
    """True when the Axol arm's shoulder-1 motor answers on ``iface``."""
    request = bytes([_MYACTUATOR_STATUS1, 0, 0, 0, 0, 0, 0, 0])
    return _probe(
        iface,
        [(_AXOL_SHOULDER_REQ_ID, request)],
        lambda can_id, data: (
            can_id == _AXOL_SHOULDER_RESP_ID
            and len(data) == 8
            and data[0] == _MYACTUATOR_STATUS1
        ),
    )


def _scan_damiao_motors(iface: str) -> dict[int, int] | None:
    """``{ESC_ID: MST_ID}`` for every Damiao motor answering on ``iface``.

    Read-only: each motor is asked for its ESC_ID register (0x33 read), which
    enables or moves nothing. Returns None when the bus can't be opened or
    its TX path is wedged, so silence is never mistaken for "no motors".
    """
    import asyncio

    from ...motor import CanBus

    async def run_scan() -> dict[int, int] | None:
        found: dict[int, int] = {}
        bus = CanBus(iface)

        def on_message(message) -> None:  # noqa: ANN001
            can_id = _standard_data_can_id(message.arbitration_id)
            if can_id is None or can_id == _DAMIAO_CFG_ID:
                return
            data = bytes(message.data)
            if len(data) != 8 or data[2] != 0x33 or data[3] != _DAMIAO_REG_ESC_ID:
                return
            esc_id = data[0] | (data[1] << 8)
            # A real reply echoes the addressed ID and carries it as the value.
            if (
                esc_id in _DAMIAO_SCAN_IDS
                and int.from_bytes(data[4:8], "little") == esc_id
            ):
                found[esc_id] = can_id

        bus._add_listener(on_message)
        try:
            async with bus:
                for _ in range(_DAMIAO_SCAN_PASSES):
                    for mid in _DAMIAO_SCAN_IDS:
                        request = bytes(
                            [mid & 0xFF, mid >> 8, 0x33, _DAMIAO_REG_ESC_ID, 0, 0, 0, 0]
                        )
                        if not await bus._send(_DAMIAO_CFG_ID, request):
                            return None
                    await asyncio.sleep(_DAMIAO_SCAN_WINDOW_S)
        except Exception:  # noqa: BLE001 - unavailable/wedged bus: unknown, not empty
            return None
        return found

    return asyncio.run(run_scan())


def _set_damiao_can_id(iface: str, esc_id: int, mst_id: int, new_id: int) -> None:
    """Move the Damiao at ``esc_id`` to ``new_id`` (MST_ID ``0x10 + new_id``)."""
    import asyncio

    from ...motor import CanBus
    from ...motor.damiao import DamiaoMotor

    async def run() -> None:
        async with CanBus(iface) as bus:
            await DamiaoMotor(bus, esc_id, mst_id).set_can_id(new_id)
            await asyncio.sleep(0.3)  # let the flash store finish

    asyncio.run(run())


def _normalize_mantis_gripper_id(side: str, iface: str) -> None:
    """Move a lone Mantis gripper on ID 0x01 or 0x07 to ID 0x08."""
    found = _scan_damiao_motors(iface)
    if found is None:
        print(f"  {iface}: could not check the {side} gripper's motor ID.")
        return
    if not found:
        print(
            f"  {iface}: no gripper motor answered. Power on the {side} gripper, "
            "then run `axol can.setup` again to check its motor ID."
        )
        return
    if len(found) > 1:
        ids = ", ".join(f"{esc_id:#04x}" for esc_id in sorted(found))
        print(
            f"  WARNING: {iface} has {len(found)} motors (IDs {ids}). Each Mantis "
            "channel needs one gripper motor, so no ID was changed. Disconnect "
            "the extra motor, then run `axol can.setup` again."
        )
        return
    ((esc_id, mst_id),) = found.items()
    if esc_id == _MANTIS_GRIPPER_ID and mst_id == _MANTIS_GRIPPER_FEEDBACK_ID:
        print(f"  {iface}: {side} gripper motor is on ID {_MANTIS_GRIPPER_ID:#04x}.")
        return
    if esc_id != _MANTIS_GRIPPER_ID and esc_id not in _MANTIS_GRIPPER_REMAP_IDS:
        flag = "--l" if side == "left" else "--r"
        print(
            f"  WARNING: the {side} gripper motor on {iface} is on ID {esc_id:#04x}, "
            f"not {_MANTIS_GRIPPER_ID:#04x}. Change it with `axol motor.set-can-id "
            f"--target mantis {flag} --current-id {esc_id:#04x} "
            f"--new-id {_MANTIS_GRIPPER_ID:#04x} --type damiao`."
        )
        return
    print(
        f"  {iface}: moving the {side} gripper motor from ID {esc_id:#04x} "
        f"(feedback {mst_id:#05x}) to ID {_MANTIS_GRIPPER_ID:#04x} "
        f"(feedback {_MANTIS_GRIPPER_FEEDBACK_ID:#05x})..."
    )
    try:
        _set_damiao_can_id(iface, esc_id, mst_id, _MANTIS_GRIPPER_ID)
    except Exception as exc:  # noqa: BLE001 - reported, then verified below
        print(f"  WARNING: {iface}: changing the gripper motor ID failed: {exc}")
    after = _scan_damiao_motors(iface)
    if after == {_MANTIS_GRIPPER_ID: _MANTIS_GRIPPER_FEEDBACK_ID}:
        print(
            f"  {iface}: {side} gripper motor is now on ID {_MANTIS_GRIPPER_ID:#04x}."
        )
        return
    seen = "nothing" if not after else ", ".join(f"{i:#04x}" for i in sorted(after))
    print(
        f"  WARNING: {iface}: the {side} gripper motor did not take ID "
        f"{_MANTIS_GRIPPER_ID:#04x} (answering: {seen}). Power-cycle the gripper, "
        "then run `axol can.setup` again."
    )


def _normalize_mantis_gripper_ids(profile: _Profile) -> None:
    """Check each Mantis channel's gripper motor ID and fix a known wrong one.

    Runs before the profile's bring-up verification, which probes the gripper
    on ID 0x08 and would otherwise report a mis-IDed gripper as silent.
    """
    channels = [profile.left, profile.right]
    try:
        bring_up_interfaces(channels)
    except RuntimeError as exc:
        print(f"  Skipping the gripper motor ID check: {exc}")
        return
    print("Checking Mantis gripper motor IDs...")
    for side, iface in zip(("left", "right"), channels, strict=True):
        _normalize_mantis_gripper_id(side, iface)


def _ifaces_for_serial(serial: str) -> list[str]:
    """The arm-pair CAN interfaces of hub ``serial``, ordered by channel.

    Exactly channels 0 and 1, or empty. A rev 2 hub's head channel and Jelly
    port are separate buses and never part of its pair.
    """
    try:
        serial = _validated_usb_serial(serial)
    except ValueError:
        return []
    records = [bus for bus in _scan_bus_channels() if bus.key == serial]
    if not all(bus.resolved for bus in records):
        return []
    found = sorted((bus.channel, bus.name) for bus in records)
    if [dev_id for dev_id, _name in found] != [0, 1]:
        return []
    if len({name for _dev_id, name in found}) != 2:
        return []
    return [name for _, name in found]


def _identify_dual_adapter(serial: str, *, reset: bool = False) -> DualHubIdentity:
    """Probe a dual hub: Axol, Mantis, silence/failure, or conflicting signals.

    Both products use identical USB hardware, so identity comes from the CAN
    devices behind it. Silence leaves the decision to the operator instead of
    turning an unpowered Mantis into an arm hub (or vice versa). Explicit
    ``can.setup`` passes ``reset=True`` so every attached supported hub is
    pair-reset before identification; runtime callers can retain a healthy
    first pass while still receiving bounded recovery when it is silent.
    """
    ifaces = _ifaces_for_serial(serial)
    if len(ifaces) != 2:
        return "silent"
    try:
        # An UP gs_usb interface can still be TX-only with wedged RX. Preserve
        # a healthy first pass, but if either half is down recover the adapter
        # pair together before probing. Pair-wide ordering matters for this
        # dual-channel firmware: both channels go down before either comes up.
        if reset or not all(iface_up(iface) for iface in ifaces):
            _recover_hub_pair(ifaces)
        else:
            bring_up_interfaces(ifaces, force_cycle=False)
    except RuntimeError:
        return "silent"

    # Initial probe plus two bounded pair recoveries. A powered Mantis/Axol
    # therefore corrects a stale udev role during ordinary ``can.setup``;
    # genuinely unpowered identical USB hardware still falls back to the
    # operator instead of being guessed.
    for attempt in range(3):
        mantis = any(_probe_mantis_trigger(iface) for iface in ifaces)
        axol = any(_probe_axol_shoulder(iface) for iface in ifaces)
        if mantis and axol:
            print(
                f"  WARNING: both a Mantis trigger and an Axol shoulder answered "
                f"behind {serial}; refusing to guess."
            )
            return "conflict"
        if mantis:
            return "mantis"
        if axol:
            return "axol"
        if attempt < 2:
            print(
                "    No identity response; recovering both CAN channels and retrying..."
            )
            try:
                _recover_hub_pair(ifaces)
            except RuntimeError:
                return "silent"
    return "silent"


def _iface_for_serial(serial: str) -> str | None:
    """The current interface name of a single bus (adapter or Jelly port)."""
    try:
        serial = _validated_bus_key(serial)
    except ValueError:
        return None
    found = [
        bus.name for bus in _scan_bus_channels() if bus.key == serial and bus.resolved
    ]
    return found[0] if len(found) == 1 else None


def _probe_jelly_bus(iface: str) -> SingleBusIdentity | None:
    """What of Jelly answers on the up interface ``iface``, if anything.

    Returns ``"wheels"`` (Damiao wheel motors), ``"chest"`` (the jelly_legs
    lift controller), ``"shared"`` (both: the lift is wired onto the wheel
    bus), or None. Every frame it sends is a read or the lift board's
    broadcast-off command, so nothing moves.
    """
    # Silence any jelly_legs board before the wheel probe: the board starts
    # its 50 ms broadcast after the first frame it sees (the wheel probe's
    # own Damiao reads would wake it), and that stream starves the CANable's
    # TX path — on a shared bus the wheel probe would then go deaf and the
    # bus would be misclassified as chest-only. Harmless where no board is
    # listening; a frame queued on a dead bus is dropped by the reset.
    _send_once(iface, _JELLY_CMD_ID, _JELLY_SET_RATE_OFF)
    time.sleep(0.05)
    wheels = _probe_wheels(iface)
    chest = _probe_chest(iface)
    if chest and wheels:
        # The lift is wired onto the wheel bus: one adapter, both devices.
        return "shared"
    if chest:
        return "chest"
    if wheels:
        return "wheels"
    return None


# Adapters already reset for the silence they are in now, as (key, USB
# identity). Replugging gives a new identity and an answer clears the entry, so
# either one allows a reset again.
_reset_while_silent: set[tuple[str, str | None]] = set()


def _usb_identity_of(key: str) -> str | None:
    """Physical attachment of a single bus; it changes when it is replugged."""
    found = [
        identity
        for identity, serial in _attached_supported_usb_devices()
        if serial == key
    ]
    return found[0] if len(found) == 1 else None


def _identify_adapter(
    serial: str, *, reset: bool = False, recover_silence: bool = True
) -> SingleBusIdentity | None:
    """Probe a single-channel adapter's bus.

    Returns ``"wheels"`` (Damiao motors answered), ``"chest"`` (the jelly_legs
    board answered), ``"shared"`` (both did — the lift is wired onto the wheel
    bus), ``"arm"`` (an Axol arm's shoulder motor answered; which arm is not
    knowable from the bus), or None when nothing answered.

    Explicit ``can.setup`` passes ``reset=True`` for a previously identified
    wheel/Jelly or chest/lift adapter. Unknown generic gs_usb devices get a
    non-disruptive first probe with ``recover_silence=False``; a positive match
    is reset later during final setup, while an unrelated device is not flapped.

    A silent adapter is reset once, in case its receive path is wedged, and
    then only probed until it answers or is replugged. An unpowered bus is
    silent on every pass, and cycling an adapter that still holds unsent frames
    is the suspected cause of USB controller crashes seen on a Raspberry Pi 5.
    """
    iface = _iface_for_serial(serial)
    if iface is None:
        return None
    attachment = (serial, _usb_identity_of(serial))
    was_up = iface_up(iface)
    try:
        bring_up_interfaces([iface], force_cycle=reset or not was_up)
    except RuntimeError:
        return None

    if reset:
        _reset_while_silent.add(attachment)
    may_reset = recover_silence and attachment not in _reset_while_silent
    # An explicit reset still gets a second look at a device that is starting.
    attempts = 2 if may_reset or reset else 1
    for attempt in range(attempts):
        found = _probe_jelly_bus(iface)
        if found is None and _probe_axol_shoulder(iface):
            found = "arm"
        if found is not None:
            _reset_while_silent.discard(attachment)
            return found
        if attempt < attempts - 1 and may_reset:
            print(f"    No device response on {iface}; resetting and retrying...")
            _reset_while_silent.add(attachment)
            try:
                bring_up_interfaces([iface], force_cycle=True)
            except RuntimeError:
                return None
    if not recover_silence and not was_up:
        # Probing needed the unknown interface UP, but silence means it may be
        # unrelated to Axol. Restore the administrative state we found.
        run_root(["ip", "link", "set", iface, "down"], check=False)
    return None


def _dual_channel_rules(serial: str, profile: _Profile) -> str:
    """udev rules block for a profile's dual-channel adapter."""
    serial = _validated_usb_serial(serial)
    return (
        f"# {profile.label} dual-channel CAN adapter\n"
        f"# Adapter serial: {serial}\n"
        f"# Channel 0 -> left\n"
        f'SUBSYSTEM=="net", ACTION=="add", ATTRS{{idVendor}}=="{_VID}", ATTRS{{idProduct}}=="{_PID}", ATTRS{{serial}}=="{serial}", ATTR{{dev_id}}=="0x0", NAME="{profile.left}"\n'
        f"# Channel 1 -> right\n"
        f'SUBSYSTEM=="net", ACTION=="add", ATTRS{{idVendor}}=="{_VID}", ATTRS{{idProduct}}=="{_PID}", ATTRS{{serial}}=="{serial}", ATTR{{dev_id}}=="0x1", NAME="{profile.right}"\n'
        f"# Every (re-)enumeration — boot or a mid-session USB drop — pulls in\n"
        f"# the bring-up service so the channels come back configured and up.\n"
        f"# Tagged on the USB device rather than the net interfaces: the NAME=\n"
        f"# rules above put every real hotplug add mid-rename, and systemd\n"
        f'# skips SYSTEMD_WANTS on renaming devices ("device is renaming").\n'
        f'SUBSYSTEM=="usb", ENV{{DEVTYPE}}=="usb_device", ACTION=="add", ATTR{{idVendor}}=="{_VID}", ATTR{{idProduct}}=="{_PID}", ATTR{{serial}}=="{serial}", TAG+="systemd", ENV{{SYSTEMD_WANTS}}+="{profile.hotplug_unit}"\n'
    )


def _publish_privileged_text(path: Path, content: str, *, mode: str = "0644") -> None:
    """Atomically publish root-owned text at one fixed privileged path."""
    _validate_root_directory(path.parent)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix="axol-root-text-", delete=False
    ) as staged:
        staged.write(content)
        staged.flush()
        os.fsync(staged.fileno())
        staged_path = Path(staged.name)

    destination_temp = path.parent / f".{path.name}.{secrets.token_hex(12)}.tmp"
    published = False
    try:
        run_root(
            [
                "install",
                "-d",
                "-o",
                "root",
                "-g",
                "root",
                "-m",
                "0755",
                str(path.parent),
            ],
            check=True,
        )
        _validate_root_directory(path.parent)
        run_root(
            [
                "install",
                "-o",
                "root",
                "-g",
                "root",
                "-m",
                mode,
                str(staged_path),
                str(destination_temp),
            ],
            check=True,
        )
        run_root(["sync", "-f", str(destination_temp)], check=True)
        run_root(["mv", "-fT", str(destination_temp), str(path)], check=True)
        _validate_root_directory(path.parent)
        run_root(["sync", "-f", str(path.parent)], check=True)
        published = True
    finally:
        staged_path.unlink(missing_ok=True)
        if not published:
            run_root(["rm", "-f", str(destination_temp)], check=False)


def _head_hub_serials(
    hub_serial: str | None, wheels_serial: str | None, chest_serial: str | None
) -> list[str]:
    """USB serials of the hubs whose channel 2, if they have one, is the head bus.

    The hub carrying the arms, or the one whose Jelly port is in use. A rev 1
    hub and a single-channel adapter have no channel 2, so naming it matches
    nothing there. At most one hub can own the name, and the arms' hub wins.
    """
    if hub_serial:
        return [hub_serial]
    for key in (wheels_serial, chest_serial):
        if key is not None and _is_hub_port_key(key):
            return [_usb_serial_of_key(key)]
    return []


def _head_channel_misnamed(hub_serial: str | None) -> bool:
    """True when an attached rev 2 hub's head channel lacks its name."""
    return hub_serial is not None and any(
        bus.serial == hub_serial
        and bus.key is None
        and bus.resolved
        and bus.name != _CAN_H
        for bus in _scan_bus_channels()
    )


def _write_udev_rules(
    hub_serial: str | None,
    wheels_serial: str | None = None,
    chest_serial: str | None = None,
    profile: _Profile = _AXOL_PROFILE,
    *,
    arms: ArmAdapters | None = None,
) -> None:
    """Publish a profile's naming rules. ``arms=None`` keeps saved arm adapters."""
    print(f"Writing udev rules to {profile.rules_file} (requires sudo)...")
    if hub_serial is not None:
        _validated_usb_serial(hub_serial)
    for key in (wheels_serial, chest_serial):
        if key is not None:
            _validated_bus_key(key)
    if profile is _AXOL_PROFILE:
        arms = _resolved_arm_adapters(arms, hub_serial, wheels_serial, chest_serial)
        for serial in arms.serials:
            _validated_usb_serial(serial)
    else:
        arms = ArmAdapters()
    content = ""
    hotplug_serials: set[str] = set()
    if hub_serial:
        content += _dual_channel_rules(hub_serial, profile)
        hotplug_serials.add(hub_serial)
    # Single-channel adapters, matched by serial alone: CANable firmware
    # variants ship various VID/PIDs, and the serial already identifies the
    # exact adapter. A rev 2 hub's Jelly port shares its serial with three
    # other channels, so its rule also matches the hub's VID/PID and dev_id.
    for label, name, key in (
        ("Left arm", _CAN_L, arms.left),
        ("Right arm", _CAN_R, arms.right),
        ("Jelly wheel bus", _CAN_B, wheels_serial),
        ("Chest bus (Jelly lift controller)", _CAN_C, chest_serial),
    ):
        if not key:
            continue
        serial, channel = _split_bus_key(key)
        if channel is None:
            content += (
                f"# {label} (single-channel adapter)\n"
                f"# Adapter serial: {serial}\n"
                f'SUBSYSTEM=="net", ACTION=="add", ATTRS{{serial}}=="{serial}", NAME="{name}"\n'
            )
        else:
            content += (
                f"# {label} ({CAN_HUB_REV2.label} Jelly port, channel {channel})\n"
                f"# Adapter serial: {serial}\n"
                f'SUBSYSTEM=="net", ACTION=="add", ATTRS{{idVendor}}=="{_VID}", ATTRS{{idProduct}}=="{_PID}", ATTRS{{serial}}=="{serial}", ATTR{{dev_id}}=="{channel:#x}", NAME="{name}"\n'
            )
        if serial in hotplug_serials:
            # The hub's arm-pair rules above already pull in the unit.
            continue
        hotplug_serials.add(serial)
        content += f'SUBSYSTEM=="usb", ENV{{DEVTYPE}}=="usb_device", ACTION=="add", ATTR{{serial}}=="{serial}", TAG+="systemd", ENV{{SYSTEMD_WANTS}}+="{profile.hotplug_unit}"\n'
    if profile is _AXOL_PROFILE:
        for serial in _head_hub_serials(hub_serial, wheels_serial, chest_serial):
            content += (
                f"# Head bus ({CAN_HUB_REV2.label} channel {REV2_HEAD_CHANNEL}, absent on other hubs)\n"
                f'SUBSYSTEM=="net", ACTION=="add", ATTRS{{idVendor}}=="{_VID}", ATTRS{{idProduct}}=="{_PID}", ATTRS{{serial}}=="{serial}", ATTR{{dev_id}}=="{REV2_HEAD_CHANNEL:#x}", NAME="{_CAN_H}"\n'
            )
    _publish_privileged_text(profile.rules_file, content)
    print("  Done.")


def _reload_udev() -> None:
    print("Reloading udev rules (requires sudo)...")
    run_root(["udevadm", "control", "--reload-rules"], check=True)
    run_root(["systemctl", "restart", "systemd-udevd"], check=True)
    print("  Done.")


def _without_bridged_roles(
    hub_serial: str | None, wheels_serial: str | None, chest_serial: str | None
) -> tuple[str | None, str | None, str | None]:
    """The USB assignments left once the Ethernet bridge's roles are removed.

    A name the bridge (``axol can.ethernet``) owns is its virtual interface;
    no USB adapter may be renamed to it.
    """
    bridged = ethernet.bridged_interfaces()
    if _CAN_L in bridged or _CAN_R in bridged:
        hub_serial = None
    if _CAN_B in bridged:
        wheels_serial = None
    if _CAN_C in bridged:
        chest_serial = None
    return hub_serial, wheels_serial, chest_serial


def drop_bridged_usb_rules() -> None:
    """Remove the USB naming rules of the roles the Ethernet bridge took over.

    An adapter that once held a role (say an old wheel-bus adapter) would
    otherwise keep a rule naming it after the bridge's interface.
    """
    configured = (
        _configured_serial(_AXOL_PROFILE),
        _configured_named_serial(_CAN_B),
        _configured_named_serial(_CAN_C),
    )
    kept = _without_bridged_roles(*configured)
    arms_bridged = bool({_CAN_L, _CAN_R} & ethernet.bridged_interfaces())
    if arms_bridged and _configured_arm_adapters().serials:
        _write_udev_rules(*kept, arms=ArmAdapters())
        _reload_udev()
    elif kept != configured:
        _write_udev_rules(*kept)
        _reload_udev()


def _interface_rename_plan(
    records: list[tuple[str, str, int]],
    target: dict[tuple[str, int], str],
    *,
    managed_names: set[str] | None = None,
    reserved_names: set[str] | None = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return collision-free ``(temporary, final)`` interface rename stages.

    ``records`` contains ``(current_name, USB serial, dev_id)``. Every source
    that needs a new final name is first moved to a short temporary name. Any
    *other* interface currently occupying one of those final names is staged
    too, which is what lets two attached hubs recover when their stale
    Axol/Mantis assignments are exactly swapped.

    The second stage includes only interfaces claimed by ``target``. An
    unclaimed stale occupant remains under its temporary name until a later
    profile pass gives it the right final name (or until it is replugged).
    ``managed_names`` also evicts names whose role was removed entirely, and
    ``reserved_names`` prevents temporary names colliding with unrelated live
    network interfaces.
    """
    by_name = {name: (serial, dev_id) for name, serial, dev_id in records}
    final_by_source = {
        name: target[(serial, dev_id)]
        for name, serial, dev_id in records
        if (serial, dev_id) in target and target[(serial, dev_id)] != name
    }
    participants = set(final_by_source)
    participants.update(
        final
        for final in final_by_source.values()
        if final in by_name and final not in final_by_source
    )
    for name in managed_names or set():
        if name in by_name and target.get(by_name[name]) != name:
            participants.add(name)
    if not participants:
        return [], []

    # Linux IFNAMSIZ leaves 15 visible characters. Keep the generated names
    # well below that and avoid every live/final name so a partial run remains
    # diagnosable and the second profile pass can still discover ``can*``.
    used = set(by_name) | set(target.values()) | (reserved_names or set())
    temporary_by_source: dict[str, str] = {}
    next_index = 0
    for source in sorted(participants):
        while True:
            temporary = f"can_tmp{next_index}"
            next_index += 1
            if temporary not in used:
                break
        temporary_by_source[source] = temporary
        used.add(temporary)

    temporary_stage = [
        (source, temporary_by_source[source]) for source in sorted(participants)
    ]
    final_stage = [
        (temporary_by_source[source], final)
        for source, final in sorted(final_by_source.items())
    ]
    return temporary_stage, final_stage


def _validate_adapter_assignments(
    hub_serial: str | None,
    wheels_serial: str | None,
    chest_serial: str | None,
    arms: ArmAdapters = ArmAdapters(),
) -> None:
    """Reject one physical adapter being assigned to incompatible roles."""
    seen: dict[str, str] = {}
    for role, serial in (
        ("arm hub", hub_serial),
        ("left arm", arms.left),
        ("right arm", arms.right),
        ("wheel bus", wheels_serial),
        ("chest bus", chest_serial),
    ):
        if not serial:
            continue
        if role == "arm hub":
            _validated_usb_serial(serial)
        else:
            # A rev 2 hub's Jelly port is its own bus: the hub's serial may
            # carry the arms while "<serial>#3" carries Jelly.
            _validated_bus_key(serial)
        previous_role = seen.get(serial)
        if previous_role:
            raise RuntimeError(
                f"Adapter {_bus_label(serial)} cannot be assigned to both the "
                f"{previous_role} and {role}."
            )
        seen[serial] = role


def _rename_interfaces(
    hub_serial: str | None,
    wheels_serial: str | None = None,
    chest_serial: str | None = None,
    profile: _Profile = _AXOL_PROFILE,
    *,
    arms: ArmAdapters | None = None,
) -> None:
    """Rename existing CAN interfaces to their target names without replug.

    All participants are staged through temporary names first. This recovers a
    swapped Axol/Mantis pin or wheel/chest pin even while each desired final
    name is occupied by the other adapter. Stale managed-name occupants are
    evicted even when their replacement is absent.
    """
    print("Renaming CAN interfaces (requires sudo)...")
    if profile == _AXOL_PROFILE:
        arms = _resolved_arm_adapters(arms, hub_serial, wheels_serial, chest_serial)
    else:
        arms = ArmAdapters()
    _validate_adapter_assignments(hub_serial, wheels_serial, chest_serial, arms)

    # (bus key, channel within it) -> persistent name. The wheel/chest buses
    # are single-channel (an adapter or a rev 2 Jelly port), so their only
    # interface is channel 0 of their key.
    target: dict[tuple[str, int], str] = {}
    if hub_serial:
        target[(hub_serial, 0)] = profile.left
        target[(hub_serial, 1)] = profile.right
    if arms.left:
        target[(arms.left, 0)] = _CAN_L
    if arms.right:
        target[(arms.right, 0)] = _CAN_R
    if wheels_serial:
        target[(wheels_serial, 0)] = _CAN_B
    if chest_serial:
        target[(chest_serial, 0)] = _CAN_C
    head_hubs: list[str] = []
    if profile == _AXOL_PROFILE:
        head_hubs = _head_hub_serials(hub_serial, wheels_serial, chest_serial)

    net_dir = Path("/sys/class/net")
    records: list[tuple[str, str, int]] = []
    physical_records: dict[tuple[str, str, int], tuple[str, str] | None] = {}
    for bus in _scan_bus_channels():
        key = bus.key
        if key is None:
            # A rev 2 head channel. Its hub's Axol setup names it; any other
            # one keeps its kernel name, and gives up the head's name if it
            # still has it from an earlier setup.
            wanted = bus.resolved and bus.serial in head_hubs
            stale = profile == _AXOL_PROFILE and bus.name == _CAN_H
            if not wanted and not stale:
                continue
            key = f"{bus.serial}#{REV2_HEAD_CHANNEL}"
            if wanted:
                target[(key, bus.channel)] = _CAN_H
        record = (bus.name, key, bus.channel)
        records.append(record)
        # An unresolved rev 2 hub has no trusted physical topology.
        physical_records[record] = (
            _interface_usb_device_identity(bus.path) if bus.resolved else None
        )

    record_counts = Counter((serial, dev_id) for _name, serial, dev_id in records)
    duplicated_targets = {
        identity for identity in target if record_counts[identity] > 1
    }
    if duplicated_targets:
        raise RuntimeError(
            "Multiple live CAN interfaces report the same target serial/channel; "
            "refusing to rename any interface"
        )

    for role, serial, expected_ids in (
        ("dual-channel hub", hub_serial, {0, 1}),
        ("left arm adapter", arms.left, {0}),
        ("right arm adapter", arms.right, {0}),
        ("wheel bus", wheels_serial, {0}),
        ("chest bus", chest_serial, {0}),
    ):
        if serial is None:
            continue
        matched = [record for record in records if record[1] == serial]
        if not matched:
            continue
        physical = {physical_records[record] for record in matched}
        if (
            {record[2] for record in matched} != expected_ids
            or len(matched) != len(expected_ids)
            or len(physical) != 1
            or None in physical
            or next(iter(physical))[1] != _usb_serial_of_key(serial)
        ):
            raise RuntimeError(
                f"The configured {role} does not have one unambiguous physical "
                "USB/channel topology; refusing to rename any interface"
            )

    by_name = {name: (serial, dev_id) for name, serial, dev_id in records}
    existing_names = {path.name for path in net_dir.iterdir()}

    # Refuse to mutate anything if a requested destination is occupied by a
    # network interface that is not one of the serial-bearing CAN adapters we
    # scanned. This catches reserved-name collisions before the all-down phase.
    for destination in set(target.values()):
        if destination in existing_names and destination not in by_name:
            raise RuntimeError(
                f"Cannot rename a CAN interface to {destination}: that name "
                "is already used by an unrelated network interface."
            )

    # A Mantis setup must never evict the Axol profile (or its wheel/chest
    # buses), and vice versa. Wheel/chest names belong only to the Axol pass.
    managed_names = {profile.left, profile.right}
    if profile == _AXOL_PROFILE:
        managed_names.update({_CAN_B, _CAN_C, _CAN_H})

    temporary_stage, final_stage = _interface_rename_plan(
        records,
        target,
        managed_names=managed_names,
        reserved_names=existing_names,
    )
    final_by_temporary = dict(final_stage)
    for source, temporary in temporary_stage:
        final = final_by_temporary.get(temporary)
        if final is None:
            print(f"  {source} -> {temporary} (clearing a stale occupied name)")
        else:
            print(f"  {source} -> {final}")
        run_root(["ip", "link", "set", source, "down"], check=True)

    for source, temporary in temporary_stage:
        run_root(["ip", "link", "set", source, "name", temporary], check=True)
    for temporary, final in final_stage:
        run_root(["ip", "link", "set", temporary, "name", final], check=True)

    print("  Done.")


def _install_privileged_script(path: Path, content: str) -> None:
    """Install root-executed shell content outside operator-writable state.

    ``axol can.setup`` may itself be running as the non-root operator and use
    sudo one command at a time.  Stage the generated bytes in a private
    temporary file, then let ``install`` create a root-owned 0755 directory and
    root-owned 0755 destination.  In particular, never put a systemd/cron
    executable below ``ALMOND_HOME``: that tree is intentionally writable by
    the operator and would turn the hotplug unit into a root-code-execution
    primitive.
    """
    _publish_privileged_text(path, content, mode="0755")


def _legacy_profile_scripts(profile: _Profile) -> set[Path]:
    """Old operator-state executables that must no longer appear in cron."""
    names = {profile.cron_script.name}
    if profile is _MANTIS_PROFILE:
        names.add(f"startup_{_PRE_MANTIS_NAME}.sh")
    return {directory / name for directory in _LEGACY_CAN_DIRS for name in names}


# Argument the bring-up script takes to configure only interfaces that are
# not up. Hotplug and the arm hub's USB reset pass it: a re-enumerating
# adapter's new interfaces start down, while every other adapter's healthy
# bus stays up and is left alone. Boot, setup and the e-stop purge run the
# script without it and cycle every present interface.
_ONLY_DOWN_ARG = "--only-down"


def _lone_arm_script(profile: _Profile) -> str:
    """Bring-up branch for one arm on its own adapter while the other is absent.

    Only for an adapter with a single netdev: half of a dual-channel hub is
    still skipped, because cycling one of its channels alone can wedge it.
    """
    if profile is not _AXOL_PROFILE:
        return ""
    return (
        f"elif ip link show {profile.left} >/dev/null 2>&1 "
        f"|| ip link show {profile.right} >/dev/null 2>&1; then\n"
        f"    # Separate arm adapters, one of them unplugged.\n"
        f"    for IFACE in {profile.left} {profile.right}; do\n"
        f'        NETDEVS=("/sys/class/net/${{IFACE}}/device/net/"*)\n'
        f'        if [ -e "${{NETDEVS[0]}}" ] && [ "${{#NETDEVS[@]}}" -eq 1 ]; then\n'
        f'            ip link set "${{IFACE}}" down 2>/dev/null || true\n'
        f'            ip link set "${{IFACE}}" type can bitrate {_BITRATE}\n'
        f'            ip link set "${{IFACE}}" txqueuelen {_TXQUEUELEN}\n'
        f'            ip link set "${{IFACE}}" up\n'
        f"        fi\n"
        f"    done\n"
    )


def _cron_script_text(profile: _Profile = _AXOL_PROFILE) -> str:
    """A profile's bring-up script (see :func:`_write_cron_script`)."""
    script = (
        f"#!/bin/bash\n"
        f"# Bring up {profile.label} CAN interfaces\n"
        f"#\n"
        f"# Runs at boot (@reboot root crontab) and on every (re-)enumeration\n"
        f"# of an adapter (udev -> {profile.hotplug_unit}), so a mid-session USB\n"
        f"# drop of the hub comes back configured without operator action.\n"
        f"#\n"
        f"# The left/right interfaces are channels of one dual-channel gs_usb\n"
        f"# adapter. Bring them down together, configure, then up together —\n"
        f"# flapping the channels one at a time (down/up L, then down/up R)\n"
        f"# toggles the adapter into a state where TX works but no RX frame is\n"
        f"# delivered. Skipped entirely when the adapter is unplugged (other\n"
        f"# buses below must still come up).\n"
        f"#\n"
        f"# With {_ONLY_DOWN_ARG} (hotplug, and after the arm hub's USB reset) only\n"
        f"# interfaces that are not up are configured: re-enumerating one\n"
        f"# adapter must not take another adapter's live bus down. Without it\n"
        f"# (boot, setup, the e-stop purge) every present interface is cycled.\n"
        f"set -euo pipefail\n\n"
        f"ONLY_DOWN=0\n"
        f'if [ "${{1:-}}" = "{_ONLY_DOWN_ARG}" ]; then\n'
        f"    ONLY_DOWN=1\n"
        f"fi\n\n"
        f"is_up() {{\n"
        f"    local flags\n"
        f'    flags=$(cat "/sys/class/net/$1/flags" 2>/dev/null || echo 0)\n'
        f"    [ $(( flags & 1 )) -eq 1 ]\n"
        f"}}\n\n"
        f"# A bus bridged over Ethernet (axol can.ethernet) is a virtual\n"
        f"# interface with no device behind it. The bridge owns it: nothing\n"
        f"# here configures or cycles it.\n"
        f"is_bridged() {{\n"
        f'    [ -e "/sys/class/net/$1" ] && [ ! -e "/sys/class/net/$1/device" ]\n'
        f"}}\n\n"
        f"# Every setup/hotplug profile takes the global lock first, then its\n"
        f"# profile lock. A Python setup that already owns the global lock marks\n"
        f"# that inherited fact explicitly before invoking this script.\n"
        f'if [ "${{{_GLOBAL_LOCK_ENV}:-}}" != "1" ]; then\n'
        f'    exec 8<"{_GLOBAL_LOCK_FILE}"\n'
        f"    flock 8\n"
        f"fi\n"
        f'exec 9<"{profile.lock_file}"\n'
        f"flock 9\n\n"
        f"# The two channels enumerate a beat apart, so the trigger for the\n"
        f"# first can run before the second exists. Give the pair a moment.\n"
        f"for _ in $(seq 1 30); do\n"
        f"    if ip link show {profile.left} >/dev/null 2>&1 "
        f"&& ip link show {profile.right} >/dev/null 2>&1; then\n"
        f"        break\n"
        f"    fi\n"
        f"    sleep 0.1\n"
        f"done\n\n"
        f"if ip link show {profile.left} >/dev/null 2>&1 "
        f"&& ip link show {profile.right} >/dev/null 2>&1; then\n"
        f"    if is_bridged {profile.left} || is_bridged {profile.right}; then\n"
        f'        echo "{profile.left}/{profile.right} bridged over Ethernet — left alone"\n'
        f'    elif [ "${{ONLY_DOWN}}" = "1" ] && is_up {profile.left} '
        f"&& is_up {profile.right}; then\n"
        f'        echo "{profile.left}/{profile.right} already up — left alone"\n'
        f"    else\n"
        f"        for IFACE in {profile.left} {profile.right}; do\n"
        f'            ip link set "${{IFACE}}" down 2>/dev/null || true\n'
        f"        done\n"
        f"        for IFACE in {profile.left} {profile.right}; do\n"
        f'            ip link set "${{IFACE}}" type can bitrate {_BITRATE}\n'
        f'            ip link set "${{IFACE}}" txqueuelen {_TXQUEUELEN}\n'
        f"        done\n"
        f"        for IFACE in {profile.left} {profile.right}; do\n"
        f'            ip link set "${{IFACE}}" up\n'
        f"        done\n"
        f"    fi\n"
        f"{_lone_arm_script(profile)}"
        f"else\n"
        f'    echo "{profile.left}/{profile.right} not present — skipping bring-up"\n'
        f"fi\n"
    )
    if profile is _AXOL_PROFILE:
        script += _mic74x_transceiver_script()
        script += (
            f"\n# Wheel, chest and head buses: each cycles on its own, with no\n"
            f"# flap-together dance — and each skipped when absent, so an\n"
            f"# unplugged adapter never blocks the others' bring-up.\n"
            f"for IFACE in {_CAN_B} {_CAN_C} {_CAN_H}; do\n"
            f'    if ip link show "${{IFACE}}" >/dev/null 2>&1; then\n'
            f'        if is_bridged "${{IFACE}}"; then\n'
            f'            echo "${{IFACE}} bridged over Ethernet — left alone"\n'
            f"            continue\n"
            f"        fi\n"
            f'        if [ "${{ONLY_DOWN}}" = "1" ] && is_up "${{IFACE}}"; then\n'
            f'            echo "${{IFACE}} already up — left alone"\n'
            f"            continue\n"
            f"        fi\n"
            f'        ip link set "${{IFACE}}" down 2>/dev/null || true\n'
            f'        ip link set "${{IFACE}}" type can bitrate {_BITRATE}\n'
            f'        ip link set "${{IFACE}}" txqueuelen {_TXQUEUELEN}\n'
            f'        ip link set "${{IFACE}}" up\n'
            f"    fi\n"
            f"done\n"
            f"\n# Arm buses on direct CAN interfaces (`axol can.setup --left/--right`),\n"
            f"# one kernel name per line in {CAN_DIRECT_LIST}. Each is a\n"
            f"# separate controller: configured on its own, skipped when absent.\n"
            f'if [ -f "{CAN_DIRECT_LIST}" ]; then\n'
            f'    while IFS= read -r IFACE || [ -n "${{IFACE}}" ]; do\n'
            f'        [[ "${{IFACE}}" =~ ^[A-Za-z0-9_.-]{{1,15}}$ ]] || continue\n'
            f'        if ip link show "${{IFACE}}" >/dev/null 2>&1; then\n'
            f'            if [ "${{ONLY_DOWN}}" = "1" ] && is_up "${{IFACE}}"; then\n'
            f'                echo "${{IFACE}} already up — left alone"\n'
            f"                continue\n"
            f"            fi\n"
            f'            ip link set "${{IFACE}}" down 2>/dev/null || true\n'
            f'            ip link set "${{IFACE}}" type can bitrate {_BITRATE}\n'
            f'            ip link set "${{IFACE}}" txqueuelen {_TXQUEUELEN}\n'
            f'            ip link set "${{IFACE}}" up\n'
            f"        else\n"
            f'            echo "${{IFACE}} not present — skipping bring-up"\n'
            f"        fi\n"
            f'    done < "{CAN_DIRECT_LIST}"\n'
            f"fi\n"
        )
    return script


def _write_cron_script(profile: _Profile = _AXOL_PROFILE) -> None:
    """Write a profile's bring-up script.

    On the robot profile the script also covers the wheel and chest buses;
    every interface is optional and checked for presence at runtime, so one
    script serves every hardware combination — arm-only, Jelly-only, chest-
    only, or all of them — and an unplugged adapter never blocks the rest.
    """
    print(f"Writing CAN startup script to {profile.cron_script}...")
    _ensure_root_lock_file(_GLOBAL_LOCK_FILE)
    _ensure_root_lock_file(profile.lock_file)
    _install_privileged_script(profile.cron_script, _cron_script_text(profile))
    print("  Done.")


def _reset_script_text() -> str:
    """The arm hub's USB reset: clears what a link flap cannot, then brings up.

    ``gs_can_close()`` kills the host's in-flight URBs and sends the adapter a
    mode reset, but the hub firmware keeps the frames it had already accepted
    (up to ``GS_MAX_TX_URBS``, 10 per channel) and transmits them on the next
    open: the kernel logs one "Unexpected unused echo id" per replayed frame.
    Behind a stalled bus those are the session's last position commands, so a
    flap only defers the jump to whatever brings the bus back. A USB port
    reset re-enumerates the hub; the bring-up script then configures the
    fresh interfaces. Arms on separate adapters have both of them reset. The
    single-channel wheel and chest adapters keep the plain flap the bring-up
    script gives them.

    The script reads the product string of the hub behind the arm channels.
    An Almond CAN Hub rev 2 drops everything queued for a channel when the
    channel closes, and a USB reset would also drop its head bus and its
    Jelly port. So for rev 2 the script only takes the two arm channels down,
    and the bring-up then configures them and brings them back up together.
    """
    left, right = _AXOL_PROFILE.left, _AXOL_PROFILE.right
    return (
        f"#!/bin/bash\n"
        f"# USB-reset the Almond Axol arm hub, then bring the CAN interfaces up.\n"
        f"#\n"
        f"# The hub firmware keeps frames it already accepted through a link\n"
        f"# down/up and transmits them on the next open, so the purge after a\n"
        f"# stalled bus resets the device instead of flapping its channels.\n"
        f"# Written by `axol can.setup`; run by the realtime core's purge and by\n"
        f"# can.setup's recovery (granted by `axol provision`).\n"
        f"set -euo pipefail\n\n"
        f'if [ "${{{_GLOBAL_LOCK_ENV}:-}}" != "1" ]; then\n'
        f'    exec 8<"{_GLOBAL_LOCK_FILE}"\n'
        f"    flock 8\n"
        f"fi\n\n"
        f"# One hub carries both arms. Arms on separate adapters have one each,\n"
        f"# and each adapter holds its own arm's frames, so reset them all.\n"
        f"HUBS=()\n"
        f"NAMES=()\n"
        f"RESET=0\n"
        f"for IFACE in {left} {right}; do\n"
        f'    if [ -e "/sys/class/net/${{IFACE}}/device" ]; then\n'
        f'        NAMES+=("${{IFACE}}")\n'
        f'        HUB=$(readlink -f "/sys/class/net/${{IFACE}}/device/..")\n'
        f'        if [ "${{#HUBS[@]}}" -eq 0 ] || [ "${{HUBS[0]}}" != "${{HUB}}" ]; then\n'
        f'            HUBS+=("${{HUB}}")\n'
        f"        fi\n"
        f"    fi\n"
        f"done\n\n"
        f'if [ "${{#HUBS[@]}}" -eq 0 ]; then\n'
        f'    echo "{left}/{right} not present — no hub to reset"\n'
        f"fi\n\n"
        f'for HUB in ${{HUBS[@]+"${{HUBS[@]}}"}}; do\n'
        f"    # The {CAN_HUB_REV2.label} drops what it queued for a channel when\n"
        f"    # the channel closes, so cycling its arm channels clears it. A USB\n"
        f"    # reset would also drop its head and Jelly buses: never reset it.\n"
        f"    PRODUCT=\n"
        f'    if [ -f "${{HUB}}/product" ]; then\n'
        f'        PRODUCT=$(cat "${{HUB}}/product" 2>/dev/null || true)\n'
        f"    fi\n"
        f'    if [ "${{PRODUCT}}" = "{CAN_HUB_REV2.product}" ]; then\n'
        f"        for IFACE in {left} {right}; do\n"
        f'            ip link set "${{IFACE}}" down 2>/dev/null || true\n'
        f"        done\n"
        f'        echo "arm hub ${{HUB##*/}}: {CAN_HUB_REV2.label}, arm channels cycled"\n'
        f'    elif [ -f "${{HUB}}/busnum" ]; then\n'
        f'        BUS=$(cat "${{HUB}}/busnum")\n'
        f'        DEV=$(cat "${{HUB}}/devnum")\n'
        f"        RESET=1\n"
        f"        if command -v usbreset >/dev/null 2>&1 && "
        f'usbreset "$(printf "%03d/%03d" "${{BUS}}" "${{DEV}}")"; then\n'
        f'            echo "arm hub ${{HUB##*/}}: USB reset"\n'
        f"        else\n"
        f"            # No usbreset (or it failed): deauthorize and reauthorize, which\n"
        f"            # unbinds gs_usb and re-enumerates the hub the same way.\n"
        f'            echo 0 > "${{HUB}}/authorized"\n'
        f"            sleep 0.5\n"
        f'            echo 1 > "${{HUB}}/authorized"\n'
        f'            echo "arm hub ${{HUB##*/}}: reauthorized"\n'
        f"        fi\n"
        f"    fi\n"
        f"done\n\n"
        f"# gs_usb rebinds inside the reset; udev renames the new netdevs.\n"
        f"for _ in $(seq 1 50); do\n"
        f'    if [ "${{RESET}}" -eq 0 ]; then\n'
        f"        break\n"
        f"    fi\n"
        f"    MISSING=0\n"
        f'    for IFACE in ${{NAMES[@]+"${{NAMES[@]}}"}}; do\n'
        f'        ip link show "${{IFACE}}" >/dev/null 2>&1 || MISSING=1\n'
        f"    done\n"
        f'    if [ "${{MISSING}}" -eq 0 ]; then\n'
        f"        break\n"
        f"    fi\n"
        f"    sleep 0.1\n"
        f"done\n\n"
        f"# fd 8 (the global lock) survives the exec; the flag stops the bring-up\n"
        f"# script from reopening it and deadlocking on itself. Only the reset\n"
        f"# hub's fresh interfaces are down: the Jelly buses stay up untouched.\n"
        f'exec env {_GLOBAL_LOCK_ENV}=1 bash "{_AXOL_PROFILE.cron_script}" '
        f"{_ONLY_DOWN_ARG}\n"
    )


def _write_reset_script() -> None:
    """Install :func:`_reset_script_text` at :data:`CAN_RESET_SCRIPT`."""
    print(f"Writing CAN adapter reset script to {CAN_RESET_SCRIPT}...")
    _ensure_root_lock_file(_GLOBAL_LOCK_FILE)
    _install_privileged_script(CAN_RESET_SCRIPT, _reset_script_text())
    print("  Done.")


def _root_script_command(script: Path) -> list[str]:
    """``bash script``, flagged when this thread already holds the global lock.

    The generated scripts take the global lock themselves; reopening it while
    this thread owns it would deadlock. The unflagged form is the one
    ``axol provision`` grants for non-interactive callers.
    """
    command = ["bash", str(script)]
    if int(getattr(_LOCK_LOCAL, "depth", 0)):
        command = ["env", f"{_GLOBAL_LOCK_ENV}=1", *command]
    return command


def _recover_hub_pair(channels: list[str]) -> None:
    """Recover a silent dual hub: USB reset where installed, else a pair cycle.

    Every recovery cycle of the arm hub is also a moment its firmware can
    release frames queued behind an earlier stall (seen 2026-09-22: the right
    arm drove to the stalled session's last pose during ``can.setup``). The
    reset script clears them first; other hubs, and hosts that have not been
    set up with it yet, keep the paired down/up cycle.

    An Almond CAN Hub rev 2 is never USB-reset: its firmware drops what it
    queued for a channel when the channel closes, so the pair cycle is enough,
    and a reset would also drop its head bus and its Jelly port.
    """
    if any(_hub_model_of_interface(channel) is CAN_HUB_REV2 for channel in channels):
        bring_up_interfaces(channels, force_cycle=True)
        return
    if CAN_RESET_SCRIPT.exists() and set(channels) == {_CAN_L, _CAN_R}:
        print("  Arm hub: USB reset (drops frames the adapter still holds)...")
        run_root(_root_script_command(CAN_RESET_SCRIPT), check=True)
        return
    bring_up_interfaces(channels, force_cycle=True)


def _read_root_crontab() -> str:
    """Read root's crontab, distinguishing an empty table from inspection errors."""
    result = run_root(["env", "LC_ALL=C", "crontab", "-l"])
    if result.returncode == 0:
        return result.stdout or ""
    if "no crontab" in (result.stderr or "").lower():
        return ""
    detail = (result.stderr or "").strip() or f"exit {result.returncode}"
    raise RuntimeError(f"could not inspect root crontab: {detail}")


def _register_cron(profile: _Profile = _AXOL_PROFILE) -> None:
    print("Registering @reboot cron entry in root crontab (requires sudo)...")
    cron_entry = f"@reboot {profile.cron_script}"
    existing = _read_root_crontab()
    # Every historical profile lived below operator-writable ALMOND_HOME.
    # Remove all exact generated entries on either profile's next setup, not
    # merely the profile being configured: a hub reclassification can leave
    # the other profile absent while its old root cron entry still exists.
    legacy_entries = {
        f"@reboot {legacy}"
        for configured_profile in (_AXOL_PROFILE, _MANTIS_PROFILE)
        for legacy in _legacy_profile_scripts(configured_profile)
    }
    kept: list[str] = []
    current_seen = False
    for line in existing.splitlines():
        stripped = line.strip()
        if stripped in legacy_entries:
            continue
        if stripped == cron_entry:
            if current_seen:
                continue
            current_seen = True
        kept.append(line)
    if current_seen and kept == existing.splitlines():
        print("  Entry already present — skipping.")
    else:
        if not current_seen:
            kept.append(cron_entry)
        new_crontab = "\n".join(kept).rstrip("\n") + "\n"
        run_root(["crontab", "-"], input_text=new_crontab, check=True)
        print(f"  Registered: {cron_entry}")


def _remove_pre_mantis_config() -> None:
    """Remove superseded Mantis rule/script/unit names during migration."""
    # Inspect and rewrite the root scheduler first. Older cron entries pointed
    # directly into an operator-writable ~/.almond tree; deleting a generated
    # script before a failed crontab update would let the operator recreate it
    # and retain root execution at the next reboot.
    existing = _read_root_crontab()
    obsolete = {
        f"@reboot {directory / f'startup_{_PRE_MANTIS_NAME}.sh'}"
        for directory in _LEGACY_CAN_DIRS | {_CAN_DIR}
    }
    kept = [line for line in existing.splitlines() if line.strip() not in obsolete]
    if len(kept) != len(existing.splitlines()):
        new_crontab = "\n".join(kept).rstrip("\n") + "\n"
        run_root(["crontab", "-"], input_text=new_crontab, check=True)

    unit_exists = _PRE_MANTIS_HOTPLUG_UNIT_FILE.exists()
    if unit_exists:
        # The retired unit may itself execute that writable script. Prove it is
        # stopped and disabled before removing its definition.
        run_root(["systemctl", "stop", _PRE_MANTIS_HOTPLUG_UNIT], check=True)
        run_root(["systemctl", "disable", _PRE_MANTIS_HOTPLUG_UNIT], check=True)
        run_root(["rm", "-f", str(_PRE_MANTIS_HOTPLUG_UNIT_FILE)], check=True)
        run_root(["systemctl", "daemon-reload"], check=True)

    # Only after every scheduler reference is neutralized may the superseded
    # udev rule and generated root-owned script be deleted.
    for path in (_PRE_MANTIS_RULES_FILE, _PRE_MANTIS_CRON_SCRIPT):
        if path.exists():
            run_root(["rm", "-f", str(path)], check=True)


def _hotplug_unit_text(profile: _Profile = _AXOL_PROFILE) -> str:
    """The systemd unit :func:`_write_hotplug_unit` installs."""
    return (
        f"# Installed by `axol can.setup`. Pulled in by {profile.rules_file}\n"
        f"# whenever the adapter (re-)enumerates: a mid-session USB drop\n"
        f"# recreates the interfaces down and unconfigured, and this\n"
        f"# service brings them back up without operator action. Interfaces\n"
        f"# that are already up belong to another adapter and are left alone.\n"
        f"[Unit]\n"
        f"Description=Bring up {profile.label} CAN interfaces on adapter hotplug\n"
        f"\n"
        f"[Service]\n"
        f"Type=oneshot\n"
        f"ExecStart=/bin/bash {profile.cron_script} {_ONLY_DOWN_ARG}\n"
    )


def _write_hotplug_unit(profile: _Profile = _AXOL_PROFILE) -> None:
    """Install the systemd unit the udev rules pull in on adapter hotplug.

    udev tags the adapter's USB device with ``SYSTEMD_WANTS=<hotplug unit>``
    (see :func:`_write_udev_rules`), so every (re-)enumeration — boot or a
    mid-session USB drop — runs the startup script and the interfaces come
    back configured and up within a second, no operator action needed. The
    Mantis rig gets its own unit: the handheld is unplugged far more often
    than the arm hub. The unit passes ``--only-down``: the arm hub and the
    Jelly adapters share one unit, and re-enumerating one of them must not
    cycle the others' live buses.
    """
    print(
        f"Writing hotplug bring-up unit to {profile.hotplug_unit_file} "
        "(requires sudo)..."
    )
    _publish_privileged_text(profile.hotplug_unit_file, _hotplug_unit_text(profile))
    run_root(["systemctl", "daemon-reload"], check=True)
    print("  Done.")


def _refresh_generated_can_scripts() -> None:
    """Rewrite installed bring-up scripts and hotplug units that are outdated.

    Hosts set up by an older release keep their generated files until setup
    next writes them. Discovery refreshes the ones already installed, so the
    ``--only-down`` behaviour (a USB reset of the arm hub no longer cycles the
    Jelly buses) reaches them without a manual ``axol can.setup``. Nothing is
    created that setup did not install, and no interface is touched.
    """

    def outdated(path: Path, text: str) -> bool:
        try:
            return path.exists() and path.read_text() != text
        except OSError:
            return False

    reload_units = False
    for profile in (_AXOL_PROFILE, _MANTIS_PROFILE):
        if outdated(profile.cron_script, _cron_script_text(profile)):
            print(f"Refreshing CAN startup script {profile.cron_script}...")
            _install_privileged_script(profile.cron_script, _cron_script_text(profile))
        if outdated(profile.hotplug_unit_file, _hotplug_unit_text(profile)):
            print(f"Refreshing hotplug unit {profile.hotplug_unit_file}...")
            _publish_privileged_text(
                profile.hotplug_unit_file, _hotplug_unit_text(profile)
            )
            reload_units = True
    if outdated(CAN_RESET_SCRIPT, _reset_script_text()):
        print(f"Refreshing CAN adapter reset script {CAN_RESET_SCRIPT}...")
        _install_privileged_script(CAN_RESET_SCRIPT, _reset_script_text())
    if reload_units:
        run_root(["systemctl", "daemon-reload"], check=True)


def _is_raspberry_pi_5() -> bool:
    """True on Raspberry Pi 5 family boards (the RP1-southbridge USB ports)."""
    try:
        model = Path("/proc/device-tree/model").read_text()
    except OSError:
        return False
    return "Raspberry Pi 5" in model


def _remove_rp1_quirk_unit() -> None:
    """Remove a stale quirk unit, including legacy operator-script references."""
    if not _RP1_QUIRK_UNIT_FILE.exists():
        return
    # Prove the old service is no longer running before deleting its
    # definition.  Older releases pointed this root service at an
    # operator-writable script; ignoring a stop failure would leave those bytes
    # executing while also removing the most direct way to retry or diagnose
    # the service teardown.
    run_root(["systemctl", "stop", _RP1_QUIRK_UNIT], check=True)
    run_root(["systemctl", "disable", _RP1_QUIRK_UNIT], check=True)
    run_root(["rm", "-f", str(_RP1_QUIRK_UNIT_FILE)], check=True)
    run_root(["systemctl", "daemon-reload"], check=True)


def _setup_rp1_usb_quirk() -> None:
    """Raise the RP1 xHCI's EMI tolerance on Raspberry Pi 5 hosts.

    The Pi 5's RP1 USB controllers ship with a hair-trigger loss-of-activity /
    babble detector. Electrical noise from the arms' motor drivers coupling
    into the hub's full-speed USB link trips it, and the kernel disables the
    port (``usb usb3-port1: disabled by hub (EMI?), re-enabling...``) or the
    adapter drops off the bus entirely — disconnects that the same robot never
    shows on ZED Box / Jetson hosts. Setting bit 0 (the LOA filter) of each
    controller's GUCTL1 register makes the detector ride out those glitches;
    it's the workaround recommended by Raspberry Pi engineers
    (forums.raspberrypi.com/viewtopic.php?t=363780).

    The register resets on reboot, so this installs a boot-time oneshot unit
    and also applies it immediately. No-op on non-Pi-5 hosts.
    """
    if not _is_raspberry_pi_5():
        _remove_rp1_quirk_unit()
        return
    if not Path("/usr/bin/busybox").exists():
        _remove_rp1_quirk_unit()
        print(
            "WARNING: busybox not found — skipping the RP1 USB EMI quirk "
            "(install busybox and re-run `axol can.setup`)."
        )
        return
    print("Applying RP1 USB EMI-tolerance quirk (Pi 5 only, requires sudo)...")
    regs = " ".join(_RP1_GUCTL1_REGS)
    script = (
        f"#!/bin/bash\n"
        f"# Raspberry Pi 5 (RP1) USB EMI-tolerance quirk for the Axol CAN hub.\n"
        f"#\n"
        f"# Sets bit 0 (LOA filter enable) of GUCTL1 in each RP1 xHCI\n"
        f"# controller so EMI glitches on the hub's full-speed link no longer\n"
        f'# disable the port ("disabled by hub (EMI?)" disconnects in dmesg).\n'
        f"# Recommended by Raspberry Pi engineers:\n"
        f"#   https://forums.raspberrypi.com/viewtopic.php?t=363780\n"
        f"#\n"
        f"# The register resets on reboot; {_RP1_QUIRK_UNIT} re-applies it.\n"
        f"set -euo pipefail\n\n"
        f"for reg in {regs}; do\n"
        f'    val=$(busybox devmem "$reg")\n'
        f'    busybox devmem "$reg" 32 $(( val | 1 ))\n'
        f"done\n"
    )
    _install_privileged_script(_RP1_QUIRK_SCRIPT, script)
    unit = (
        f"# Installed by `axol can.setup` on Raspberry Pi 5 hosts.\n"
        f"[Unit]\n"
        f"Description=RP1 USB EMI-tolerance quirk for the Axol CAN hub\n"
        f"\n"
        f"[Service]\n"
        f"Type=oneshot\n"
        f"ExecStart=/bin/bash {_RP1_QUIRK_SCRIPT}\n"
        f"\n"
        f"[Install]\n"
        f"WantedBy=multi-user.target\n"
    )
    _publish_privileged_text(_RP1_QUIRK_UNIT_FILE, unit)
    run_root(["systemctl", "daemon-reload"], check=True)
    run_root(["systemctl", "enable", "--now", _RP1_QUIRK_UNIT], check=True)
    print("  Done.")


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``can.setup`` subcommand."""
    parser = subparsers.add_parser(
        "can.setup",
        help="Auto-detect and configure Axol/Mantis CAN interfaces.",
    )
    parser.add_argument(
        "--left",
        default=None,
        metavar="IFACE",
        help="Run the left arm on this CAN interface of the computer (e.g. can0). "
        "Without --left or --right, can.setup finds the arms itself.",
    )
    parser.add_argument(
        "--right",
        default=None,
        metavar="IFACE",
        help="Run the right arm on this CAN interface of the computer (e.g. can1). "
        "Without --left or --right, can.setup finds the arms itself.",
    )
    parser.set_defaults(func=run)


def rx_alive_per_arm(profile: _Profile = _AXOL_PROFILE) -> tuple[bool, bool]:
    """(left, right) — True where a motor answers on that side's bus.

    Verifies the adapter's receive path, not just the interface state: the
    dual-channel gs_usb adapter can come out of a down/up cycle in a state
    where TX still works but no received frame is ever delivered (kernel-side
    everything looks healthy — UP, ERROR-ACTIVE, correct bitrate). Probes the
    profile's ``probe_joint`` — the shoulder on the robot arm, the gripper on
    the Mantis (its buses carry nothing else).

    Per-side results matter because one healthy side must not mask the other:
    a bus with no responding motors (arm powered off, harness fault, dead
    transceiver channel) looks identical to the adapter wedge on that side.
    """
    import asyncio

    from ...motor import CanBus, Motor

    async def probe(channel: str) -> bool:
        try:
            async with CanBus(channel) as bus:
                await asyncio.wait_for(
                    Motor(bus, profile.probe_joint).get_error_code(), timeout=0.7
                )
                return True
        except Exception:  # noqa: BLE001 - silence means "no RX", whatever the cause
            return False

    async def probe_all() -> tuple[bool, bool]:
        await asyncio.sleep(0.5)  # let the freshly-upped interfaces settle
        left, right = await asyncio.gather(probe(profile.left), probe(profile.right))
        return left, right

    return asyncio.run(probe_all())


def rx_alive(profile: _Profile = _AXOL_PROFILE) -> bool:
    """True when at least one motor answers on either side."""
    return any(rx_alive_per_arm(profile))


def bring_up_can(profile: _Profile = _AXOL_PROFILE) -> None:
    """Serialize and run one profile's complete bring-up/recovery sequence."""
    with _global_setup_lock():
        _bring_up_can_locked(profile)


def _bring_up_can_locked(profile: _Profile = _AXOL_PROFILE) -> None:
    """Run the bring-up script, then verify RX and recover its hub pair.

    Every down/up cycle of the adapter's channels toggles it between a healthy
    state and the TX-only wedge described in :func:`rx_alive_per_arm`, so a
    bring-up that lands in the wedge is recovered by another pair cycle. The
    full startup script runs once so the Jelly wheel and chest/lift buses
    are reset once too; hub RX retries never re-flap those healthy single buses.
    A robot with its motors powered off is indistinguishable from the wedge,
    hence the bounded retries and the warning instead of an error. Results are
    reported per side: one answering side proves the adapter is healthy (no
    retry), while the other side staying silent is called out instead of being
    masked by it.
    """
    print("Bringing up CAN interfaces (requires sudo)...")
    script_command = ["bash", str(profile.cron_script)]
    if int(getattr(_LOCK_LOCAL, "depth", 0)):
        # The generated script must still take its profile lock, but reopening
        # the global flock while this thread owns it would deadlock.
        script_command = ["env", f"{_GLOBAL_LOCK_ENV}=1", *script_command]
    noun = "arm" if profile is _AXOL_PROFILE else "gripper"
    if ethernet.bridged_interfaces() and not ethernet.start_bridge():
        print(
            f"  WARNING: the Ethernet bridge did not come up. See "
            f"`journalctl -u {ethernet.UNIT}`."
        )
    adapter_present = (Path("/sys/class/net") / profile.left).exists() and (
        Path("/sys/class/net") / profile.right
    ).exists()
    if adapter_present and ethernet.is_virtual(profile.left):
        # Bridged over Ethernet: the script leaves these alone and there is
        # no gs_usb RX wedge to recover from. Report what answers.
        run_root(script_command, check=True)
        left, right = rx_alive_per_arm(profile)
        silent = [side for side, ok in (("left", left), ("right", right)) if not ok]
        if not silent:
            print(f"  Done — motors responding on both {noun}s (Ethernet).")
        else:
            print(
                f"  WARNING: no motor answered on the {' and '.join(silent)} "
                f"{noun} (Ethernet). Check that it is powered and its CAN "
                "connection is intact."
            )
        return
    lone_arm = [
        side
        for side, name in (("left", profile.left), ("right", profile.right))
        if (Path("/sys/class/net") / name).exists()
    ]
    if not adapter_present and lone_arm and profile is _AXOL_PROFILE:
        # Separate arm adapters with one unplugged (or a one-arm robot).
        run_root(script_command, check=True)
        print(f"  Done — only the {lone_arm[0]} arm's adapter is attached.")
        return
    if not adapter_present:
        # Adapter-less host state: the script still brings up the wheel/chest
        # buses; the RX-wedge probe/re-flap is adapter-specific, so there's
        # nothing to verify.
        run_root(script_command, check=True)
        direct = direct_channels() if profile is _AXOL_PROFILE else ()
        if direct:
            print(f"  Done — arms on {', '.join(direct)}.")
        else:
            print(f"  Done — {profile.label} not attached, its interfaces skipped.")
        return
    run_root(script_command, check=True)
    for attempt in range(3):
        if attempt:
            _recover_hub_pair([profile.left, profile.right])
        left, right = rx_alive_per_arm(profile)
        if left and right:
            print(f"  Done — motors responding on both {noun}s.")
            return
        if left or right:
            # One side answering proves the adapter's RX path is healthy, so
            # more cycling can't help the silent side — that's a device-level
            # problem (power, harness, or the adapter's transceiver channel).
            alive, silent = ("left", "right") if left else ("right", "left")
            print(f"  Done — motors responding on the {alive} {noun}.")
            print(
                f"  WARNING: no motor answered on the {silent} {noun}. Check "
                f"that it is powered and its CAN connection is intact."
            )
            return
        if attempt < 2:
            print("  No motor responses (adapter RX may be wedged) — cycling again...")
    print(
        "  WARNING: no motor responded after bring-up. If the device is powered "
        "on, re-run this command; otherwise this is expected."
    )


def iface_up(channel: str) -> bool:
    """True when the interface exists and is administratively up (IFF_UP)."""
    try:
        flags = int(
            (Path("/sys/class/net") / channel / "flags").read_text().strip(), 16
        )
    except (OSError, ValueError):
        return False
    return bool(flags & 0x1)


def bring_up_interfaces(channels: list[str], *, force_cycle: bool = False) -> None:
    """Serialize and configure arbitrary SocketCAN interfaces."""
    with _global_setup_lock():
        _bring_up_interfaces_locked(channels, force_cycle=force_cycle)


def _bring_up_interfaces_locked(
    channels: list[str], *, force_cycle: bool = False
) -> None:
    """Configure and bring up arbitrary SocketCAN interfaces.

    The non-Axol-hub counterpart of :func:`bring_up_can`, for setups running
    on some other CAN adapter: no startup script or udev naming, just
    per-interface bitrate / txqueuelen / up. Interfaces already up are left
    untouched unless ``force_cycle`` requests paired recovery. A missing one
    raises ``RuntimeError`` naming it so callers can surface which channel to
    fix.
    """
    missing = [ch for ch in channels if not (Path("/sys/class/net") / ch).exists()]
    if missing and set(missing) <= ethernet.bridged_interfaces():
        ethernet.start_bridge()
        missing = [ch for ch in missing if not (Path("/sys/class/net") / ch).exists()]
    if missing:
        raise RuntimeError(f"CAN interface not found: {', '.join(missing)}")
    # Buses bridged over Ethernet are virtual interfaces the bridge owns: no
    # bit rate to set, and the hub drops a stalled bus's frames itself.
    bridged = [ch for ch in channels if ethernet.is_virtual(ch)]
    for channel in bridged:
        if not iface_up(channel):
            run_root(["ip", "link", "set", channel, "up"], check=True)
        print(f"  {channel}: up (bridged over Ethernet).")
    channels = [ch for ch in channels if ch not in bridged]
    if not channels:
        print("  Done.")
        return
    if force_cycle:
        reset_label = "paired CAN recovery" if len(channels) > 1 else "CAN recovery"
        for channel in channels:
            print(f"  {channel}: cycling down for {reset_label}...")
            run_root(["ip", "link", "set", channel, "down"], check=True)

    pending = channels if force_cycle else [ch for ch in channels if not iface_up(ch)]
    for channel in channels:
        if channel not in pending:
            print(f"  {channel}: already up.")
            continue
        print(f"  {channel}: bringing up at {_BITRATE} bit/s (requires sudo)...")
        run_root(
            ["ip", "link", "set", channel, "type", "can", "bitrate", str(_BITRATE)],
            check=True,
        )
        run_root(
            ["ip", "link", "set", channel, "txqueuelen", str(_TXQUEUELEN)],
            check=True,
        )
    # Configure the full reset group before raising any channel. For a dual
    # hub this avoids the half-up transition that can wedge gs_usb RX.
    for channel in pending:
        run_root(["ip", "link", "set", channel, "up"], check=True)
    print("  Done.")


# `tc -s qdisc show dev X` reports the qdisc's pending frames as "<n>p" in its
# backlog line: `backlog 0b 0p requeues 3`.
_BACKLOG_RE = re.compile(r"backlog\s+\S+\s+(\d+)p")


def _iface_present(channel: str) -> bool:
    """True when *channel* exists as a network interface on this host."""
    return (Path("/sys/class/net") / channel).exists()


def tx_backlog(channel: str) -> int | None:
    """Frames queued on *channel* and not yet on the wire (``None`` if unknown).

    A healthy bus drains its queue in microseconds, so anything here at rest
    is a poisoned queue: motor power died (the e-stop), nothing ACKed, and the
    kernel parked up to ``txqueuelen`` position commands that will replay the
    moment the motors come back. Reading it needs no privileges.
    """
    tc = shutil.which("tc") or "/usr/sbin/tc"
    try:
        shown = subprocess.run(
            [tc, "-s", "qdisc", "show", "dev", channel],
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if shown.returncode != 0:
        return None
    matched = _BACKLOG_RE.search(shown.stdout)
    return int(matched.group(1)) if matched else None


# Interfaces the generated bring-up script configures itself, so flapping
# them is one granted command instead of four ungranted ones.
_SCRIPT_MANAGED_CHANNELS = frozenset({_CAN_L, _CAN_R, _CAN_B, _CAN_C, _CAN_H})


def _flap_for_purge(channels: list[str]) -> None:
    """Cycle *channels* to drop what the kernel has queued on them.

    Prefers the installed bring-up script, which is what the realtime core
    runs for the same job (``purge_tx_queue`` in
    ``rust/axol-rt/src/safety.rs``) and what ``axol provision`` grants the
    operator passwordless use of (:mod:`almond_axol.utils.can_purge`). Going
    through :func:`bring_up_interfaces` instead would issue four separate
    privileged ``ip link`` commands — including the ``type can bitrate`` and
    ``txqueuelen`` forms — and a non-root session that cannot run them all
    would stop with the interfaces *down*, which is worse than not starting.

    The script is also the safer flap: it takes the dual-channel adapter's
    two arm channels down and back up together, the only ordering that
    reliably avoids the TX-only wedge (see :func:`rx_alive_per_arm`).

    Anything the script does not manage — a bench adapter, a renamed
    ``can0``, a host that has never run ``can.setup`` — falls back to
    :func:`bring_up_interfaces`, which configures each channel explicitly.
    """
    if (
        CAN_RESET_SCRIPT.exists()
        and set(channels) <= _SCRIPT_MANAGED_CHANNELS
        and set(channels) & {_CAN_L, _CAN_R}
    ):
        # Frames on the arm hub may also be parked inside the adapter, where
        # only a USB reset reaches them; the script then runs the bring-up.
        # Behind an Almond CAN Hub rev 2 the script cycles the arm channels
        # instead (its firmware drops queued frames on close).
        run_root(["bash", str(CAN_RESET_SCRIPT)], check=True)
        return
    if CAN_BRINGUP_SCRIPT.exists() and set(channels) <= (
        _SCRIPT_MANAGED_CHANNELS | set(direct_channels())
    ):
        # The script takes its own locks, so this deliberately does not hold
        # the global setup lock: a caller that did would deadlock it.
        run_root(["bash", str(CAN_BRINGUP_SCRIPT)], check=True)
        return
    # Cycles the whole group, not just the poisoned members: the arm channels
    # are two halves of one dual-channel adapter.
    bring_up_interfaces(channels, force_cycle=True)


def purge_stale_tx(channels: list[str]) -> list[str]:
    """Flap *channels* when stale motion commands are still queued on them.

    The realtime core purges the queue itself the moment it declares the bus
    stalled (``purge_tx_queue`` in ``rust/axol-rt/src/safety.rs``), but only
    when it can escalate and only when it is still alive to notice — an
    operator who kills the session, or a host that loses the whole robot
    PSU, leaves the frames queued with nobody to clear them. This is the
    second line: every bring-up starts from a queue that is known empty.

    Cheap in the normal case — the backlog read is a ``tc`` call per channel
    and a clean queue flaps nothing. Missing interfaces and channels whose
    backlog cannot be read are skipped (a sim or bench setup has neither).

    Returns the channels that had frames queued, empty when there was nothing
    to purge.

    Raises:
        RuntimeError: If a poisoned channel could not be cleared — enabling
            motors into a queue that still holds stale commands is what
            snaps the arm, so the caller must not proceed.
    """
    present = [ch for ch in channels if _iface_present(ch)]
    poisoned = {
        channel: queued
        for channel, queued in ((ch, tx_backlog(ch)) for ch in present)
        if queued
    }
    if not poisoned:
        return []
    print(
        "CAN: stale frames are still queued from a dead bus "
        f"({', '.join(f'{ch}: {n}' for ch, n in sorted(poisoned.items()))}) — "
        "motor power was cut (e-stop?) while commands were in flight. Flapping "
        "the interfaces so they cannot replay on enable."
    )
    _flap_for_purge(present)
    remaining = {
        channel: queued
        for channel, queued in ((ch, tx_backlog(ch)) for ch in poisoned)
        if queued
    }
    if remaining:
        raise RuntimeError(
            "CAN interfaces still hold queued frames after a flap ("
            + ", ".join(f"{ch}: {n}" for ch, n in sorted(remaining.items()))
            + "); refusing to enable motors, which would replay them. Run "
            "`axol can.setup` and check the adapter."
        )
    print("  Done — the queued frames are gone.")
    return sorted(poisoned)


def is_configured() -> bool:
    """True when persistent CAN config has been written by a prior setup.

    Used by the control panel to decide whether connecting needs to run the
    full :func:`ensure_setup` (first time on a machine) or can just bring the
    already-named interfaces up. Refers only to the robot-arm profile because
    it serves the control panel's idle robot connection; interactive
    ``can.setup`` discovers and configures the Mantis profile independently.
    """
    return (
        _AXOL_PROFILE.rules_file.exists()
        and _AXOL_PROFILE.cron_script.exists()
        and _AXOL_PROFILE.hotplug_unit_file.exists()
    )


# ---------------------------------------------------------------------------
# Direct CAN interfaces
# ---------------------------------------------------------------------------
#
# An arm bus may run on a CAN controller the host has itself (the Jetson's
# built-in mttcan controllers, a PCIe/M.2 card) instead of an Axol hub channel.
# Those interfaces keep their kernel names (can0, can1, ...): there is no USB
# serial to pin a udev rename to, and on-board controllers enumerate in a fixed
# order anyway. The names are listed in CAN_DIRECT_LIST, which the bring-up
# script reads, so they come up at boot at the same 1 Mbit/s classic CAN as the
# hub, and the e-stop purge (here and in ``safety.rs``) flaps them through the
# script's existing sudo grant. The robot's settings carry the same names as
# ``robot.left_channel`` / ``robot.right_channel``, which every operation and
# the control panel already follow.

_IFNAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,15}\Z")
_ARPHRD_CAN = "280"
_MODULES_LOAD_FILE = Path("/etc/modules-load.d/axol-can.conf")
_JETSON_RELEASE = Path("/etc/nv_tegra_release")
# The Jetson's on-chip CAN driver. JetPack builds it as a module but does not
# always load it at boot.
_JETSON_CAN_MODULE = "mttcan"
# Advantech MIC-742 / MIC-743 (Jetson Thor): the carrier's CAN transceivers
# start in standby and are switched on through a GPIO expander at 0x74 on the
# c610000.i2c controller. Until then the mttcan ports pass internal loopback
# but never drive the bus. Advantech's procedure, needed after every boot:
# https://github.com/advantech-edge-ai/MIC-AI/issues/10
_ADVANTECH_VERSION_FILE = Path("/opt/version")
_MIC74X_VERSION_RE = re.compile(r"MIC-74[23](?![0-9])")
_MIC74X_I2C_CONTROLLER = Path("/sys/bus/platform/devices/c610000.i2c")
_MIC74X_EXPANDER = "0x74"
_MIC74X_TRANSCEIVER_WRITES = (("0x03", "0x0f"), ("0x07", "0x0f"))
_DIRECT_IFACE_WAIT_S = 2.0
# Every name the hub/adapter profiles own. A direct interface can never take
# one: the purge and RX-recovery paths treat these as hub channels.
_PROFILE_MANAGED_CHANNELS = _SCRIPT_MANAGED_CHANNELS | {
    CAN_MANTIS_LEFT,
    CAN_MANTIS_RIGHT,
}


def _mic74x_i2c_buses() -> list[str]:
    """I2C bus numbers of the MIC-742/743 transceiver expander, else empty."""
    try:
        version = _ADVANTECH_VERSION_FILE.read_text(errors="replace")
    except OSError:
        return []
    if not _MIC74X_VERSION_RE.match(version.strip()):
        return []
    return sorted(
        path.name.removeprefix("i2c-")
        for path in _MIC74X_I2C_CONTROLLER.glob("i2c-*")
        if path.name.removeprefix("i2c-").isdigit()
    )


def _enable_board_can_transceivers() -> None:
    """Switch on the carrier board's CAN transceivers where a board needs it.

    Only the Advantech MIC-742/743 does today. A no-op everywhere else, and
    best-effort: a failed write leaves the ports silent, which the probe then
    reports as nothing answering.
    """
    for bus in _mic74x_i2c_buses():
        for register, value in _MIC74X_TRANSCEIVER_WRITES:
            run_root(
                ["i2cset", "-f", "-y", bus, _MIC74X_EXPANDER, register, value],
                check=False,
            )


def _mic74x_transceiver_script() -> str:
    """Bring-up script lines doing :func:`_enable_board_can_transceivers`."""
    writes = "".join(
        f'        i2cset -f -y "${{BUS##*/i2c-}}" {_MIC74X_EXPANDER} {register} '
        f"{value} || true\n"
        for register, value in _MIC74X_TRANSCEIVER_WRITES
    )
    return (
        "\n# Advantech MIC-742/MIC-743: the carrier's CAN transceivers start in\n"
        "# standby and are switched on through an I2C GPIO expander.\n"
        f"if grep -qsE '^MIC-74[23]' {_ADVANTECH_VERSION_FILE} "
        "&& command -v i2cset >/dev/null; then\n"
        f"    for BUS in {_MIC74X_I2C_CONTROLLER}/i2c-*; do\n"
        '        [ -e "${BUS}" ] || continue\n'
        f"{writes}"
        "    done\n"
        "fi\n"
    )


def direct_channels(list_file: Path | None = None) -> tuple[str, ...]:
    """The direct arm interfaces the bring-up script configures, in file order.

    Lines that are not a valid interface name are ignored, exactly as the
    script ignores them. Empty when the list is missing or unreadable.
    """
    try:
        text = (list_file or CAN_DIRECT_LIST).read_text()
    except OSError:
        return ()
    names = (line.strip() for line in text.splitlines())
    return tuple(dict.fromkeys(name for name in names if _IFNAME_RE.match(name)))


def _is_can_interface(name: str) -> bool:
    try:
        kind = (Path("/sys/class/net") / name / "type").read_text().strip()
    except OSError:
        return False
    return kind == _ARPHRD_CAN


def _driver_module(name: str) -> str | None:
    """Kernel module behind interface *name*, or None when built in."""
    module = Path("/sys/class/net") / name / "device" / "driver" / "module"
    try:
        return module.resolve(strict=True).name
    except OSError:
        return None


def _wait_for_interface(name: str) -> bool:
    deadline = time.monotonic() + _DIRECT_IFACE_WAIT_S
    while time.monotonic() < deadline:
        if _is_can_interface(name):
            return True
        time.sleep(0.1)
    return _is_can_interface(name)


def _validate_direct_channel(name: str) -> str:
    """Check that *name* is a CAN interface that can carry an arm directly.

    On a Jetson whose CAN driver is not loaded yet, loads it first.

    Raises:
        ValueError: With an operator-facing reason when it cannot.
    """
    name = name.strip()
    if not _IFNAME_RE.match(name):
        raise ValueError(f"{name!r} is not a valid network interface name.")
    if name in _PROFILE_MANAGED_CHANNELS:
        raise ValueError(
            f"{name} is an Axol hub interface. To use the Axol hub, run "
            "`axol can.setup` without --left or --right."
        )
    if not _is_can_interface(name) and _JETSON_RELEASE.exists():
        run_root(["modprobe", _JETSON_CAN_MODULE], check=False)
        _wait_for_interface(name)
    if not _is_can_interface(name):
        found = sorted(
            path.name
            for path in Path("/sys/class/net").glob("*")
            if _is_can_interface(path.name)
            and path.name not in _PROFILE_MANAGED_CHANNELS
        )
        hint = (
            f"CAN interfaces on this computer: {', '.join(found)}."
            if found
            else (
                "This computer has no other CAN interface. Check that the CAN "
                "controller is enabled."
            )
        )
        raise ValueError(f"CAN interface {name} not found. {hint}")
    identity = _interface_usb_device_identity(Path("/sys/class/net") / name)
    if identity is not None and identity[1] in {
        serial for serial in _configured_profile_usb_serials().values() if serial
    }:
        raise ValueError(
            f"{name} belongs to the Axol or Mantis hub. To use the hub, run "
            "`axol can.setup` without --left or --right."
        )
    if _hub_model_of_interface(name) is CAN_HUB_REV2:
        raise ValueError(
            f"{name} is a channel of the {CAN_HUB_REV2.label}. To use the hub, "
            "run `axol can.setup` without --left or --right."
        )
    return name


def _write_modules_load(channels: tuple[str, ...]) -> None:
    """Load the driver modules of the direct interfaces at every boot.

    Covers the direct arm interfaces in *channels* and Jelly's built-in ports
    (:func:`configured_direct_jelly`).

    JetPack builds ``mttcan`` as a module and does not always load it, so the
    @reboot bring-up would find no interface. Built-in drivers need nothing.
    """
    jelly = (
        _iface_of_direct_port(port) for port, _ in configured_direct_jelly().values()
    )
    channels = tuple(channels) + tuple(name for name in jelly if name)
    modules = sorted({m for m in map(_driver_module, channels) if m})
    if not modules:
        if _MODULES_LOAD_FILE.exists():
            run_root(["rm", "-f", str(_MODULES_LOAD_FILE)], check=True)
        return
    content = (
        "# Written by `axol can.setup` for the arms and Jelly on this computer's\n"
        "# own CAN interfaces.\n" + "".join(f"{m}\n" for m in modules)
    )
    try:
        if _MODULES_LOAD_FILE.read_text() == content:
            return
    except OSError:
        pass
    _publish_privileged_text(_MODULES_LOAD_FILE, content)


def _bringup_script_reads_direct_list() -> bool:
    try:
        return str(CAN_DIRECT_LIST) in CAN_BRINGUP_SCRIPT.read_text()
    except OSError:
        return False


def remember_direct_channels(channels: list[str] | tuple[str, ...]) -> bool:
    """Persist *channels* as the host's direct arm interfaces.

    Writes CAN_DIRECT_LIST, (re)writes the bring-up script when it predates
    the list, and registers it at boot. A no-op when nothing changed, so the
    robot link can call it on every connect. Returns whether anything was
    written. Needs root (or sudo).
    """
    with _global_setup_lock():
        return _remember_direct_channels_locked(tuple(channels))


def _remember_direct_channels_locked(channels: tuple[str, ...]) -> bool:
    for name in channels:
        if not _IFNAME_RE.match(name) or name in _PROFILE_MANAGED_CHANNELS:
            raise ValueError(f"{name!r} cannot be a direct CAN interface")
    channels = tuple(dict.fromkeys(channels))
    unchanged = (
        direct_channels() == channels
        and (CAN_DIRECT_LIST.exists() or not channels)
        and _bringup_script_reads_direct_list()
        and _CRON_SCRIPT.exists()
    )
    if unchanged:
        return False
    print(f"Writing direct CAN interfaces to {CAN_DIRECT_LIST} (requires sudo)...")
    _publish_privileged_text(
        CAN_DIRECT_LIST,
        "# Written by `axol can.setup`. Direct CAN interfaces for the arms,\n"
        "# one per line. The bring-up script configures each at boot.\n"
        + "".join(f"{name}\n" for name in channels),
    )
    _write_modules_load(channels)
    if not _bringup_script_reads_direct_list():
        _write_cron_script()
    _register_cron()
    return True


def configure_direct(
    left: str | None, right: str | None
) -> tuple[str | None, str | None]:
    """Set the arms up on direct CAN interfaces (``can.setup --left/--right``).

    Validates both names, persists them for boot (:func:`remember_direct_channels`),
    flaps them to a known-empty 1 Mbit/s state, and saves them as the robot's
    channels in the shared settings. An omitted side turns that arm off.

    Raises:
        ValueError: An interface is missing, invalid or owned by a hub.
    """
    left, right = require_distinct_axol_channels((left, right))
    if left is None and right is None:
        raise ValueError("Pass --left, --right or both.")
    with _global_setup_lock():
        left = _validate_direct_channel(left) if left else None
        right = _validate_direct_channel(right) if right else None
        channels = tuple(name for name in (left, right) if name)
        for name in channels:
            if _interface_usb_device_identity(Path("/sys/class/net") / name):
                print(
                    f"  WARNING: {name} is a USB adapter. Its name can change "
                    "when adapters are plugged in a different order. Check "
                    "the arm mapping after every reboot."
                )
        _remember_direct_channels_locked(channels)
        bring_up_interfaces(list(channels), force_cycle=True)
    _save_arm_channels(left, right)
    return left, right


def _save_arm_channels(left: str | None, right: str | None) -> None:
    """Store the arm map in the shared settings (``null`` turns an arm off)."""
    from ...serve.settings import SettingsStore

    SettingsStore(strict=True).update(
        values={
            "robot.left_channel": left or "null",
            "robot.right_channel": right or "null",
        }
    )


def _run_direct(left: str | None, right: str | None) -> None:
    """``can.setup --left/--right``: configure the direct interfaces and report."""
    try:
        left, right = configure_direct(left, right)
    except ValueError as exc:
        _die(str(exc))
    print()
    print("Checking for the arms...")
    for side, name in (("Left", left), ("Right", right)):
        if name is None:
            continue
        if _probe_axol_shoulder(name):
            print(f"  {side} arm answers on {name}.")
        else:
            print(
                f"  WARNING: no motor answered on {name}. Check that the {side.lower()} "
                "arm is powered and wired to this interface."
            )
    print()
    print("Setup complete.")
    print(f"  Left arm : {left or 'off'}")
    print(f"  Right arm: {right or 'off'}")
    print(f"  Startup  : {_CRON_SCRIPT} (runs at @reboot via root crontab)")
    print("  The arm map is saved in the robot's settings.")


# Auto-detection: plain ``can.setup`` with no hub arm probes the host's other
# CAN interfaces for an arm's shoulder motor. Both arms answer with the same
# motor IDs, so the side comes from the interface number, the way the hub's
# channel 0 is the left arm and channel 1 the right: of two arm interfaces the
# lower-numbered is left; a lone arm is left on an even number (can0) and
# right on an odd one (can1).

_IFNAME_NUMBER_RE = re.compile(r"(.*?)(\d+)\Z")


def _interface_sort_key(name: str) -> tuple[str, int]:
    match = _IFNAME_NUMBER_RE.match(name)
    return (match.group(1), int(match.group(2))) if match else (name, -1)


def _can_bitrate(name: str) -> int | None:
    """Configured bitrate of CAN interface *name*, or None when it has none."""
    result = subprocess.run(
        ["ip", "-details", "-json", "link", "show", name],
        capture_output=True,
        text=True,
    )
    try:
        info = json.loads(result.stdout)[0]["linkinfo"]["info_data"]
        return int(info["bittiming"]["bitrate"])
    except (ValueError, LookupError, TypeError):
        return None


def _direct_arm_candidates(exclude_serials: set[str]) -> list[str]:
    """CAN interfaces that could carry an arm: not a hub or Jelly adapter."""
    _enable_board_can_transceivers()
    if (
        _JETSON_RELEASE.exists()
        and not Path("/sys/module", _JETSON_CAN_MODULE).exists()
    ):
        run_root(["modprobe", _JETSON_CAN_MODULE], check=False)
        deadline = time.monotonic() + _DIRECT_IFACE_WAIT_S
        while time.monotonic() < deadline and not any(
            _is_can_interface(path.name) for path in Path("/sys/class/net").glob("*")
        ):
            time.sleep(0.1)
    # A rev 2 Jelly port key excludes the USB device it belongs to.
    exclude_serials = {_usb_serial_of_key(key) for key in exclude_serials} | {
        serial for serial in _configured_profile_usb_serials().values() if serial
    }
    candidates = []
    for path in Path("/sys/class/net").glob("*"):
        if path.name in _PROFILE_MANAGED_CHANNELS or not _IFNAME_RE.match(path.name):
            continue
        if not _is_can_interface(path.name) or ethernet.is_virtual(path.name):
            # A virtual CAN interface (a bus bridged over Ethernet, a test
            # vcan) has no controller to configure or probe.
            continue
        if _hub_model_of_interface(path.name) is CAN_HUB_REV2:
            # Its channels are hub buses, one of them the head bus, which is
            # never brought up or probed.
            continue
        identity = _interface_usb_device_identity(path)
        if identity is not None and identity[1] in exclude_serials:
            continue
        candidates.append(path.name)
    return sorted(candidates, key=_interface_sort_key)


# What a direct interface turned out to carry: an arm, or part of Jelly.
DirectBusIdentity = Literal["arm", "wheels", "chest", "shared"]
_DIRECT_FOUND_LABELS: dict[str, str] = {
    "arm": "arm found",
    "wheels": "Jelly wheels found",
    "chest": "Jelly lift found",
    "shared": "Jelly wheels and lift found",
}


def _identify_direct_bus(
    name: str, *, arm: bool = True, jelly: bool = False
) -> DirectBusIdentity | None:
    """Probe *name* for an arm and/or Jelly, leaving a silent one as it was.

    The arm is asked first: an interface carrying an arm is never also probed
    for Jelly. An interface already up at another bitrate belongs to something
    else and is not touched; one that was down and stays silent is taken down
    again.
    """
    was_up = iface_up(name)
    if was_up:
        if _can_bitrate(name) != _BITRATE:
            print(f"  {name}: in use at another bitrate, skipped.")
            return None
    else:
        try:
            bring_up_interfaces([name])
        except (RuntimeError, subprocess.CalledProcessError):
            print(f"  {name}: could not be brought up, skipped.")
            return None
    found: DirectBusIdentity | None = None
    if arm and _probe_axol_shoulder(name):
        found = "arm"
    elif jelly:
        found = _probe_jelly_bus(name)
    if found is not None:
        print(f"  {name}: {_DIRECT_FOUND_LABELS[found]}.")
        return found
    print(f"  {name}: {'nothing answered' if jelly else 'no arm'}.")
    if not was_up:
        run_root(["ip", "link", "set", name, "down"], check=False)
    return None


def _direct_interface_has_arm(name: str) -> bool:
    """Probe *name* for an arm only (see :func:`_identify_direct_bus`)."""
    return _identify_direct_bus(name) == "arm"


def _assign_arm_sides(found: list[str]) -> tuple[str | None, str | None]:
    """(left, right) for the arm interfaces in *found*, sorted by number."""
    if len(found) == 2:
        return found[0], found[1]
    if len(found) == 1:
        match = _IFNAME_NUMBER_RE.match(found[0])
        if match and int(match.group(2)) % 2:
            return None, found[0]
        return found[0], None
    return None, None


def _find_direct_buses(
    exclude_serials: set[str], *, arms: bool, jelly: bool
) -> tuple[tuple[str | None, str | None], list[tuple[str, SingleBusIdentity]]]:
    """Probe the host's CAN interfaces for the arms and for Jelly.

    ``arms`` asks every candidate for an arm; ``jelly`` asks the computer's
    own (non-USB) CAN ports for Jelly's wheels and lift, including ports a
    previous run already named for Jelly. USB adapters are not probed for
    Jelly here: :func:`_find_single_serials` identifies those by serial.

    Returns the arms' ``(left, right)`` and every ``(interface, identity)``
    on which part of Jelly answered.
    """
    if not (arms or jelly):
        return (None, None), []
    candidates = _direct_arm_candidates(exclude_serials)
    if jelly:
        candidates += [n for n in (_CAN_B, _CAN_C) if _direct_port(n) is not None]
    plan = []
    for name in candidates:
        built_in = _direct_port(name) is not None
        probe_arm = arms and name not in (_CAN_B, _CAN_C)
        probe_jelly = jelly and built_in
        if probe_arm or probe_jelly:
            plan.append((name, probe_arm, probe_jelly))
    if not plan:
        return (None, None), []
    what = "arms and Jelly" if arms and jelly else "arms" if arms else "Jelly"
    print(f"Looking for {what} on the computer's CAN interfaces...")
    arm_found: list[str] = []
    jelly_found: list[tuple[str, SingleBusIdentity]] = []
    for name, probe_arm, probe_jelly in plan:
        found = _identify_direct_bus(name, arm=probe_arm, jelly=probe_jelly)
        if found == "arm":
            arm_found.append(name)
        elif found is not None:
            jelly_found.append((name, found))
    if len(arm_found) > 2:
        _die(
            f"Arms answered on {len(arm_found)} CAN interfaces "
            f"({', '.join(arm_found)}). Choose two with --left and --right."
        )
    return _assign_arm_sides(arm_found), jelly_found


def _forget_direct_arms() -> None:
    """Point the arms back at the hub when they used direct interfaces."""
    if not direct_channels():
        return
    print("Arms found on the Axol hub. Removing the direct CAN interfaces...")
    _remember_direct_channels_locked(())
    _save_arm_channels(_CAN_L, _CAN_R)


# ---------------------------------------------------------------------------
# Jelly on the computer's own CAN interfaces
# ---------------------------------------------------------------------------
#
# Jelly's wheel bus, and the lift's chest bus, may also run on a CAN port built
# into the computer, such as a Jetson's mttcan controllers. Unlike a direct
# arm, which keeps its kernel name, such a port is renamed to can_alm_axol_b /
# can_alm_axol_c by a udev rule that matches the controller device. Every Jelly
# consumer (teleop, the control panel, the lift and safety commands, the
# bring-up script and the e-stop purge grant) then finds it under the same
# name as a USB wheel adapter, and Jelly counts as attached only when the port
# carrying it was found. The rules live in a file of their own so the hub and
# adapter rule writers, which rewrite 90-can.rules whole, never drop them.

_DIRECT_RULES_FILE = Path("/etc/udev/rules.d/90-can-direct.rules")
_DEVICE_NAME_RE = re.compile(r"[A-Za-z0-9_.:@+-]{1,64}\Z")
_SYSFS_NUMBER_RE = re.compile(r"(0x)?[0-9a-fA-F]{1,8}\Z")
_DIRECT_JELLY_LABELS = {_CAN_B: "Jelly wheel bus", _CAN_C: "Jelly lift bus"}
_DIRECT_RULE_RE = re.compile(
    r"^# Jelly (?:wheel|lift) bus on the computer's CAN interface "
    r"([A-Za-z0-9_.-]{1,15})\n"
    r'SUBSYSTEM=="net", ACTION=="add", KERNELS=="([^"\n]+)", '
    r'ATTR\{dev_id\}=="([^"\n]+)", ATTR\{dev_port\}=="([^"\n]+)", '
    r'NAME="([^"\n]+)"$',
    re.MULTILINE,
)


class DirectPort(NamedTuple):
    """One CAN port of a controller built into the computer (not USB).

    ``device`` is the controller's kernel device name (``c310000.mttcan``);
    ``dev_id`` / ``dev_port`` tell the ports of a multi-port controller apart.
    """

    device: str
    dev_id: str
    dev_port: str


def _direct_port(name: str) -> DirectPort | None:
    """The built-in controller port behind CAN interface *name*, if it is one."""
    path = Path("/sys/class/net") / name
    if not _is_can_interface(name) or _interface_usb_device_identity(path):
        return None
    try:
        device = (path / "device").resolve(strict=True).name
        dev_id = (path / "dev_id").read_text().strip()
        dev_port = (path / "dev_port").read_text().strip()
    except OSError:
        return None
    if not (
        _DEVICE_NAME_RE.match(device)
        and _SYSFS_NUMBER_RE.match(dev_id)
        and _SYSFS_NUMBER_RE.match(dev_port)
    ):
        return None
    return DirectPort(device, dev_id, dev_port)


def _iface_of_direct_port(port: DirectPort) -> str | None:
    """The current interface name of built-in *port*, or None when absent."""
    for path in sorted(Path("/sys/class/net").glob("*")):
        if _direct_port(path.name) == port:
            return path.name
    return None


def configured_direct_jelly(
    rules_file: Path | None = None,
) -> dict[str, tuple[DirectPort, str]]:
    """Jelly's built-in ports from a previous setup.

    Maps ``can_alm_axol_b`` / ``can_alm_axol_c`` to ``(port, kernel name)``,
    where the kernel name is what the port was called before setup renamed
    it. Hand-edited or malformed rules are ignored.
    """
    try:
        text = (rules_file or _DIRECT_RULES_FILE).read_text()
    except OSError:
        return {}
    found: dict[str, tuple[DirectPort, str]] = {}
    for match in _DIRECT_RULE_RE.finditer(text):
        kernel, device, dev_id, dev_port, name = match.groups()
        if (
            name in _DIRECT_JELLY_LABELS
            and _IFNAME_RE.match(kernel)
            and _DEVICE_NAME_RE.match(device)
            and _SYSFS_NUMBER_RE.match(dev_id)
            and _SYSFS_NUMBER_RE.match(dev_port)
        ):
            found[name] = (DirectPort(device, dev_id, dev_port), kernel)
    return found


def _direct_jelly_rules(assigned: dict[str, tuple[DirectPort, str]]) -> str:
    """udev rules text renaming Jelly's built-in ports (empty for none)."""
    blocks = [
        f"# {_DIRECT_JELLY_LABELS[name]} on the computer's CAN interface {kernel}\n"
        f'SUBSYSTEM=="net", ACTION=="add", KERNELS=="{port.device}", '
        f'ATTR{{dev_id}}=="{port.dev_id}", ATTR{{dev_port}}=="{port.dev_port}", '
        f'NAME="{name}"\n'
        for name in (_CAN_B, _CAN_C)
        if name in assigned
        for port, kernel in (assigned[name],)
    ]
    if not blocks:
        return ""
    return (
        "# Written by `axol can.setup`. Gives Jelly's CAN ports on this computer\n"
        "# the same names as Jelly's USB CAN adapters.\n" + "".join(blocks)
    )


def _assign_direct_jelly(
    found: list[tuple[str, SingleBusIdentity]],
    roles: SingleBusRoles,
    verified: set[str],
) -> tuple[dict[str, tuple[DirectPort, str]], SingleBusRoles]:
    """Decide which built-in ports carry Jelly, next to the USB adapters.

    A USB adapter that answered keeps its role. A built-in port that answered
    replaces a USB adapter that was only kept from an earlier setup (silent
    or unplugged). A previously configured built-in port that stays silent
    keeps its role, unless another bus took it. Returns the built-in
    assignment and the USB roles left over.
    """
    wheels_serial, chest_serial, lift_on_wheel_bus = roles
    configured = configured_direct_jelly()
    kernel_by_port = {port: kernel for port, kernel in configured.values()}
    assigned: dict[str, tuple[DirectPort, str]] = {}
    taken: set[DirectPort] = set()
    for role, name, identities in (
        ("wheels", _CAN_B, {"wheels", "shared"}),
        ("chest", _CAN_C, {"chest"}),
    ):
        matches = [
            (iface, identity, port)
            for iface, identity in found
            if identity in identities
            for port in (_direct_port(iface),)
            if port is not None
        ]
        if not matches:
            continue
        label = _DIRECT_JELLY_LABELS[name]
        # Prefer the port that already has this role, then interface order.
        matches.sort(key=lambda m: (m[2] != configured.get(name, (None,))[0],))
        iface, identity, port = matches[0]
        for other, _identity, _port in matches[1:]:
            print(f"  {other}: also answered as the {label}. Skipping it.")
        kernel = kernel_by_port.get(port, iface)
        if role in verified:
            print(
                f"  {kernel}: the {label} also answered on a USB CAN adapter. "
                "Using the USB adapter."
            )
            continue
        if role == "wheels" and wheels_serial:
            print(
                f"  Replacing USB adapter {wheels_serial} with {kernel} for the {label}."
            )
            wheels_serial = None
        if role == "chest" and chest_serial:
            print(
                f"  Replacing USB adapter {chest_serial} with {kernel} for the {label}."
            )
            chest_serial = None
        assigned[name] = (port, kernel)
        taken.add(port)
        if role == "wheels":
            lift_on_wheel_bus = identity == "shared"
    if lift_on_wheel_bus and _CAN_B in assigned:
        if chest_serial and "chest" not in verified:
            print(
                "  The lift answered on the wheel bus. Dropping USB adapter "
                f"{chest_serial} as the lift bus."
            )
            chest_serial = None
        if _CAN_C in assigned:
            print(
                "  WARNING: a second Jelly lift controller answered on "
                f"{assigned[_CAN_C][1]}. The lift uses {_CAN_C} over the wheel bus."
            )

    # Keep earlier built-in assignments that nothing contradicted.
    for name, (port, kernel) in configured.items():
        if name in assigned or port in taken:
            continue
        label = _DIRECT_JELLY_LABELS[name]
        if name == _CAN_B and wheels_serial:
            continue
        if name == _CAN_C and (chest_serial or lift_on_wheel_bus):
            continue
        if _iface_of_direct_port(port) is None:
            print(f"  {label}: {kernel} is not present. Keeping its setup.")
        else:
            print(f"  {label}: nothing answered on {kernel}. Keeping its setup.")
        assigned[name] = (port, kernel)
        taken.add(port)
    return assigned, SingleBusRoles(wheels_serial, chest_serial, lift_on_wheel_bus)


def _release_direct_jelly(keep: dict[str, tuple[DirectPort, str]]) -> None:
    """Give built-in ports that lose a Jelly name their kernel name back.

    Runs before any USB adapter is renamed, so a Jelly name a built-in port
    held is free for the adapter that takes it over. The kernel name may be
    taken already: a USB adapter plugged in while the port held the Jelly name
    gets the port's old kernel name. The port then takes the first free
    ``canN`` until the next boot, when the kernel names everything afresh.
    """
    for name, (port, kernel) in configured_direct_jelly().items():
        if keep.get(name, (None,))[0] == port or _iface_of_direct_port(port) != name:
            continue
        free = _free_can_name(kernel)
        if free is None:
            print(f"  WARNING: {name} keeps its name until the next reboot.")
            continue
        print(f"  {name} -> {free} (no longer used for Jelly)")
        run_root(["ip", "link", "set", name, "down"], check=True)
        run_root(["ip", "link", "set", name, "name", free], check=True)


def _free_can_name(preferred: str) -> str | None:
    """*preferred* when no interface has it, else the first free ``canN``."""
    for candidate in (preferred, *(f"can{n}" for n in range(64))):
        if not _interface_name_taken(candidate):
            return candidate
    return None


def _interface_name_taken(name: str) -> bool:
    """Whether a network interface called *name* already exists."""
    return (Path("/sys/class/net") / name).exists()


def _apply_direct_jelly(assigned: dict[str, tuple[DirectPort, str]]) -> None:
    """Persist Jelly's built-in ports, rename them and bring them up."""
    content = _direct_jelly_rules(assigned)
    try:
        current: str | None = _DIRECT_RULES_FILE.read_text()
    except OSError:
        current = None
    if content != (current or ""):
        if content:
            print(f"Writing udev rules to {_DIRECT_RULES_FILE} (requires sudo)...")
            _publish_privileged_text(_DIRECT_RULES_FILE, content)
        else:
            run_root(["rm", "-f", str(_DIRECT_RULES_FILE)], check=True)
        run_root(["udevadm", "control", "--reload-rules"], check=True)
    if not assigned:
        if current:
            _write_modules_load(direct_channels())
        return
    print("Naming Jelly's CAN interfaces on this computer (requires sudo)...")
    for name, (port, _kernel) in assigned.items():
        iface = _iface_of_direct_port(port)
        if iface is None or iface == name:
            continue
        if _interface_name_taken(name):
            _die(
                f"Cannot rename {iface} to {name}: another interface has that "
                "name. Unplug the other Jelly CAN adapter, then run "
                "`axol can.setup` again."
            )
        print(f"  {iface} -> {name}")
        run_root(["ip", "link", "set", iface, "down"], check=True)
        run_root(["ip", "link", "set", iface, "name", name], check=True)
    _write_modules_load(direct_channels())
    if not _CRON_SCRIPT.exists():
        _write_cron_script()
    _register_cron()
    present = [
        name for name in (_CAN_B, _CAN_C) if name in assigned and _iface_present(name)
    ]
    if present:
        bring_up_interfaces(present, force_cycle=True)


def _apply_setup(
    hub_serial: str | None,
    wheels_serial: str | None,
    chest_serial: str | None,
    *,
    arms: ArmAdapters | None = None,
) -> None:
    """Write the persistent config for the given adapters and bring them up.

    ``arms`` are the separate arm adapters; None keeps the saved ones. Each
    step is idempotent, so this is safe to re-run on a partially-configured
    machine.
    """
    arms = _resolved_arm_adapters(arms, hub_serial, wheels_serial, chest_serial)
    _validate_adapter_assignments(hub_serial, wheels_serial, chest_serial, arms)
    _write_udev_rules(hub_serial, wheels_serial, chest_serial, arms=arms)
    _write_cron_script()
    _write_reset_script()
    _write_hotplug_unit()
    _reload_udev()
    _rename_interfaces(hub_serial, wheels_serial, chest_serial, arms=arms)
    _register_cron()
    _setup_rp1_usb_quirk()
    bring_up_can()


def _apply_or_clear(
    hub_serial: str | None,
    wheels_serial: str | None,
    chest_serial: str | None,
    **arms: ArmAdapters,
) -> None:
    """:func:`_apply_setup`, or with no role left, drop the saved ones.

    Clearing renames too: an adapter must not keep an arm's name once its side
    is unknown.
    """
    if hub_serial or wheels_serial or chest_serial:
        _apply_setup(hub_serial, wheels_serial, chest_serial, **arms)
        return
    _write_udev_rules(None, None, None, **arms)
    _reload_udev()
    _rename_interfaces(None, None, None, **arms)


def _configure_mantis(serial: str) -> None:
    """Write the Mantis rig's persistent config and bring its buses up.

    Same dual-channel board as the arm hub: channel 0 -> left gripper,
    channel 1 -> right. No wheel/chest/RP1 handling on the rig profile.
    A lone gripper motor on ID 0x01 or 0x07 is moved to 0x08 first (see
    :func:`_normalize_mantis_gripper_ids`).
    """
    _remove_pre_mantis_config()
    _write_udev_rules(serial, profile=_MANTIS_PROFILE)
    _write_cron_script(_MANTIS_PROFILE)
    _write_hotplug_unit(_MANTIS_PROFILE)
    _reload_udev()
    _rename_interfaces(serial, profile=_MANTIS_PROFILE)
    _normalize_mantis_gripper_ids(_MANTIS_PROFILE)
    _register_cron(_MANTIS_PROFILE)
    bring_up_can(_MANTIS_PROFILE)


def ensure_setup(
    *,
    hub_serial: str | None = None,
    wheels_serial: str | None = None,
    chest_serial: str | None = None,
) -> None:
    """Run the full CAN configuration non-interactively (for the control panel).

    Mirrors :func:`run` but never prompts: the hub is resolved by
    attachment-aware detection (:func:`_resolve_hub_serial`) and the
    single-channel wheel/chest adapters by probing their buses
    (:func:`_find_single_serials`), so a replacement adapter — a new hub, a
    new Jelly/chest CANable, or a different Axol plugged into this host — is
    re-pinned on the next connect without the interactive flow. Only an
    adapter whose bus doesn't answer (devices unpowered, unrelated hardware)
    is left to the interactive ``axol can.setup``. This helper configures the
    robot-arm profile only; the interactive ``can.setup`` flow discovers both
    Axol and Mantis hubs.
    """
    with _global_setup_lock():
        _ensure_setup_locked(
            hub_serial=hub_serial,
            wheels_serial=wheels_serial,
            chest_serial=chest_serial,
        )


def _ensure_setup_locked(
    *,
    hub_serial: str | None,
    wheels_serial: str | None,
    chest_serial: str | None,
) -> None:
    """Implementation of :func:`ensure_setup` with the global lock held."""
    bridged = ethernet.bridged_interfaces()
    arms_bridged = {_CAN_L, _CAN_R} <= bridged
    if bridged:
        if not ethernet.start_bridge():
            raise RuntimeError(
                "The Ethernet bridge to the CAN hub did not come up. Check the "
                f"hub's power and cable, and `journalctl -u {ethernet.UNIT}`."
            )
        if arms_bridged and (
            {_CAN_B, _CAN_C} & bridged or not _attached_supported_usb_devices()
        ):
            # Everything this robot uses comes over Ethernet.
            return
    driver.ensure_driver()
    configured_usb = _attached_configured_hub_serials().get("axol")
    if configured_usb is not None and not arms_bridged:
        _wait_for_dual_channel_serial(configured_usb)
    if not arms_bridged:
        hub_serial = hub_serial or _resolve_hub_serial()
    else:
        # USB adapters may still carry the Jelly buses the bridge does not.
        hub_serial = None
    arms_found: list[str] = []
    if wheels_serial is None and chest_serial is None:
        wheels_serial, chest_serial, _lift_on_wheel_bus = _find_single_serials(
            hub_serial,
            _configured_serial(_MANTIS_PROFILE),
            interactive=False,
            arms_found=arms_found,
        )
    else:
        wheels_serial = wheels_serial or _configured_named_serial(_CAN_B)
        chest_serial = chest_serial or _configured_named_serial(_CAN_C)
    arms: ArmAdapters | None = None
    if arms_bridged:
        arms = ArmAdapters()
    elif _cables_moved(arms_found, wheels_serial, chest_serial) and not _hub_attached(
        hub_serial
    ):
        # Save what each bus proved to be and forget the sides, so nothing
        # connects to the wrong device before the arms are identified again.
        _apply_or_clear(None, wheels_serial, chest_serial, arms=ArmAdapters())
        raise RuntimeError(_ARMS_UNIDENTIFIED)
    elif arms_found and not _hub_attached(hub_serial):
        # A saved hub that is no longer plugged in gives way to live arms.
        hub_serial = None
        arms = _configured_arm_adapters()
        if not _arms_are_known(arms_found, arms):
            raise RuntimeError(_ARMS_UNIDENTIFIED)
    if not (
        hub_serial
        or wheels_serial
        or chest_serial
        or (arms or _configured_arm_adapters()).serials
    ):
        if arms_bridged:
            return
        raise RuntimeError("Robot not detected")
    _apply_setup(hub_serial, wheels_serial, chest_serial, arms=arms)
    identity = hub_serial or _arm_identity(arms or _configured_arm_adapters())
    if identity:
        _pull_factory_calibration(identity)


def ensure_mantis_setup() -> None:
    """Configure a detected Mantis hub non-interactively for the web panel.

    Every attached dual-channel hub is probed, including a serial previously
    pinned as Axol. Exactly one Mantis response must be found; silent or
    ambiguous adapters are left for interactive :func:`run` instead of being
    guessed. This is the Mantis counterpart to :func:`ensure_setup` used by
    the idle diagnostics link.
    """
    with _global_setup_lock():
        _ensure_mantis_setup_locked()


def _ensure_mantis_setup_locked() -> None:
    """Implementation of :func:`ensure_mantis_setup` with the global lock held."""
    installed = driver.ensure_driver()
    configured_usb = _attached_configured_hub_serials().get("mantis")
    if configured_usb is not None:
        _wait_for_dual_channel_serial(configured_usb)
    elif installed:
        # First-time setup has no persisted serial to poll deterministically.
        time.sleep(2.0)

    configured_mantis = _configured_serial(_MANTIS_PROFILE)
    configured_axol = _configured_serial(_AXOL_PROFILE)
    configured_wheels = _configured_named_serial(_CAN_B)
    configured_chest = _configured_named_serial(_CAN_C)
    matches = [
        candidate
        for candidate in _detect_serials()
        if _identify_dual_adapter(candidate) == "mantis"
    ]
    if len(matches) != 1:
        if not matches:
            raise RuntimeError(
                "Mantis not detected — power the grippers and triggers, "
                "then run `axol can.setup`"
            )
        raise RuntimeError(
            "Multiple Mantis hubs detected — run `axol can.setup` to assign them"
        )
    serial = configured_mantis if configured_mantis in matches else matches[0]

    if serial in {configured_axol, configured_wheels, configured_chest}:
        # A live trigger response proved that any Axol role pinned to this
        # serial is stale. Clear every such match before writing the Mantis
        # profile; otherwise a former single-bus rule (which matches by serial
        # alone) could try to rename both Mantis channels to one Axol name.
        _write_udev_rules(
            None if serial == configured_axol else configured_axol,
            None if serial == configured_wheels else configured_wheels,
            None if serial == configured_chest else configured_chest,
        )
    _configure_mantis(serial)


def _headless_topology_snapshot() -> tuple[
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str, str, tuple[tuple[str, int, str | None], ...]], ...],
]:
    """Exact supported-USB/netdev topology used to authorize rule publication."""
    usb_devices = _attached_supported_usb_devices()
    adapters = _scan_adapters()
    topology: list[tuple[str, str, str, tuple[tuple[str, int, str | None], ...]]] = []
    for serial, adapter in sorted(adapters.items()):
        physical = adapter.get("physical_identities", [])
        normalized = tuple(
            sorted(
                (
                    record
                    for record in physical
                    if isinstance(record, tuple)
                    and len(record) == 3
                    and isinstance(record[0], str)
                    and isinstance(record[1], int)
                    and (isinstance(record[2], str) or record[2] is None)
                ),
                key=lambda record: (record[1], record[0], record[2] or ""),
            )
        )
        topology.append(
            (
                serial,
                str(adapter.get("vid", "")),
                str(adapter.get("pid", "")),
                normalized,
            )
        )
    return usb_devices, tuple(topology)


def _resolve_headless_hub_roles(
    observed: dict[str, DualHubIdentity | None],
    *,
    attached_serials: set[str],
    configured_axol: str | None,
    configured_mantis: str | None,
) -> tuple[str | None, str | None]:
    """Conservatively resolve roles without prompts or first-match guessing."""
    if any(identity == "conflict" for identity in observed.values()):
        raise RuntimeError(
            "A CAN hub reported both Axol and Mantis identity signals; no roles "
            "were written. Disconnect mixed hardware behind that hub and retry."
        )
    if (
        configured_axol is not None
        and configured_mantis is not None
        and configured_axol == configured_mantis
    ):
        role = observed.get(configured_axol)
        if role not in {"axol", "mantis"}:
            raise RuntimeError(
                "The persisted Axol and Mantis profiles conflict; run "
                "`axol can.setup` interactively to resolve them"
            )

    configured = {"axol": configured_axol, "mantis": configured_mantis}
    selected: dict[str, str | None] = {"axol": None, "mantis": None}
    for role in ("axol", "mantis"):
        matches = sorted(serial for serial, found in observed.items() if found == role)
        previous = configured[role]
        opposite = "mantis" if role == "axol" else "axol"
        previous_observed = observed.get(previous) if previous is not None else None

        if (
            previous is not None
            and previous in attached_serials
            and previous_observed != opposite
        ):
            # An attached explicit assignment owns its role while silent. A
            # second same-role responder must not silently replace it; only a
            # positive opposite identity can invalidate the old assignment.
            selected[role] = previous
        elif previous in matches:
            selected[role] = previous
        elif len(matches) == 1:
            selected[role] = matches[0]
        elif previous is not None and previous not in attached_serials:
            # Preserve an unplugged explicit assignment when there is no
            # unique positive replacement.
            selected[role] = previous
        # Multiple fresh devices reporting one role are deliberately left
        # unresolved. Their serial ordering is not product identity.

    if selected["axol"] is not None and selected["axol"] == selected["mantis"]:
        detected = observed.get(selected["axol"])
        if detected == "axol":
            selected["mantis"] = None
        elif detected == "mantis":
            selected["axol"] = None
        else:
            raise RuntimeError(
                "The persisted Axol and Mantis profiles conflict; run "
                "`axol can.setup` interactively to resolve them"
            )
    return selected["axol"], selected["mantis"]


# Which probe results claim each single-channel bus role. The shared
# wheel+lift bus takes the wheel role: the lift driver reaches the jelly_legs
# board through can_alm_axol_b when no chest interface exists.
_SINGLE_ROLE_IDENTITIES: dict[str, frozenset[SingleBusIdentity]] = {
    "wheels": frozenset({"wheels", "shared"}),
    "chest": frozenset({"chest"}),
}


def _resolve_headless_single_roles(
    observed: dict[str, SingleBusIdentity | None],
    *,
    attached_serials: set[str],
    configured_wheels: str | None,
    configured_chest: str | None,
) -> SingleBusRoles:
    """Conservatively assign the wheel and chest/lift buses without prompts.

    The single-channel counterpart of :func:`_resolve_headless_hub_roles`,
    with the same rules the interactive :func:`_find_single_serials` applies
    minus its operator prompts: a positive response wins over a stale pin; an
    attached pin that stays silent keeps its role and is not replaced by a
    second same-role responder; an unplugged pin is preserved; several fresh
    adapters reporting one role stay unassigned. When the adapter *assigned*
    the wheel role is one on which both the Damiao wheel motors and the
    jelly_legs board answered, that is the shared wheel+lift bus, and a chest
    pin no live board backs is dropped rather than steering the lift driver
    onto an empty ``can_alm_axol_c`` later. A shared responder that does not
    win the wheel role (a silent attached wheel pin keeps it) proves nothing
    about the chest bus and leaves it alone, exactly as the interactive flow
    does.

    A rev 2 hub's Jelly port that answers for a role takes it over a separate
    adapter answering for the same role, even one pinned to it. The separate
    adapter can still take the other role. A silent Jelly port is treated
    like a silent single-channel adapter.
    """
    configured = {"wheels": configured_wheels, "chest": configured_chest}
    selected: dict[str, str | None] = {"wheels": None, "chest": None}
    lift_on_wheel_bus = False
    # Wheels first: whether the lift rides the wheel bus is a property of the
    # adapter that actually ends up as the wheel bus.
    for role in ("wheels", "chest"):
        if role == "chest":
            wheels_serial = selected["wheels"]
            lift_on_wheel_bus = (
                wheels_serial is not None and observed.get(wheels_serial) == "shared"
            )
        wanted = _SINGLE_ROLE_IDENTITIES[role]
        opposite = _SINGLE_ROLE_IDENTITIES["chest" if role == "wheels" else "wheels"]
        matches = _prefer_hub_ports(
            sorted(serial for serial, found in observed.items() if found in wanted)
        )
        hub_ports = [serial for serial in matches if _is_hub_port_key(serial)]
        previous = configured[role]
        previous_observed = observed.get(previous) if previous is not None else None

        if previous in matches:
            selected[role] = previous
        elif role == "chest" and lift_on_wheel_bus:
            # The lift has provably moved onto the wheel bus; only a board
            # that positively answered on its own adapter keeps a chest pin.
            selected[role] = matches[0] if len(matches) == 1 else None
        elif len(hub_ports) == 1:
            # A Jelly port's positive answer outranks a pinned or answering
            # separate adapter.
            selected[role] = hub_ports[0]
        elif (
            previous is not None
            and previous in attached_serials
            and previous_observed not in opposite
            and previous_observed != "arm"
        ):
            selected[role] = previous
        elif len(matches) == 1:
            selected[role] = matches[0]
        elif previous is not None and previous not in attached_serials:
            selected[role] = previous

    wheels, chest = selected["wheels"], selected["chest"]
    if wheels is not None and wheels == chest:
        raise RuntimeError(
            f"Adapter {_bus_label(wheels)} is pinned as both the wheel and chest buses and "
            "no device answered to resolve it; power the Jelly hardware and "
            "retry, or run `axol can.setup` to reassign it"
        )
    return SingleBusRoles(wheels, chest, lift_on_wheel_bus)


def setup_detected_hubs(
    *,
    probe_pinned_single: bool = True,
    before_single_bus_reset: Callable[[], None] | None = None,
) -> HeadlessHubSetupResult:
    """Identify and persist attached CAN adapters without prompting.

    Covers every role ``axol can.setup`` manages: the dual-channel Axol and
    Mantis hubs, and the single-channel adapters carrying Jelly's wheel bus
    (the base) and the jelly_legs chest/lift bus. Only positive CAN signatures
    may create or change a role. The complete USB and netdev topology is
    snapshotted after driver enumeration and checked again after every probe,
    before the first root-owned rule is published. Duplicate physical devices
    reporting one serial, incomplete pairs, silence, conflicting signatures,
    and duplicate fresh roles stay unassigned for the interactive setup flow.

    ``probe_pinned_single=False`` is the hosted retry of a dual hub whose
    motors stayed silent (arms unpowered, E-Stop) while Jelly is in use: an
    adapter already pinned as the wheel or chest bus is then neither probed
    nor reset, and keeps its role exactly as a silent pinned adapter does.
    Unpinned single-channel adapters are still probed without recovery.
    ``before_single_bus_reset`` runs just before the robot profile's rules and
    bring-up are rewritten, the one step that still cycles the Jelly buses,
    so the caller can release its links first. Raising from it aborts the
    pass before anything is written.
    """
    with _global_setup_lock():
        return _setup_detected_hubs_locked(
            probe_pinned_single=probe_pinned_single,
            before_single_bus_reset=before_single_bus_reset,
        )


def _setup_detected_hubs_locked(
    *,
    probe_pinned_single: bool = True,
    before_single_bus_reset: Callable[[], None] | None = None,
) -> HeadlessHubSetupResult:
    """Implementation of :func:`setup_detected_hubs` with the global lock held."""
    before_driver = _attached_supported_usb_devices()
    for _identity, serial in before_driver:
        _validated_bus_key(serial)

    driver.ensure_driver()
    # Before any probe can USB-reset the arm hub: an outdated reset script
    # would cycle the Jelly buses along with it.
    _refresh_generated_can_scripts()
    # A rev 2 Jelly port is waited for with its hub's serial.
    for serial in sorted(
        {serial for _identity, serial in before_driver if not _is_hub_port_key(serial)}
    ):
        _wait_for_dual_channel_serial(serial)

    topology_before = _headless_topology_snapshot()
    usb_devices, adapter_topology = topology_before
    for _identity, serial in usb_devices:
        _validated_bus_key(serial)
    serial_counts = Counter(serial for _identity, serial in usb_devices)
    physical_by_serial = {serial: identity for identity, serial in usb_devices}
    eligible: dict[str, tuple[str, str]] = {}
    for serial, vid, pid, records in adapter_topology:
        if serial_counts[serial] != 1 or (vid, pid) != (_VID, _PID):
            continue
        expected_identity = physical_by_serial[serial].partition("@dev")[0]
        if (
            len(records) == 2
            and tuple(dev_id for _name, dev_id, _identity in records) == (0, 1)
            and len({name for name, _dev_id, _identity in records}) == 2
            and all(
                identity == expected_identity for _name, _dev_id, identity in records
            )
        ):
            eligible[serial] = (records[0][0], records[1][0])

    strict_before = _configured_profile_usb_serials()
    configured_axol = strict_before.get("axol") or _configured_serial(_AXOL_PROFILE)
    configured_mantis = strict_before.get("mantis") or _configured_serial(
        _MANTIS_PROFILE
    )
    configured_wheels = _configured_named_serial(_CAN_B)
    configured_chest = _configured_named_serial(_CAN_C)
    for serial in (configured_axol, configured_mantis):
        if serial is not None:
            _validated_usb_serial(serial)
    for key in (configured_wheels, configured_chest):
        if key is not None:
            _validated_bus_key(key)
    configured_arms = _configured_arm_adapters()

    # Classify structural ambiguity before probing or publishing anything.
    # An exact raw single channel is a legitimate wheel/chest-class adapter;
    # every other attached supported device must be one unique, physically
    # bound {0,1} pair. Persisted dual claims are stricter still.
    if any(count != 1 for count in serial_counts.values()):
        raise RuntimeError(
            "Duplicate CAN adapter serials were detected; no roles were written"
        )
    topology_by_serial = {
        serial: records for serial, _vid, _pid, records in adapter_topology
    }
    persisted_dual = {
        serial for serial in (configured_axol, configured_mantis) if serial is not None
    }
    # Exact single buses (key -> live netdev name): single-channel adapters
    # and rev 2 Jelly ports, the wheel-bus / chest-bus candidates probed for
    # the Damiao motors and the jelly_legs board below. A rev 2 hub showing
    # its four channels lists as its arm pair (above) plus its Jelly port;
    # one showing any other channel set fails here as ambiguous.
    eligible_single: dict[str, str] = {}
    for identity, serial in usb_devices:
        records = topology_by_serial.get(serial, ())
        expected_identity = identity.partition("@dev")[0]
        exact_single = (
            len(records) == 1
            and records[0][1] == 0
            and records[0][2] == expected_identity
        )
        if serial in eligible:
            continue
        if exact_single and serial not in persisted_dual:
            eligible_single[serial] = records[0][0]
            continue
        raise RuntimeError(
            "An attached CAN adapter has an incomplete or ambiguous channel "
            "topology; no roles were written"
        )

    legacy_mantis_config = (
        _dual_channel_rule_serial(
            _MANTIS_PROFILE.rules_file,
            _MANTIS_PROFILE.left,
            _MANTIS_PROFILE.right,
        )
        is None
        and _dual_channel_rule_serial(
            _PRE_MANTIS_RULES_FILE,
            _PRE_MANTIS_LEFT,
            _PRE_MANTIS_RIGHT,
        )
        == configured_mantis
    )
    candidate_serials = {
        serial
        for _identity, serial in attached_hub_state().candidate_identities
        if serial_counts[serial] == 1
    }
    observed: dict[str, DualHubIdentity | None] = {}
    for serial in sorted(eligible):
        print(f"  {serial}: probing Mantis trigger / Axol shoulder...")
        observed[serial] = _identify_dual_adapter(
            serial, reset=serial in candidate_serials
        )

    axol_name_mismatch = configured_axol in eligible and eligible[configured_axol] != (
        _AXOL_PROFILE.left,
        _AXOL_PROFILE.right,
    )
    mantis_name_mismatch = configured_mantis in eligible and eligible[
        configured_mantis
    ] != (_MANTIS_PROFILE.left, _MANTIS_PROFILE.right)
    if (axol_name_mismatch and observed.get(configured_axol) in {None, "silent"}) or (
        mantis_name_mismatch and observed.get(configured_mantis) in {None, "silent"}
    ):
        raise RuntimeError(
            "A configured CAN profile's live interface names do not match its "
            "persisted hardware identity; no roles were written"
        )

    # Single-channel adapters: a pinned wheel/chest adapter is re-probed so a
    # live response corrects a stale or swapped pin (and detects the lift
    # moving onto the wheel bus); an unknown adapter gets one non-disruptive
    # pass, so unrelated hardware is never flapped merely for being attached.
    observed_single: dict[str, SingleBusIdentity | None] = {}
    for serial in sorted(eligible_single):
        pinned_jelly = serial in {configured_wheels, configured_chest}
        if pinned_jelly and not probe_pinned_single and serial not in candidate_serials:
            # Left unobserved, the pin resolves exactly like a silent one: it
            # keeps its role and nothing is rewritten for it.
            print(f"  {_bus_label(serial)}: Jelly bus already set up; not probed.")
            continue
        print(f"  {_bus_label(serial)}: probing wheel drive / Jelly lift controller...")
        known = pinned_jelly or serial in configured_arms.serials
        observed_single[serial] = (
            _identify_adapter(serial)
            if known
            else _identify_adapter(serial, recover_silence=False)
        )

    # USB replacement, duplicate insertion, channel loss, or a rename racing
    # the probe invalidates the association between the response and serial.
    if _headless_topology_snapshot() != topology_before:
        raise RuntimeError(
            "CAN adapter topology changed during discovery; no roles were written"
        )

    attached_serials = {serial for _identity, serial in usb_devices}
    desired_axol, desired_mantis = _resolve_headless_hub_roles(
        observed,
        attached_serials=attached_serials,
        configured_axol=configured_axol,
        configured_mantis=configured_mantis,
    )

    # Arms on separate adapters. An attached hub that carries the arms wins;
    # one that is only remembered gives way to arms that answer. Which arm is
    # which is only ever taken from a saved identification.
    arms_found = [
        serial for serial, found in sorted(observed_single.items()) if found == "arm"
    ]
    hub_carries_arms = desired_axol is not None and desired_axol in attached_serials
    # A saved arm adapter that now answers as something else is no arm.
    desired_arms = ArmAdapters(
        *(
            None if observed_single.get(serial or "") not in {None, "arm"} else serial
            for serial in configured_arms
        )
    )
    positive_axol = desired_axol is not None and observed.get(desired_axol) == "axol"
    positive_mantis = (
        desired_mantis is not None and observed.get(desired_mantis) == "mantis"
    )
    axol_changed = positive_axol and strict_before.get("axol") != desired_axol
    mantis_changed = positive_mantis and (
        strict_before.get("mantis") != desired_mantis or legacy_mantis_config
    )
    repair_axol_names = positive_axol and (
        desired_axol in candidate_serials
        or axol_name_mismatch
        # A hub set up before its head bus had a name.
        or _head_channel_misnamed(desired_axol)
    )
    repair_mantis_names = positive_mantis and (
        desired_mantis in candidate_serials or mantis_name_mismatch
    )

    # Positive hub identity also overrides a stale single-channel claim for the
    # same physical serial. Preserve every unrelated wheel/chest assignment.
    positively_identified_hubs = {
        serial
        for serial, identity in observed.items()
        if identity in {"axol", "mantis"}
    }
    stale_aux_hub_serials = positively_identified_hubs & {
        configured_wheels,
        configured_chest,
    }
    clear_axol_aux = bool(stale_aux_hub_serials)
    if clear_axol_aux:
        if configured_wheels in positively_identified_hubs:
            configured_wheels = None
        if configured_chest in positively_identified_hubs:
            configured_chest = None

    # Wheel (base) and chest (lift) buses resolve after the hub roles so a
    # serial a live hub just reclaimed is no longer treated as a single pin.
    desired_wheels, desired_chest, _lift_on_wheel_bus = _resolve_headless_single_roles(
        observed_single,
        attached_serials=attached_serials,
        configured_wheels=configured_wheels,
        configured_chest=configured_chest,
    )
    # Sides are settled last: cables that moved between adapters make every
    # saved side doubtful, including those of arms that still answer.
    if hub_carries_arms or _cables_moved(
        arms_found,
        desired_wheels,
        desired_chest,
        saved_arms=configured_arms,
        saved_wheels=configured_wheels,
        saved_chest=configured_chest,
    ):
        desired_arms = ArmAdapters()
    arms_unidentified = (
        not hub_carries_arms
        and bool(arms_found)
        and not _arms_are_known(arms_found, desired_arms)
    )
    single_roles_changed = (desired_wheels, desired_chest) != (
        configured_wheels,
        configured_chest,
    )
    wheels_changed = desired_wheels is not None and desired_wheels != configured_wheels
    chest_changed = desired_chest is not None and desired_chest != configured_chest
    # A positive single-bus identity on a raw (not yet renamed) adapter must
    # also be repaired in place, exactly like a raw-named hub above.
    repair_single_names = any(
        serial is not None
        and observed_single.get(serial) is not None
        and eligible_single.get(serial) != name
        for serial, name in (
            (desired_wheels, _CAN_B),
            (desired_chest, _CAN_C),
            (desired_arms.left, _CAN_L),
            (desired_arms.right, _CAN_R),
        )
    )

    stale_axol_claim = (
        configured_axol is not None and observed.get(configured_axol) == "mantis"
    )
    stale_mantis_claim = (
        configured_mantis is not None and observed.get(configured_mantis) == "axol"
    )
    reapply_axol = positive_axol and stale_mantis_claim
    reapply_mantis = positive_mantis and (
        stale_axol_claim or desired_mantis in stale_aux_hub_serials
    )

    if (
        axol_changed
        or stale_axol_claim
        or clear_axol_aux
        or reapply_axol
        or repair_axol_names
        or single_roles_changed
        or repair_single_names
        or desired_arms != configured_arms
    ):
        if before_single_bus_reset is not None:
            # The robot profile's bring-up cycles the wheel and chest buses.
            before_single_bus_reset()
        if desired_arms.serials:
            _apply_setup(None, desired_wheels, desired_chest, arms=desired_arms)
        else:
            # Without this, saved arms would be kept (see _resolved_arm_adapters).
            drop = {"arms": desired_arms} if configured_arms.serials else {}
            _apply_or_clear(desired_axol, desired_wheels, desired_chest, **drop)

    if mantis_changed or reapply_mantis or repair_mantis_names:
        assert desired_mantis is not None
        _configure_mantis(desired_mantis)
    elif stale_mantis_claim:
        _remove_pre_mantis_config()
        _write_udev_rules(None, profile=_MANTIS_PROFILE)
        _reload_udev()
        _rename_interfaces(None, profile=_MANTIS_PROFILE)

    configured_count = (
        int(axol_changed)
        + int(mantis_changed)
        + int(wheels_changed)
        + int(chest_changed)
    )
    final_state = attached_hub_state()
    remaining = final_state.candidate_count
    if arms_unidentified:
        return HeadlessHubSetupResult(
            status="identify_arms",
            configured_count=configured_count,
            message=_ARMS_UNIDENTIFIED,
            validation_identity=final_state.validation_identity,
        )
    # A silent pinned wheel/chest adapter is deliberately not an incumbent
    # here: an unpowered Jelly is an everyday state on a bench and must never
    # hold up the arms' automatic connection.
    silent_incumbents = [
        role
        for role, serial in (
            ("Axol", configured_axol),
            ("Mantis", configured_mantis),
        )
        if serial is not None
        and serial in attached_serials
        and observed.get(serial) in {None, "silent"}
    ]
    if (
        "Axol" not in silent_incumbents
        and not arms_found
        and desired_arms.serials
        and attached_serials.issuperset(desired_arms.serials)
    ):
        silent_incumbents.insert(0, "Axol")
    if silent_incumbents:
        return HeadlessHubSetupResult(
            status="unidentified",
            configured_count=configured_count,
            message=(
                f"The saved {' and '.join(silent_incumbents)} CAN assignment could "
                "not be revalidated. Power its Axol motors or Mantis triggers and "
                "retry identification; no automatic connection will be guessed."
            ),
            validation_identity=final_state.validation_identity,
        )
    if remaining and (configured_count or final_state.configured_profiles):
        return HeadlessHubSetupResult(
            status="partial",
            configured_count=configured_count,
            silent_adapters=_silent_leftovers(
                final_state,
                {key for key, found in observed_single.items() if found is None},
            ),
            message=(
                "Known CAN hardware is ready, but another attached CAN adapter "
                "remains unassigned. Power its Axol motors, Mantis triggers, or "
                "Jelly base/lift and retry discovery, or run `axol can.setup`."
            ),
            validation_identity=final_state.validation_identity,
        )
    if configured_count:
        return HeadlessHubSetupResult(
            status="configured",
            configured_count=configured_count,
            validation_identity=final_state.validation_identity,
        )
    if remaining:
        return HeadlessHubSetupResult(
            status="unidentified",
            configured_count=0,
            message=(
                "No unique Axol, Mantis, or Jelly base/lift identity was detected. "
                "Ensure the Axol motors, Mantis triggers, or Jelly wheel motors "
                "and lift controller are powered, then retry identification or "
                "run `axol can.setup`."
            ),
            validation_identity=final_state.validation_identity,
        )
    return HeadlessHubSetupResult(
        status="ready",
        configured_count=0,
        validation_identity=final_state.validation_identity,
    )


def _find_single_serials(
    hub_serial: str | None,
    mantis_serial: str | None = None,
    *,
    interactive: bool = True,
    verified: set[str] | None = None,
    arms_found: list[str] | None = None,
) -> SingleBusRoles:
    """Assign single-channel adapters to the wheel/chest buses.

    Every attached candidate is probed. Previously pinned wheel/Jelly and
    chest/lift buses are reset first so stale assignments correct themselves;
    an unknown generic gs_usb adapter is probed without flapping it and gets
    reset in final setup only after a positive match or operator assignment.
    A positive response wins over a stale pin. A configured adapter that is
    silent or unplugged remains as an explicitly unverified fallback, which a
    newly attached silent adapter may replace by operator choice when
    ``interactive`` is true. Headless callers pass ``interactive=False`` so an
    invisible prompt cannot block them. Duplicate unresolved pins are
    rejected. Serials claimed by a dual hub are excluded.

    A bus on which both the wheel motors and the jelly_legs board answer is
    the *shared* wheel+lift bus: it takes the wheel role, and — since the
    lift has provably been found there — a stale chest pin that no live board
    backs is dropped rather than kept as an unverified fallback.

    Adapters on which an Axol arm answered get no role here, because the bus
    can't say which arm it is; their serials are appended to ``arms_found``.

    Returns :class:`SingleBusRoles` — ``(wheels_serial, chest_serial,
    lift_on_wheel_bus)``; either serial may be None. When ``verified`` is
    given, it receives the roles (``"wheels"`` / ``"chest"``) that an adapter
    positively answered for or the operator assigned, as opposed to a kept,
    unverified pin. A device found on one of the computer's own CAN
    interfaces may replace only the latter.
    """
    configured = {
        "wheels": _configured_named_serial(_CAN_B),
        "chest": _configured_named_serial(_CAN_C),
    }
    saved_arms = set(_configured_arm_adapters().serials)
    selected_dual = {serial for serial in (hub_serial, mantis_serial) if serial}
    exclude = set(selected_dual)
    exclude |= _mantis_claimed_serials()
    attached = sorted(_detect_single_serials(exclude))
    all_attached = set(_scan_adapters()) | set(attached)

    if attached:
        configured_note = (
            ", including previously configured adapters"
            if any(configured.values()) or saved_arms
            else ""
        )
        print(
            f"Identifying {len(attached)} single-channel CAN adapter(s) by "
            f"probing{configured_note} (Axol, the wheel motors and the Jelly "
            "lift must be powered)..."
        )
    detected: dict[str, SingleBusIdentity | None] = {}
    for serial in attached:
        print(f"  {_bus_label(serial)}: probing wheel drive / Jelly lift controller...")
        known = serial in configured.values() or serial in saved_arms
        detected[serial] = (
            _identify_adapter(serial, reset=True)
            if known
            else _identify_adapter(serial, recover_silence=False)
        )

    for serial, found in detected.items():
        if found == "arm":
            print(f"  {_bus_label(serial)}: an Axol arm answered.")
            if arms_found is not None:
                arms_found.append(serial)

    conflicting = configured["wheels"]
    if conflicting and conflicting == configured["chest"]:
        observed = detected.get(conflicting)
        live_roles = {role for role in detected.values() if role is not None}
        if observed is None and not live_roles:
            _die(
                f"Adapter {_bus_label(conflicting)} is pinned as both the wheel and chest "
                "buses, and no device answered to resolve the conflict. Power "
                "the Jelly hardware or remove the conflicting CAN udev rule, "
                "then re-run setup."
            )

    # The shared wheel+lift bus takes the wheel role: the lift driver reaches
    # the board through can_alm_axol_b when no chest interface exists.
    role_identities: dict[str, set[SingleBusIdentity]] = {
        "wheels": {"wheels", "shared"},
        "chest": {"chest"},
    }

    def detected_for(role: str) -> str | None:
        matches = sorted(
            serial
            for serial, found in detected.items()
            if found in role_identities[role]
        )
        if not matches:
            return None
        # A rev 2 hub's Jelly port that answered takes the role over a
        # separate adapter answering for it, even one pinned to it.
        preferred = _prefer_hub_ports(matches)
        configured_serial = configured[role]
        selected = configured_serial if configured_serial in preferred else preferred[0]
        if detected[selected] == "shared":
            label = "Damiao wheel motors and the Jelly lift controller"
            target = f"{_CAN_B} (shared wheel + lift bus)"
        elif role == "wheels":
            label, target = "Damiao wheel motors", _CAN_B
        else:
            label, target = "Jelly lift controller", _CAN_C
        print(f"  {_bus_label(selected)}: {label} answered -> {target}")
        for serial in matches:
            if serial != selected:
                print(
                    f"  {_bus_label(serial)}: also identified as the {role} bus, "
                    "but that role is already assigned — skipping."
                )
        return selected

    assigned = {
        "wheels": detected_for("wheels"),
        "chest": detected_for("chest"),
    }
    source = {
        role: ("detected" if serial else None) for role, serial in assigned.items()
    }
    lift_on_wheel_bus = (
        assigned["wheels"] is not None and detected.get(assigned["wheels"]) == "shared"
    )
    if lift_on_wheel_bus and assigned["chest"] is not None:
        print(
            f"  WARNING: a second Jelly lift controller answered on {_bus_label(assigned['chest'])} "
            f"as well; the lift driver prefers {_CAN_C} over the shared wheel bus."
        )

    # Keep old pins only when no live response contradicts them. A later
    # operator choice may replace these unverified fallbacks.
    for role, other_role, label in (
        ("wheels", "chest", "Jelly wheel bus"),
        ("chest", "wheels", "Chest bus"),
    ):
        old_serial = configured[role]
        if assigned[role] or not old_serial or old_serial == assigned[other_role]:
            continue
        if role == "chest" and lift_on_wheel_bus:
            # The lift was positively found on the wheel bus, so the chest
            # adapter this pin describes no longer carries it. Keeping the
            # rule would revive can_alm_axol_c — and steer the lift driver
            # onto an empty bus — the day that adapter is plugged back in.
            print(
                f"  {label}: the lift controller answered on the wheel bus; "
                f"dropping the configured chest adapter {_bus_label(old_serial)}."
            )
            continue
        # Do not preserve a single-bus pin when that serial is currently
        # attached under a different topology (especially a selected hub).
        if old_serial in selected_dual or (
            old_serial in all_attached and old_serial not in detected
        ):
            continue
        observed = detected.get(old_serial)
        if old_serial in detected and observed is not None:
            continue
        assigned[role] = old_serial
        source[role] = "configured"
        if old_serial in detected:
            print(
                f"  {label}: no identifying device answered; keeping "
                f"configured adapter (serial {_bus_label(old_serial)}) unverified."
            )
        else:
            print(
                f"  {label}: configured adapter {_bus_label(old_serial)} is not attached; "
                "keeping its assignment for when it returns."
            )

    unidentified = [
        serial
        for serial, role in sorted(detected.items())
        if role is None and serial not in assigned.values()
    ]
    for serial in [serial for serial in unidentified if serial in saved_arms]:
        print(f"  {_bus_label(serial)}: no arm answered; keeping its saved assignment.")
        unidentified.remove(serial)
    for serial in unidentified:
        print(f"  {_bus_label(serial)}: nothing answered on this adapter's bus.")
        if not interactive:
            print(
                "    Skipping — power the wheel motors / chest board and "
                "reconnect, or run `axol can.setup` from a terminal to "
                "assign it manually."
            )
            continue
        choice = (
            input(
                f"    Assign it to the [w]heel/Jelly bus ({_CAN_B}; also the lift "
                f"when it shares that bus), the [c]hest/lift bus ({_CAN_C}), or "
                "leave blank to skip: "
            )
            .strip()
            .lower()
        )
        selected_role = {"w": "wheels", "c": "chest"}.get(choice)
        if selected_role is None:
            continue
        previous = assigned[selected_role]
        if previous is not None and source[selected_role] != "configured":
            print("    That bus is already assigned — skipping.")
            continue
        if previous is not None:
            print(
                f"    Replacing unverified configured adapter {_bus_label(previous)} "
                f"with {_bus_label(serial)}."
            )
        assigned[selected_role] = serial
        source[selected_role] = "operator"

    wheels = assigned["wheels"]
    chest = assigned["chest"]
    if wheels and wheels == chest:
        _die(
            f"Adapter {_bus_label(wheels)} cannot be assigned to both wheel and "
            "chest buses."
        )
    if verified is not None:
        verified.update(
            role
            for role, serial in assigned.items()
            if serial and source[role] in {"detected", "operator"}
        )
    return SingleBusRoles(wheels, chest, lift_on_wheel_bus)


# --------------------------------------------------------------------------
# Left / right arm identification (arms on separate adapters)
# --------------------------------------------------------------------------

_ARMS_UNIDENTIFIED = (
    "Axol's left and right arms are not identified yet. Move one arm by hand when "
    "the control panel asks, or run `axol can.setup` in a terminal."
)
# How long the control panel and a run without a terminal wait for movement.
_ARM_MOTION_TIMEOUT_S = 120.0


def _hub_attached(hub_serial: str | None) -> bool:
    """True when ``hub_serial`` is plugged in, not merely remembered."""
    return hub_serial is not None and hub_serial in _detect_serials()


def _arms_are_known(arms_found: list[str], arms: ArmAdapters) -> bool:
    """True when every arm that answered already has a saved, distinct side."""
    return set(arms_found) <= set(arms.serials) and len(set(arms.serials)) == len(
        arms.serials
    )


def _cables_moved(
    arms_found: list[str],
    wheels: str | None,
    chest: str | None,
    *,
    saved_arms: ArmAdapters | None = None,
    saved_wheels: str | None = None,
    saved_chest: str | None = None,
) -> bool:
    """True when a separate adapter now carries a different device than saved.

    ``wheels`` and ``chest`` are the roles that follow from what answered, and
    ``saved_*`` those before (read from the rules when ``saved_arms`` is None).
    One moved cable is enough to doubt the saved sides: if Jelly changed
    places, the two arms may have too, and nothing on the bus would show it.
    Always False when no arm has a side to doubt.
    """
    if saved_arms is None:
        saved_arms = _configured_arm_adapters()
        saved_wheels = _configured_named_serial(_CAN_B)
        saved_chest = _configured_named_serial(_CAN_C)
    if not saved_arms.serials:
        return False
    return (
        bool({saved_wheels, saved_chest} & set(arms_found))
        or bool({wheels, chest} & set(saved_arms.serials))
        or (None not in (saved_wheels, wheels) and wheels != saved_wheels)
        or (None not in (saved_chest, chest) and chest != saved_chest)
    )


def _silent_leftovers(state: AttachedHubState, silent: set[str]) -> tuple[str, ...]:
    """The leftover adapters, if all of them are separate and silent."""
    leftovers = [serial for _identity, serial in state.candidate_identities]
    if all(key in silent and not _is_hub_port_key(key) for key in leftovers):
        return tuple(leftovers)
    return ()


def _arm_identity(arms: ArmAdapters) -> str | None:
    """The robot identity of separate arm adapters (see :func:`hub_serial`)."""
    return arms.left or arms.right


def _assign_moved_arm(
    moved: str, side: ArmSide, arms_found: list[str], saved: ArmAdapters
) -> ArmAdapters:
    """Both sides from one moved arm: the other adapter carries the other arm.

    When only the moved arm answered, a saved adapter for the other side is
    kept (it may be unpowered) unless that is the adapter just moved.
    """
    others = [serial for serial in arms_found if serial != moved]
    opposite = others[0] if others else getattr(saved, other_side(side))
    if opposite == moved:
        opposite = None
    return (
        ArmAdapters(moved, opposite) if side == "left" else ArmAdapters(opposite, moved)
    )


def _watch_arms(
    arms_found: list[str],
    session: ArmIdentification,
    *,
    timeout: float | None,
    on_tick: Callable[[ArmMotionDetector], None] | None = None,
) -> str | None:
    """Serial of the arm adapter whose arm the operator moved, or None."""
    import asyncio

    if len(arms_found) > 2:
        raise ArmMotionError(
            "More than two arms answered. Unplug the CAN adapters that don't belong "
            "to this Axol, then try again."
        )
    interfaces: dict[str, str] = {}
    for serial in arms_found:
        iface = _iface_for_serial(serial)
        if iface is None:
            raise ArmMotionError(
                "An arm's CAN adapter was unplugged. Plug it in, then try again."
            )
        interfaces[serial] = iface
    return asyncio.run(
        watch_for_motion(interfaces, session, timeout=timeout, on_tick=on_tick)
    )


def _find_answering_arms() -> list[str]:
    """Serials of the attached single-channel adapters an arm answers on."""
    found: list[str] = []
    for serial in sorted(_detect_single_serials(_mantis_claimed_serials())):
        if _is_hub_port_key(serial):
            continue
        iface = _iface_for_serial(serial)
        if iface is None:
            continue
        was_up = iface_up(iface)
        try:
            bring_up_interfaces([iface])
        except RuntimeError:
            continue
        if _probe_axol_shoulder(iface):
            found.append(serial)
        elif not was_up:
            run_root(["ip", "link", "set", iface, "down"], check=False)
    return found


def identify_arms(session: ArmIdentification) -> HeadlessHubSetupResult | None:
    """Identify the arms by movement and save them, for the control panel.

    Runs until the operator moves an arm, ``session`` is cancelled or the wait
    times out; the last two return None with nothing changed. The caller must
    have released every CAN link first, as for :func:`setup_detected_hubs`.

    Raises:
        ArmMotionError: With what the operator should do about it.
    """
    with _global_setup_lock():
        if _hub_attached(_configured_serial()):
            raise ArmMotionError(
                "The Axol Hub is plugged in and already tells the arms apart."
            )
        from .wiring import answering_devices, misplaced_interfaces

        if misplaced_interfaces():
            # Give Jelly its own adapter back before the arms are told apart.
            _setup_detected_hubs_locked()
        arms_found = _find_answering_arms()
        if not arms_found:
            raise ArmMotionError(
                "No arm is answering. Turn on Axol's power, then try again."
            )
        topology = _headless_topology_snapshot()
        moved = _watch_arms(arms_found, session, timeout=_ARM_MOTION_TIMEOUT_S)
        if moved is None:
            return None
        if _headless_topology_snapshot() != topology:
            raise ArmMotionError("A CAN adapter was plugged in or removed. Try again.")
        arms = _assign_moved_arm(
            moved, session.settle(), arms_found, _configured_arm_adapters()
        )
        wheels, chest = (
            None if key in arms.serials else key
            for key in (
                _configured_named_serial(_CAN_B),
                _configured_named_serial(_CAN_C),
            )
        )
        _apply_setup(None, wheels, chest, arms=arms)
        identity = _arm_identity(arms)
        if identity:
            _pull_factory_calibration(identity)
        state = attached_hub_state()
        leftovers = {
            iface: serial
            for _identity, serial in state.candidate_identities
            if (iface := _iface_for_serial(serial)) is not None
        }
        answers = answering_devices(dict.fromkeys(leftovers))
        return HeadlessHubSetupResult(
            status="partial" if state.candidate_count else "configured",
            configured_count=len(arms.serials),
            validation_identity=state.validation_identity,
            silent_adapters=_silent_leftovers(
                state,
                {leftovers[iface] for iface, found in answers.items() if not found},
            ),
        )


# What a shell reports for a command ended by Ctrl-C.
_STOPPED_EXIT_CODE = 130


def _identify_arms_in_terminal(
    arms_found: list[str], saved: ArmAdapters, *, interactive: bool
) -> ArmAdapters:
    """Ask the operator to move one arm; the sides that follow from it.

    Always asks, even when both sides are saved: this is an explicit setup
    run, and swapped CAN cables look the same to every other check. Skipping
    keeps the saved sides. Without a terminal there is no way to answer, but
    moving the arm needs none, so it waits for a bounded time instead.
    """
    import select

    known = _arms_are_known(arms_found, saved)
    skip = "keep the saved arms" if known else "skip"
    lone = len(arms_found) == 1
    session = ArmIdentification(confirm_lone=lone)

    def not_identified() -> ArmAdapters:
        if known:
            print("  Keeping the saved left and right arms.")
        else:
            print(
                "  The arms were not identified. Run `axol can.setup` again before "
                "you use them."
            )
        return saved

    def ask() -> None:
        side = session.arm
        print()
        print(f"  >>> Move the {side.upper()} arm by hand, about 15 cm.")
        if lone:
            return
        print(f"      Leave the {other_side(side)} arm still.")
        if interactive:
            print(
                f"      Or type {other_side(side)[0]} and Enter to move the "
                f"{other_side(side)} arm instead, s and Enter to {skip}."
            )

    warned = False

    def on_tick(detector: ArmMotionDetector) -> None:
        nonlocal warned
        if detector.both_moved and not warned:
            warned = True
            print(f"      Both arms moved. Move only the {session.arm} arm.")
        elif not detector.both_moved:
            warned = False
        if not interactive or not select.select([sys.stdin], [], [], 0)[0]:
            return
        line = sys.stdin.readline()
        choice = line.strip().lower()
        if choice.startswith("s") or not line:
            session.cancel()
        elif choice[:1] in ("l", "r"):
            session.choose("left" if choice[0] == "l" else "right", confirm=True)
            ask()

    print()
    if lone:
        print("Only one arm is answering. The other arm or its CAN adapter is missing.")
        print("  Check that:")
        print("  - Both arms' CAN adapters are plugged into this computer.")
        print("  - Both arms' CAN cables are connected at each end.")
        print("  - Both arms have power and the E-stop is released.")
        print("  Then run `axol can.setup` again.")
        if not interactive:
            print(
                "  To set up only the connected arm, run `axol can.setup` in a "
                "terminal, or press Identify arms in the control panel."
            )
            return not_identified()
        print()
        print("  To set up only the connected arm, type l and Enter if it is the left")
        print(
            f"  arm, or r and Enter if it is the right arm. Type s and Enter to {skip}."
        )
    else:
        print(
            "Each arm is on its own CAN adapter, so Axol needs you to show which arm "
            "is which."
        )
        ask()
    try:
        moved = _watch_arms(
            arms_found,
            session,
            timeout=None if interactive else _ARM_MOTION_TIMEOUT_S,
            on_tick=on_tick,
        )
    except ArmMotionError as exc:
        _die(str(exc))
        raise  # unreachable: _die exits
    except KeyboardInterrupt:
        print("\nStopped. The arms were not saved.")
        raise SystemExit(_STOPPED_EXIT_CODE) from None
    if moved is None:
        return not_identified()
    side = session.settle()
    arms = _assign_moved_arm(moved, side, arms_found, saved)
    print(f"  Found the {side} arm (adapter {moved}).")
    opposite = getattr(arms, other_side(side))
    if opposite:
        print(f"  The other one is the {other_side(side)} arm (adapter {opposite}).")
    return arms


def _pull_factory_calibration(serial: str) -> None:
    """Best-effort fetch of this robot's factory calibration (public bucket).

    Setup is the natural moment: the hub serial was just identified, and the
    machine may be brand new to this robot. Keyless (the bucket is public)
    and never fatal — an offline setup just keeps whatever cache exists.
    """
    from ...robot.calibration import (
        FACTORY_CALIBRATION_PATH,
        save_factory_calibration,
    )
    from ...robot.calibration_cloud import fetch_calibration

    try:
        document = fetch_calibration(serial)
        # A confirmed cloud miss must also supersede a cache belonging to a
        # robot previously attached to this host. The empty scoped document
        # preserves the useful "none stored" result without stale values.
        if document is None:
            save_factory_calibration({"version": 1}, hub_serial=serial)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"  Factory calibration: not fetched ({exc})")
        return
    if document is None:
        print(
            f"  Factory calibration: none stored for hub {serial} "
            "(run axol tune.factory at the factory)"
        )
        return
    try:
        save_factory_calibration(document, hub_serial=serial)
    except (OSError, ValueError) as exc:
        print(f"  Factory calibration: not cached ({exc})")
        return
    print(f"  Factory calibration: fetched into {FACTORY_CALIBRATION_PATH}")


def run(args: object = None) -> None:
    """Configure persistent CAN interfaces and a @reboot bring-up entry."""
    try:
        with _global_setup_lock():
            _run_locked(args)
    except KeyboardInterrupt:
        print("\nStopped before CAN setup finished. Run `axol can.setup` again.")
        raise SystemExit(_STOPPED_EXIT_CODE) from None


def _run_locked(args: object = None) -> None:
    """Implementation of :func:`run` with the global lock held."""
    left = getattr(args, "left", None)
    right = getattr(args, "right", None)
    if left or right:
        _run_direct(left, right)
        return
    try:
        installed = driver.ensure_driver()
    except RuntimeError as exc:
        _die(str(exc))
    if installed:
        # The freshly-loaded driver may claim adapters the old one ignored
        # (CANable 2.0); give their interfaces a moment to appear.
        time.sleep(2.0)
    for name in driver.serial_firmware_adapters():
        print(
            f"WARNING: CAN adapter {name} runs serial (slcan) firmware, so Axol can't "
            "use it. Flash it with candleLight firmware (see canable.io), then run "
            "`axol can.setup` again."
        )

    configured_axol = _configured_serial(_AXOL_PROFILE)
    configured_mantis = _configured_serial(_MANTIS_PROFILE)
    configured_wheels = _configured_named_serial(_CAN_B)
    configured_chest = _configured_named_serial(_CAN_C)
    interactive = _stdin_is_tty()
    hub_serial, mantis_serial = _find_dual_serials(interactive=interactive)
    verified: set[str] = set()
    arms_found: list[str] = []
    roles = _find_single_serials(
        hub_serial,
        mantis_serial,
        interactive=interactive,
        verified=verified,
        arms_found=arms_found,
    )
    # A configured hub that is unplugged keeps its rules, but only attached arm
    # hardware stops the search for arms on the computer's own CAN interfaces:
    # the hub, or an arm that answered (or is saved) on an adapter of its own.
    # Jelly is looked for there unless USB adapters answered for all of it.
    attached_usb = set(_attached_supported_usb_serials())
    hub_attached = hub_serial in attached_usb
    saved_arms = set(_configured_arm_adapters().serials)
    arms_on_usb = hub_attached or bool(arms_found) or bool(saved_arms & attached_usb)
    jelly_on_usb = "wheels" in verified and ("chest" in verified or roles[2])
    (direct_left, direct_right), jelly_found = _find_direct_buses(
        {
            s
            for s in (
                hub_serial,
                mantis_serial,
                roles[0],
                roles[1],
                *arms_found,
                *saved_arms,
            )
            if s
        },
        arms=not arms_on_usb,
        jelly=not jelly_on_usb,
    )
    direct_jelly, roles = _assign_direct_jelly(jelly_found, roles, verified)
    wheels_serial, chest_serial, lift_on_wheel_bus = roles
    bridged = ethernet.bridged_interfaces()
    arms = ArmAdapters()
    moved = _cables_moved(arms_found, wheels_serial, chest_serial)
    if not ({_CAN_L, _CAN_R} & bridged) and not _hub_attached(hub_serial):
        # Once a cable has moved, neither saved side can be trusted.
        arms = ArmAdapters() if moved else _configured_arm_adapters()
        if arms_found:
            arms = _identify_arms_in_terminal(arms_found, arms, interactive=interactive)
            if arms.serials:
                # Identified arms replace a saved hub that is not plugged in.
                hub_serial = None
    elif arms_found:
        print(
            "  Axol's arms are on the hub; the arms on separate adapters are ignored."
        )
    if bridged:
        hub_serial, wheels_serial, chest_serial = _without_bridged_roles(
            hub_serial, wheels_serial, chest_serial
        )
        print(
            f"{', '.join(sorted(bridged))} run over Ethernet "
            "(`axol can.ethernet --status`); left out of the USB setup."
        )
    direct_found = bool(direct_left or direct_right)
    if (
        bridged
        and not (
            hub_serial or mantis_serial or wheels_serial or chest_serial or arms.serials
        )
        and not (direct_found or direct_jelly)
    ):
        drop_bridged_usb_rules()
        print(
            "Nothing else to set up over USB. To run the hub over USB "
            "instead, run `axol can.ethernet --remove`, then `axol can.setup`."
        )
        return
    if not (
        hub_serial or mantis_serial or wheels_serial or chest_serial or arms.serials
    ) and not (direct_found or direct_jelly):
        if arms_found:
            _die("The arms were not identified, so nothing was set up.")
        _die(
            "No arms, Jelly or CAN adapters found. Power on Axol and Jelly, "
            "check the CAN connections, then re-run. To name the arms' CAN "
            "interfaces yourself, pass --left and --right."
        )
    assignments = {
        "Axol": hub_serial,
        "Mantis": mantis_serial,
        "left arm": arms.left,
        "right arm": arms.right,
        "wheels": wheels_serial,
        "chest/lift": chest_serial,
    }
    for serial in {value for value in assignments.values() if value is not None}:
        claimed = [name for name, value in assignments.items() if value == serial]
        if len(claimed) > 1:
            _die(
                f"Adapter {serial} resolved to multiple CAN roles "
                f"({', '.join(claimed)}). Power the attached hardware and "
                "re-run `axol can.setup` to resolve it before rules are written."
            )
    axol_role_reclassified = mantis_serial is not None and mantis_serial in {
        configured_axol,
        configured_wheels,
        configured_chest,
    }
    mantis_reclassified = (
        configured_mantis is not None and configured_mantis == hub_serial
    )
    _release_direct_jelly(direct_jelly)
    if arms.serials:
        _apply_setup(None, wheels_serial, chest_serial, arms=arms)
    elif hub_serial or wheels_serial or chest_serial:
        _apply_setup(
            hub_serial,
            wheels_serial,
            chest_serial,
            **({"arms": arms} if moved else {}),
        )
    elif axol_role_reclassified:
        # _configure_mantis below reloads udev and renames the live interfaces;
        # erase every stale Axol role for this serial first. In particular, a
        # former single-bus rule matches by serial alone and would otherwise try
        # to rename both Mantis channels to the same wheel/chest interface on the
        # next hotplug. Running the full Axol bring-up here would pointlessly
        # probe the Mantis grippers as shoulders.
        _write_udev_rules(
            None if configured_axol == mantis_serial else configured_axol,
            None if configured_wheels == mantis_serial else configured_wheels,
            None if configured_chest == mantis_serial else configured_chest,
        )
    if mantis_serial:
        _configure_mantis(mantis_serial)
    elif mantis_reclassified:
        # The live Axol response overrode a stale Mantis pin. Leave its startup
        # assets harmlessly installed, but remove the serial-matching udev rule
        # so the adapter cannot be renamed back to Mantis on its next hotplug.
        _remove_pre_mantis_config()
        _write_udev_rules(None, profile=_MANTIS_PROFILE)
        _reload_udev()

    _apply_direct_jelly(direct_jelly)
    if hub_attached or arms.serials:
        _forget_direct_arms()
    elif direct_found:
        try:
            configure_direct(direct_left, direct_right)
        except ValueError as exc:
            _die(str(exc))

    identity = hub_serial or _arm_identity(arms)
    if identity:
        _pull_factory_calibration(identity)

    print()
    print("Setup complete.")
    if direct_found:
        print(f"  Left arm : {direct_left or 'off (no arm found)'}")
        print(f"  Right arm: {direct_right or 'off (no arm found)'}")
    if not direct_found and (hub_serial or arms.left):
        print(f"  Left arm : {_CAN_L}")
    if not direct_found and (hub_serial or arms.right):
        print(f"  Right arm: {_CAN_R}")
    on_computer = {
        name: f" (the computer's {kernel})"
        for name, (_p, kernel) in direct_jelly.items()
    }
    if wheels_serial or _CAN_B in direct_jelly:
        print(f"  Wheels   : {_CAN_B}{on_computer.get(_CAN_B, '')}")
    if chest_serial or _CAN_C in direct_jelly:
        print(f"  Chest    : {_CAN_C}{on_computer.get(_CAN_C, '')} (Jelly lift)")
    elif lift_on_wheel_bus:
        print(f"  Lift     : {_CAN_B} (Jelly lift shares the wheel bus)")
    if (Path("/sys/class/net") / _CAN_H).exists():
        print(f"  Head     : {_CAN_H} (pan and tilt motors, when a head is fitted)")
    if (
        hub_serial
        or arms.serials
        or wheels_serial
        or chest_serial
        or direct_found
        or direct_jelly
    ):
        print(f"  Startup  : {_CRON_SCRIPT} (runs at @reboot via root crontab)")
    if hub_serial or wheels_serial or chest_serial:
        print(
            f"  Hotplug  : {_AXOL_PROFILE.hotplug_unit} (re-runs the startup script "
            "whenever an adapter re-enumerates, e.g. after a mid-session USB drop)"
        )
        if _is_raspberry_pi_5():
            print(f"  Pi 5     : {_RP1_QUIRK_UNIT} (RP1 USB EMI-tolerance quirk)")
    if mantis_serial:
        print(f"  Mantis L : {_MANTIS_PROFILE.left}")
        print(f"  Mantis R : {_MANTIS_PROFILE.right}")
        print(
            f"  Mantis startup : {_MANTIS_PROFILE.cron_script} "
            "(runs at @reboot via root crontab)"
        )
