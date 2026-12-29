"""
axol provision

The single idempotent provisioning path for the pieces ``uv tool install`` /
``uv tool upgrade`` can't manage on their own:

* ``adb``           — Android Debug Bridge + the Oculus udev rule, for
                      streaming Quest controller poses over a USB
                      ``adb reverse`` tunnel (see :mod:`almond_axol.utils.adb`).
* ``zed.driver``    — replaces an outdated GMSL capture driver (ZED Box Duo
                      or Mini, ZED Link Duo, Advantech MIC-742) with the
                      pinned release (takes effect on the next reboot, see
                      below).
* ``zed.sdk``       — upgrades an older ZED SDK to the release pinned for
                      this L4T, once the driver is current.
* ``zed.install``   — the pyzed bindings (not on PyPI; needs the ZED SDK).
* calibration cache — group-shares ``/usr/local/zed/settings`` so calibration
                      files cached by the root service stay readable from the
                      operator's own ``axol serve`` / ``axol teleop`` and vice
                      versa (see :mod:`almond_axol.zed.calibration`).
* ``gst.install``   — the GStreamer + PyGObject ``appsink`` stack (PyGObject
                      builds against the system gobject-introspection and is
                      dropped on every ``uv tool upgrade``).
* ``gst.build-zed`` — the patched zedxonesrc/zedsrc plugins (sensor-accurate
                      PTS so collected images line up with joint samples).
* ``zed.depth-model`` — the ZED SDK's neural depth model optimized for this
                      GPU, which Teleop's 3D scene needs (a few minutes the
                      first time, a quick check after; see
                      :mod:`almond_axol.cli.zed.depth_model`).
* ``gyro.install``  — group access to the carrier board's BMI088 sampling
                      timer, Jelly heading hold's yaw reference (see
                      :mod:`almond_axol.robot.gyro`).
* ``servo.gpu``     — the visual servo's own environment with PyTorch's CUDA
                      build and SAM 3, on a Jetson Thor only unless
                      ``AXOL_SERVO_GPU=1`` asks for it (see
                      :mod:`almond_axol.cli.servo_gpu`).
* ``rt.install``    — the ``axol-rt`` realtime core binary (Rust toolchain
                      via rustup if needed; sources fetched at the installed
                      package's ref for tool installs), required by hardware
                      control (see :mod:`almond_axol.rt`).
* ``web.install``   — the control panel and VR app, built at the installed
                      commit for a git (main channel) install; release
                      wheels ship them prebuilt (see
                      :mod:`almond_axol.cli.web_install`).
* ``ik.warm``       — the IK solver's first compile for this robot's model
                      (Jelly if attached, else its saved mount), so the
                      first session after an update starts without the ~1 min
                      compile (see :mod:`almond_axol.teleop.warm`). Moves
                      nothing.
* shared install    — re-opens the hosted ``/opt/axol`` uv tool env to every
                      user after the root service's ``027`` umask rebuilt it
                      root-only, so ``axol`` keeps working from the operator's
                      own login (see :mod:`almond_axol.utils.shared_install`).
* CAN purge grant   — a ``sudoers.d`` drop-in letting a manual ``axol serve``
                      flap the CAN interfaces without a password when motor
                      power dies, so the e-stop's queued position commands
                      cannot replay on the next bring-up (see
                      :mod:`almond_axol.utils.can_purge`).
* rtprio grant      — a ``limits.d`` drop-in letting the operator's login run
                      the camera relay's capture chain ``SCHED_FIFO`` from a
                      manual ``axol serve`` (the systemd unit already has
                      ``LimitRTPRIO``); without it the relay silently runs
                      CFS and drops exposures under recording load (see
                      :mod:`almond_axol.utils.rtprio`).
* ``tracker.install`` — pinned libsurvive + Vive USB permissions for Mantis
                        Lighthouse tracking.
* host tuning       — the per-boot runtime tuning for the host it runs on
                      (:func:`tune_host`). On a Jetson (Orin NX, AGX Orin,
                      Thor): the max ``nvpmodel`` mode, engine + CPU clock
                      pins, the CAN interrupt steered onto a CAN core, and the
                      Argus daemon made ``SCHED_FIFO`` on the camera cores
                      (see :mod:`almond_axol.utils.jetson`). Nothing to tune on
                      a Raspberry Pi 5 or a workstation; it still logs the
                      core layout the loops will pin to.

The list above is by topic, not order. The run starts with the required
group (``rt.install``, then ``web.install``, ``ik.warm`` and the shared install
permissions), after which it prints :data:`REQUIRED_DONE_LINE`; then ``adb``
and the board and grant steps; then the optional camera, tracking and servo steps, some of which
take many minutes (a ZED SDK upgrade, a cold libsurvive build, the depth model,
the servo GPU environment); and the host tuning. Required first, so a caller's
timeout can only cut an optional step short, never leave new Python code next
to an old ``axol-rt``. Under a time limit (:func:`_optional_deadline`) an
optional step that would start too late is skipped and reported.

Both the hosted installer (``web/app/public/install``) and the ``axol serve``
self-updater (:mod:`almond_axol.serve.update`) run *this* command, so the set
of steps lives in exactly one place and can't drift between them. Plain
``axol provision`` keeps every step idempotent (each self-gates on the ZED SDK /
apt / NVENC), so it is safe to run on any host; a step that self-gates is not a
failure, but a step that fails to repair the host is reported and makes the
command exit non-zero once every other step has had its chance: 1 when the
required ``axol-rt`` core (or the CAN security migration) failed,
``OPTIONAL_STEPS_FAILED_EXIT`` (3) when only optional features did, and 0
with the failed steps on the last line when ``axol serve`` spawned it. The
installer and the self-updater still move onto the new release then; an
optional feature that will not build must not strand a host on old code. The
hosted installer and post-upgrade path pass ``--require-rt`` (accepted for
compatibility: the required control-core install already fails the command).

Some steps only take effect at boot (the ZED Box driver, a Jetson power mode
nvpmodel will only switch across a reboot); they record why in
:mod:`almond_axol.utils.reboot`. A clean operator run then **reboots the host**
itself. ``--no-reboot`` leaves the reboot pending for a caller that reboots at
its own safe point: the hosted installer (which finishes with
``--apply-reboot``) and the ``axol serve`` self-updater (which reboots only
while idle). A provision spawned by ``axol serve`` never reboots on its own,
whatever its flags -- older serve builds don't pass ``--no-reboot``, and a
reboot under a live robot session drops the arms' supervision. A failed run
never reboots; the pending marker survives until the reboot, so the retry
still does.

That tuning resets on every reboot, so ``axol provision --boot`` — the
tuning step alone, no installs and no update lock — is the systemd unit's
``ExecStartPre`` and re-applies it at each boot. An operator never runs a
second command: ``axol provision`` leaves the host fully set up now, and the
unit keeps it that way. ``axol jetson.setup`` is kept as an alias of
``--boot`` for units written by older installers.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from ..robot import gyro
from ..rt import install as rt_install
from ..utils import adb, affinity, can_purge, jetson, reboot, rtprio, shared_install
from ..utils.host_update_lock import (
    HOLDER_READY,
    HostUpdateLockError,
    host_update_lock,
)
from ..utils.state_files import privileged_service_active, spawned_by_serve
from ..utils.sudo import prime_sudo, run_root
from ..zed import calibration as zed_calibration
from . import servo_gpu, tracker_install, web_install
from .gst import build_zed as gst_build_zed
from .gst import install as gst_install
from .zed import depth_model as zed_depth_model
from .zed import driver as zed_driver
from .zed import install as zed_install
from .zed import sdk as zed_sdk

_logger = logging.getLogger(__name__)

# pyzed + the patched zed-gstreamer plugins need the ZED SDK headers; gating
# here keeps the no-SDK case quiet (zed.install otherwise hard-exits).
_ZED_SDK = Path("/usr/local/zed")

# Older releases generated these scripts below the operator-writable
# ``~/.almond`` tree, then installed root cron/systemd references to them.  Do
# not copy the scripts into the new privileged location: their bytes may have
# been edited after setup.  Provisioning removes only exact references to the
# known generated filenames; the next ``axol can.setup`` regenerates trusted
# root-owned copies under /etc/almond-axol/can.
_PRE_MANTIS_NAME = "u" + "mi"
_LEGACY_CAN_SCRIPT_NAMES = frozenset(
    {
        "startup.sh",
        "startup_mantis.sh",
        f"startup_{_PRE_MANTIS_NAME}.sh",
        "rp1-usb-quirk.sh",
    }
)
_LEGACY_CAN_UNIT_FILES = (
    Path("/etc/systemd/system/axol-can-up.service"),
    Path("/etc/systemd/system/axol-can-mantis-up.service"),
    Path(f"/etc/systemd/system/axol-can-{_PRE_MANTIS_NAME}-up.service"),
    Path("/etc/systemd/system/axol-rp1-usb-quirk.service"),
)


def _is_legacy_operator_can_script(value: str) -> bool:
    """Whether ``value`` is one exact historical ``~/.almond/can`` script."""
    path = Path(value)
    return bool(
        path.is_absolute()
        and path.name in _LEGACY_CAN_SCRIPT_NAMES
        and path.parent.name == "can"
        and path.parent.parent.name == ".almond"
    )


def _neutralize_legacy_can_root_execution() -> bool:
    """Remove root execution references to operator-writable CAN scripts.

    Returns ``True`` only when at least one reference was removed. Unrelated
    root cron lines and systemd units are preserved byte-for-byte.
    """
    replacement_crontab: str | None = None

    if shutil.which("crontab") is not None:
        # Force a stable diagnostic so the normal "root has no crontab" case
        # is distinguishable from a real inspection failure on localized
        # hosts.  Unknown failures remain fatal.
        current = run_root(["env", "LC_ALL=C", "crontab", "-l"])
        if current.returncode == 0:
            lines = (current.stdout or "").splitlines()
            kept: list[str] = []
            for line in lines:
                prefix = "@reboot "
                candidate = line[len(prefix) :] if line.startswith(prefix) else ""
                if candidate and _is_legacy_operator_can_script(candidate):
                    continue
                kept.append(line)
            if len(kept) != len(lines):
                replacement_crontab = "\n".join(kept)
                if kept:
                    replacement_crontab += "\n"
        elif "no crontab" not in (current.stderr or "").lower():
            detail = (current.stderr or "").strip() or f"exit {current.returncode}"
            raise RuntimeError(f"could not inspect root crontab: {detail}")

    unsafe_units: list[Path] = []
    exec_prefix = "ExecStart=/bin/bash "
    for unit_file in _LEGACY_CAN_UNIT_FILES:
        try:
            lines = unit_file.read_text().splitlines()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(f"could not inspect {unit_file}: {exc}") from exc
        unsafe = any(
            line.startswith(exec_prefix)
            and _is_legacy_operator_can_script(line[len(exec_prefix) :])
            for line in lines
        )
        if not unsafe:
            continue
        unsafe_units.append(unit_file)

    # Plan first, then prove every unsafe unit is stopped and disabled before
    # removing any scheduler reference.  In particular, never delete a unit
    # file while an attacker-modified legacy script may still be running: once
    # the definition is gone a failed stop is harder to retry or diagnose.
    for unit_file in unsafe_units:
        run_root(["systemctl", "stop", unit_file.name], check=True)
        run_root(["systemctl", "disable", unit_file.name], check=True)

    for unit_file in unsafe_units:
        run_root(["rm", "-f", str(unit_file)], check=True)
    if unsafe_units:
        run_root(["systemctl", "daemon-reload"], check=True)

    if replacement_crontab is not None:
        run_root(
            ["crontab", "-"],
            input_text=replacement_crontab,
            check=True,
        )

    scrubbed = bool(unsafe_units) or replacement_crontab is not None
    if scrubbed:
        print(
            "WARNING: Removed legacy root cron/systemd references to "
            "operator-writable CAN scripts. Run `axol can.setup` with "
            "the adapters attached to restore boot/hotplug CAN bring-up from "
            "root-owned /etc/almond-axol/can scripts."
        )
    return scrubbed


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``provision`` subcommand."""
    parser = subparsers.add_parser(
        "provision",
        help=(
            "Install/refresh the non-PyPI + system pieces "
            "(cameras, adb, Lighthouse tracking, board access, the operator's "
            "real-time scheduling grant, the axol-rt control core, and the "
            "control panel on a main-channel install), then "
            "apply this host's real-time tuning (Jetson clocks, CAN interrupt)."
        ),
    )
    parser.add_argument(
        "--boot",
        action="store_true",
        help=(
            "apply only the per-boot host tuning (Jetson clocks, CAN interrupt, "
            "camera daemon scheduling) — the systemd unit's ExecStartPre"
        ),
    )
    parser.add_argument(
        "--no-reboot",
        action="store_true",
        help=(
            "leave a required reboot pending instead of rebooting at the end "
            "(for callers that reboot at their own safe point)"
        ),
    )
    parser.add_argument(
        "--apply-reboot",
        action="store_true",
        help=(
            "provision nothing; reboot if an earlier --no-reboot run left a "
            "reboot pending (the installer's last step)"
        ),
    )
    parser.add_argument(
        "--require-rt",
        action="store_true",
        help=(
            "exit non-zero if the required axol-rt core cannot be installed "
            "(accepted for compatibility; every failed step already does)"
        ),
    )
    parser.set_defaults(func=run)


# The step whose failure must block a restart onto new code: without a working
# realtime core the robot cannot be driven at all. Every other step adds an
# optional feature (Lighthouse tracking, the patched camera plugins, ...).
_RT_STEP = "axol-rt realtime core (rt.install)"
REQUIRED_STEPS = frozenset({_RT_STEP})
# Exit code when every failed step was optional (the hosted installer then
# finishes with a warning). A provision spawned by `axol serve` exits 0
# instead; either way the last line starts with OPTIONAL_FAILURE_PREFIX.
OPTIONAL_STEPS_FAILED_EXIT = 3
OPTIONAL_FAILURE_PREFIX = "Optional provisioning steps failed: "
# Printed once the required steps succeeded, before the optional ones: from
# here `axol serve`'s updater gives the run a separate budget, and a timeout
# is a warning rather than a failed update (almond_axol.serve.update reads it).
REQUIRED_DONE_LINE = "Required provisioning steps finished."
# Seconds the caller allows the optional steps in all (set by the updater).
OPTIONAL_BUDGET_ENV = "AXOL_PROVISION_OPTIONAL_BUDGET_S"
# What an updater from an older release allows the whole run, when it sets no
# budget of its own.
_LEGACY_SERVE_TIMEOUT_S = 35 * 60.0
# An optional step does not start this close to the caller's limit.
_OPTIONAL_START_MARGIN_S = 5 * 60.0


def _optional_deadline(started: float) -> float | None:
    """When optional steps stop starting (monotonic), or ``None`` for no limit.

    The caller's :data:`OPTIONAL_BUDGET_ENV` counts from now (the end of the
    required steps). An older ``axol serve`` updater sets none and kills the
    whole run at :data:`_LEGACY_SERVE_TIMEOUT_S` from ``started``. An
    operator's or the installer's run has no limit.
    """
    raw = os.environ.get(OPTIONAL_BUDGET_ENV, "").strip()
    try:
        budget = float(raw) if raw else None
    except ValueError:
        budget = None
    if budget is not None and budget > 0:
        return time.monotonic() + budget - _OPTIONAL_START_MARGIN_S
    if spawned_by_serve():
        return started + _LEGACY_SERVE_TIMEOUT_S - _OPTIONAL_START_MARGIN_S
    return None


def _step(label: str, fn: Callable[[], object]) -> bool:
    """Run one step and report failure without preventing later repairs."""
    try:
        fn()
    except SystemExit as exc:  # a step (e.g. zed.install) may hard-exit on failure
        if exc.code not in (0, None):
            _logger.warning("provision: %s failed (exit %s)", label, exc.code)
            return False
    except Exception as exc:  # noqa: BLE001 - never let one step abort the rest
        _logger.warning("provision: %s failed: %s", label, exc)
        return False
    return True


_HOLDER_COMMAND = [sys.executable, "-m", "almond_axol.utils.host_update_lock"]


@contextlib.contextmanager
def _sudo_held_update_lock() -> Iterator[None]:
    """Own the root-only host update lock from an operator's terminal run.

    The hosted installer and the managed ``axol serve`` are root and take the
    lock directly. From a source checkout the steps must keep running as the
    operator — their ``uv``, download caches, and venv — so only a small
    holder process escalates. It prints a ready line once it owns the lock and
    releases it when this process closes the pipe (or exits).
    """
    if not prime_sudo():
        raise HostUpdateLockError(
            "the host update lock needs sudo; rerun from a terminal that can "
            "authorize it, or as root"
        )
    holder = subprocess.Popen(
        ["sudo", "-n", *_HOLDER_COMMAND],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdin is not None and holder.stdout is not None
    try:
        ready = holder.stdout.readline().strip()
        if ready != HOLDER_READY:
            raise HostUpdateLockError("the lock holder did not start")
        yield
    finally:
        holder.stdin.close()
        holder.wait()


def tune_host(*, interactive: bool = False) -> bool:
    """Apply the runtime tuning this host needs; it resets on every reboot.

    Decided by what the host exposes, never by a hard-coded board list: the
    Jetson steps self-gate on the L4T release file / Tegra devfreq nodes, the
    clock pins on whichever engine nodes exist (Orin's ``*.nvenc``/``*.gpu``,
    Thor's ``gpu-gpc-*``/``gpu-nvd-*``), and the interrupt / daemon placement
    on the online core count (:func:`affinity.core_groups`). The layout is
    logged *after* the power-mode step, which can online cores.

    Returns True when part of the tuning (the power mode) needs a reboot.
    """
    model = jetson.host_model() or "unknown board"
    reboot_needed = False
    if jetson._is_jetson():
        _logger.info("host: %s (Jetson) — applying the real-time tuning", model)
        reboot_needed = bool(jetson.pin_realtime_clocks(interactive=interactive))
    else:
        _logger.info("host: %s — no Jetson tuning to apply", model)
    _logger.info("core layout: %s", affinity.describe_layout())
    return reboot_needed


def run(args: object = None) -> None:
    """Run every provisioning step in order; each self-gates and is idempotent."""
    # Surface each step's INFO outcome (what was granted/installed, or already
    # in place) so a run at a customer site is verifiable from its output alone;
    # force=True in case an imported dependency already installed a handler.
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    if getattr(args, "boot", False):
        # Per-boot: nothing to install, nothing that rewrites the tool env, so
        # no update lock (a boot-time ExecStartPre must never wait on one).
        # Never reboots, and never records a reboot either: this runs at every
        # boot, so a request here could loop the host through reboots.
        tune_host(interactive=sys.stdin.isatty())
        return
    # Inside `axol serve` the updater decides when a reboot is safe (idle).
    auto_reboot = not getattr(args, "no_reboot", False) and not spawned_by_serve()
    if getattr(args, "apply_reboot", False):
        _reboot_if_pending(auto_reboot)
        return
    lock = host_update_lock if os.geteuid() == 0 else _sudo_held_update_lock
    try:
        with lock():
            _run_locked()
    except HostUpdateLockError as exc:
        raise SystemExit(f"Axol provisioning could not start: {exc}") from exc
    # After the lock is released: a clean run that left a reboot pending.
    _reboot_if_pending(auto_reboot)


def _reboot_if_pending(auto_reboot: bool) -> None:
    """Reboot for pending reasons, or say that one is still required."""
    reasons = reboot.pending()
    if not reasons:
        reboot.clear_attempt()
        return
    summary = "; ".join(reasons)
    if not auto_reboot:
        print(f"REBOOT REQUIRED: {summary}. Left pending for the caller.")
        return
    print(f"REBOOT REQUIRED: {summary}. Rebooting now.", flush=True)
    if not reboot.reboot_host(reasons):
        raise SystemExit(
            f"A reboot is still required ({summary}) after the last automatic "
            "reboot; not rebooting again. See the log above."
        )


# A cold IK compile is ~1 min on a Jetson; bound it so a wedged compile can't
# hold the update.
_IK_WARM_TIMEOUT_S = 10 * 60.0


def _warm_ik() -> None:
    """Run ``axol ik.warm`` in a fresh interpreter (see :mod:`..teleop.warm`)."""
    result = subprocess.run(
        [sys.executable, "-c", "from almond_axol.teleop.warm import run; run()"],
        timeout=_IK_WARM_TIMEOUT_S,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ik.warm exited with {result.returncode}")


def _run_locked() -> None:
    """Provision while the caller owns the host-wide mutation lock.

    The required steps run first (the ``axol-rt`` core, then the UI build and
    the IK precompile that the first session after an update needs), so slow
    optional steps (a ZED SDK upgrade, a cold libsurvive build, the depth
    model, the servo GPU environment) can never starve them inside a caller's
    timeout. :data:`REQUIRED_DONE_LINE` marks the end of that phase for
    ``axol serve``'s updater. Optional steps that would start after
    :func:`_optional_deadline` are left for the next run.
    """
    # Security migration, not a best-effort dependency: if inspection or
    # removal fails, abort provisioning rather than silently leaving a root
    # scheduler pointed at an operator-writable executable.
    _neutralize_legacy_can_root_execution()
    started = time.monotonic()

    failed: list[str] = []
    deferred: list[str] = []
    # An older release's updater ends the whole run after a fixed time and
    # then reports a failed update. What can take that long waits for the
    # first start of the new release, which repairs the host with no limit.
    hurried = spawned_by_serve() and not os.environ.get(OPTIONAL_BUDGET_ENV)
    deadline: float | None = None

    def step(label: str, fn: Callable[[], object]) -> None:
        if not _step(label, fn):
            failed.append(label)

    def optional(label: str, fn: Callable[[], object], *, long: bool = False) -> None:
        if long and hurried:
            deferred.append(label)
            return
        if deadline is not None and time.monotonic() > deadline:
            _logger.warning("provision: %s not started: out of time", label)
            deferred.append(label)
            return
        step(label, fn)

    # The required axol-rt hardware control core: rustup toolchain if needed,
    # then build from the in-repo crate (dev checkout) or from the sources
    # at the installed package's exact ref (tool installs). Like every other
    # step it is reported rather than aborting the run, and any failure makes
    # the command exit non-zero below. First, so it matches the Python that
    # was just installed whatever happens to the slower steps below.
    step(_RT_STEP, rt_install.run)
    # The control panel + VR app for a git (main channel) install, whose wheel
    # has no prebuilt UI. A no-op for release installs. Optional: without it
    # the host still serves the API, and the hosted UI drives it.
    step("control panel build (web.install)", web_install.run)
    # The IK's first compile for this robot's model (~1 min on a Jetson),
    # done now rather than while the operator waits for the first session
    # after the update. In its own process: the IK's XLA flags must be set
    # before the backend starts, and the compilation cache keys on them.
    step("IK solver precompile (ik.warm)", _warm_ik)
    # Re-open the tool env the reinstall just rebuilt under serve's 027 umask
    # now, so the operator's own `axol` works even if a slow step below is
    # cut short. Again at the end, after the steps that write into it.
    step("shared install permissions", shared_install.share)
    if not any(label in REQUIRED_STEPS for label in failed):
        print(REQUIRED_DONE_LINE, flush=True)
    deadline = _optional_deadline(started)

    # adb + the Oculus udev rule (which hands the headset to the `dialout`
    # group operators already have, so adb needs no extra group or re-login)
    # and adds the operator to that group — for streaming Quest controller
    # poses over a USB `adb reverse` tunnel (avoids WiFi latency). Self-gates
    # on apt-get.
    step("adb (Quest-over-USB)", adb.install)
    # Group access to the board IMU's sampling timer, so teleop can start the
    # Jelly's yaw reference without root. Self-gates on the driver's presence.
    step("board IMU (gyro.install)", gyro.install)
    # Persistent rtprio allowance for the operator's login, so a manual
    # `axol serve` can run the camera relay's capture chain SCHED_FIFO like
    # the systemd unit does (LimitRTPRIO). Applies at the next login.
    step("rtprio grant (utils.rtprio)", rtprio.install)
    # Passwordless escalation for the one privileged thing a running session
    # must do on its own: flapping a CAN interface whose TX queue stalled
    # because motor power died. Without it a manual `axol serve` cannot purge,
    # and the e-stop's queued commands replay on the next enable.
    step("CAN e-stop purge grant (utils.can_purge)", can_purge.install)
    # Optional, and some slow (each is bounded by its own timeout): from here
    # on a step does not start once the caller's time is up.
    # A cold libsurvive build is the slowest of them.
    optional("Lighthouse tracking (tracker.install)", tracker_install.run)
    # ZED Box units (Duo and Mini) ship with whatever GMSL capture driver was
    # current at flash time, and the ZED SDK needs a matching one; replace an
    # outdated driver with the pinned release. Self-gates on a Stereolabs
    # driver package being present (ensure_driver, not run: a *quiet* no-op everywhere
    # else) and never reboots — the new kernel driver loads on the next reboot,
    # so it just prints a notice.
    optional("ZED Box camera driver (zed.driver)", zed_driver.ensure_driver)
    # The ZED SDK release paired with that driver, only once the driver is
    # current. Before the pyzed and plugin steps, which rebuild for it.
    optional("ZED SDK (zed.sdk)", zed_sdk.ensure, long=True)
    have_sdk = _ZED_SDK.exists()
    if have_sdk:
        optional("pyzed (zed.install)", zed_install.run)
        # The SDK caches each camera's calibration under /usr/local/zed/settings
        # as whichever account opens it first. The hosted service is root, so
        # without this the operator's own `axol serve` / `axol teleop` can't
        # read (or refresh) those files and every camera open fails with
        # CALIBRATION FILE NOT AVAILABLE. Group-share the cache and make the
        # directory setgid so files created later inherit the group too.
        step("ZED calibration cache sharing", zed_calibration.share_calibration_files)
    else:
        print("No ZED SDK at /usr/local/zed; skipping pyzed + zed-gstreamer build.")
    optional("GStreamer + PyGObject (gst.install)", gst_install.run)
    if have_sdk:
        optional("patched zed-gstreamer plugins (gst.build-zed)", gst_build_zed.run)
        # The 3D scene's neural depth model, optimized for this GPU. Minutes
        # the first time, then a file check; without it the scene reports the
        # model isn't prepared.
        optional(
            "ZED neural depth model (zed.depth-model)",
            zed_depth_model.ensure,
            long=True,
        )
    # The visual servo's GPU environment on a Jetson Thor: PyTorch's CUDA
    # build and SAM 3, apart from the tool env (serve keeps its CPU torch
    # next to the ZED pipelines). Self-gates on the Thor; a quick check
    # after the first build.
    optional("visual servo GPU environment (servo.gpu)", servo_gpu.run, long=True)
    # After every step that writes into the tool env (pyzed, PyGObject) and
    # after the reinstall a self-update just ran under serve's 027 umask:
    # without it the operator's own `axol` fails with "command not found".
    step("shared install permissions", shared_install.share)
    # Last, so the Argus daemon and CAN interfaces the earlier steps may have
    # (re)installed exist, and so this run leaves the host tuned now rather
    # than at its next boot. The same step is the unit's per-boot hook.
    #
    # Not from inside `axol serve` (the self-updater's post-upgrade pass and
    # its startup heal): those can overlap a robot session, and moving the
    # camera daemon or switching the power mode under a live session is what
    # the boot hook exists to avoid. They need not tune anyway — the update
    # ends in a service restart and the heal follows one, and axol.service's
    # ExecStartPre tunes the host before serve starts every time.
    if privileged_service_active():
        _logger.info(
            "host tuning: left to axol.service's ExecStartPre (runs before "
            "serve starts, including on the restart an update ends with)"
        )
    else:

        def tune() -> None:
            if tune_host(interactive=sys.stdin.isatty()):
                reboot.request("Jetson maximum power mode")

        step("host tuning (Jetson clocks, CAN interrupt, camera daemon)", tune)

    failed = list(dict.fromkeys(failed))
    if not failed and not deferred:
        return
    # Never reboot a half-provisioned host; the pending marker outlives
    # this run, so the retry reboots once everything succeeds.
    pending = (
        " A reboot is also pending; the successful retry performs it."
        if reboot.pending()
        else ""
    )
    if any(label in REQUIRED_STEPS for label in failed):
        raise SystemExit(
            "Provisioning failed for: "
            + ", ".join(failed)
            + ". See the log above, repair the host, and retry."
            + pending
        )
    # Only optional features are missing: say so on the last line, which
    # the self-updater surfaces as a warning.
    names = failed + [f"{label} (not started, out of time)" for label in deferred]
    advice = (
        " See the log above, repair the host, and re-run `sudo axol provision`."
        if failed
        else " Run `sudo axol provision` to finish them, or restart Axol."
    )
    print(
        OPTIONAL_FAILURE_PREFIX
        + ", ".join(names)
        + ". Axol runs without them."
        + advice
        + pending,
        file=sys.stderr,
        flush=True,
    )
    # Every released self-updater treats any non-zero exit as a failed
    # update and stays on the old code, retry after retry, over a step
    # that may never build on this host. Inside serve, report and succeed.
    if spawned_by_serve():
        return
    raise SystemExit(OPTIONAL_STEPS_FAILED_EXIT)
