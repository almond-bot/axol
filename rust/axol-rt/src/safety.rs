//! Shared SocketCAN transmit-stall protection.
//!
//! A powered-off Axol bus cannot ACK frames. How that surfaces depends on the
//! arm hub's firmware:
//!
//! - **Hub firmware 2.01+** drops a frame nothing ACKs within 50 ms and
//!   reports it as a `CAN_ERR_ACK` error frame. The TX queue never backs up;
//!   a socket that asked for the reports ([`CanSock::watch_ack_errors`])
//!   sees [`SendOutcome::Unacked`]. Nothing is left queued anywhere, so
//!   there is nothing to purge.
//! - **Older hubs** (and other adapters) back up instead: Linux fills the
//!   interface TX queue and returns `ENOBUFS`, and frames already accepted
//!   can replay when power returns — [`SendOutcome::Stalled`], after which
//!   the caller purges ([`purge_tx_queue`]).
//!
//! Every Rust CAN owner uses this module so both realtime control and
//! maintenance traffic stop identically.

use crate::can::CanSock;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const STALL_DETECT: Duration = Duration::from_secs(1);

/// The report for [`SendOutcome::Unacked`], after the interface name. Python
/// recognises a dead bus by this text (`almond_axol.motor.bus.is_stall_report`)
/// as it does `TX queue stalled`.
pub const NO_ACK_REPORT: &str =
    "bus dead — the hub reports no node ACKing frames (e-stop / motors unpowered?)";
const PURGE_DEDUPE: Duration = Duration::from_secs(3);
static LAST_PURGE: Mutex<Option<Instant>> = Mutex::new(None);

/// The provisioned bring-up script — `almond_axol.constants.CAN_BRINGUP_SCRIPT`.
/// Root-owned and outside the operator-writable state tree, which is why
/// `axol provision` grants the purge a NOPASSWD sudo rule for exactly this
/// path (`almond_axol.utils.can_purge`).
const BRINGUP_SCRIPT: &str = "/etc/almond-axol/can/startup.sh";
/// Where `axol can.setup` wrote the same script before the move to
/// `/etc`. Still honoured so a purge works on a robot that has not been
/// re-provisioned yet; `axol provision` deletes the root references to it.
const LEGACY_BRINGUP_SCRIPT: &str = ".almond/can/startup.sh";
/// The arm hub's USB reset — `almond_axol.constants.CAN_RESET_SCRIPT`. The
/// hub firmware keeps the frames it already accepted (up to the driver's 10
/// in flight per channel) through a link down/up and transmits them on the
/// next open, so on the arm buses a flap only defers the replay; this script
/// resets the device, then runs the bring-up script. Same grant as above.
const RESET_SCRIPT: &str = "/etc/almond-axol/can/reset_adapter.sh";
/// The two channels of the arm hub (`CAN_LEFT` / `CAN_RIGHT` in
/// `almond_axol.constants`), the only interfaces the reset script covers.
const ARM_HUB_IFACES: [&str; 2] = ["can_alm_axol_l", "can_alm_axol_r"];

/// The Mantis rig's channels (`CAN_MANTIS_LEFT` / `CAN_MANTIS_RIGHT`): the
/// same dual-channel hub as the arms, so the same no-ACK reports.
const MANTIS_HUB_IFACES: [&str; 2] = ["can_mantis_l", "can_mantis_r"];

/// The Jelly wheel and chest buses (`CAN_BASE` / `CAN_CHEST`).
const SINGLE_BUS_IFACES: [&str; 2] = ["can_alm_axol_b", "can_alm_axol_c"];

/// Arm buses on direct CAN interfaces — `almond_axol.constants.CAN_DIRECT_LIST`,
/// one interface name per line. The bring-up script configures every name
/// listed here, so a purge may flap them through it.
const DIRECT_LIST: &str = "/etc/almond-axol/can/direct_interfaces";

/// Whether `iface` is a dual-channel hub channel (arm or Mantis), whose
/// no-ACK reports mean the motors lost power ([`CanSock::watch_ack_errors`]).
/// The Jelly wheel and chest buses run on CANable (candleLight) adapters,
/// which report every unACKed attempt, including one the controller then
/// retransmits fine: on the wheel bus the lift shares, one such report killed
/// the lift's proxy mid-teleop while the wheels kept driving.
pub fn reports_no_ack(iface: &str) -> bool {
    ARM_HUB_IFACES.contains(&iface) || MANTIS_HUB_IFACES.contains(&iface)
}

fn is_tx_full(err: &io::Error) -> bool {
    matches!(err.raw_os_error(), Some(libc::ENOBUFS) | Some(libc::EAGAIN))
        || err.kind() == io::ErrorKind::WouldBlock
}

pub enum SendOutcome {
    Sent,
    /// Transient congestion: this frame was dropped.
    Dropped,
    /// Nothing has ACKed frames for `STALL_DETECT`: the TX queue is full of
    /// frames that would replay on re-power, so the caller purges it.
    Stalled,
    /// The adapter reported a transmission nothing ACKed (hub firmware
    /// 2.01+, see [`CanSock::watch_ack_errors`]): the bus is dead, but the hub
    /// dropped the frame instead of holding it, so nothing needs purging.
    Unacked,
}

pub fn guarded_send(
    sock: &CanSock,
    id: u16,
    data: &[u8],
    enobufs_since: &mut Option<Instant>,
) -> io::Result<SendOutcome> {
    // Latched by any receive on this socket. Checked before sending: a frame
    // sent now would go out the moment power returns, which is what a dead
    // bus must not do.
    if sock.saw_ack_error() {
        return Ok(SendOutcome::Unacked);
    }
    match sock.send(id, data) {
        Ok(()) => {
            *enobufs_since = None;
            Ok(SendOutcome::Sent)
        }
        Err(err) if is_tx_full(&err) => {
            let now = Instant::now();
            match *enobufs_since {
                None => {
                    *enobufs_since = Some(now);
                    Ok(SendOutcome::Dropped)
                }
                Some(t) if now.duration_since(t) >= STALL_DETECT => Ok(SendOutcome::Stalled),
                Some(_) => Ok(SendOutcome::Dropped),
            }
        }
        Err(err) => Err(err),
    }
}

fn run_root(args: &[&str]) -> io::Result<std::process::ExitStatus> {
    let mut cmd = if unsafe { libc::geteuid() } == 0 {
        let mut c = std::process::Command::new(args[0]);
        c.args(&args[1..]);
        c
    } else {
        let mut c = std::process::Command::new("sudo");
        c.arg("-n").args(args);
        c
    };
    cmd.stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
}

/// The bring-up script to flap with, provisioned location first.
///
/// Split out from [`purge_tx_queue`] so the preference order is testable: a
/// core running as root under systemd has `HOME=/root` and a manual run has
/// the operator's, so keying only off `$HOME` (as this did) missed the
/// script on every provisioned robot and silently fell back to the
/// single-interface flap below.
fn bringup_script_in(provisioned: &Path, home: Option<&Path>) -> Option<PathBuf> {
    if provisioned.is_file() {
        return Some(provisioned.to_path_buf());
    }
    home.map(|h| h.join(LEGACY_BRINGUP_SCRIPT))
        .filter(|p| p.is_file())
}

/// Whether running the bring-up script flaps `iface`.
///
/// The named profile interfaces keep the script as before. Any other name
/// (a direct interface such as `can0`) only counts when it is listed in
/// `direct_list`: the script never touches an unlisted interface, so running
/// it would report a purge that left the queue full.
fn script_flaps(iface: &str, direct_list: &Path) -> bool {
    if ARM_HUB_IFACES.contains(&iface)
        || MANTIS_HUB_IFACES.contains(&iface)
        || SINGLE_BUS_IFACES.contains(&iface)
    {
        return true;
    }
    std::fs::read_to_string(direct_list)
        .map(|text| text.lines().any(|line| line.trim() == iface))
        .unwrap_or(false)
}

fn bringup_script() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    bringup_script_in(Path::new(BRINGUP_SCRIPT), home.as_deref())
}

/// Drop frames queued behind a dead bus.
///
/// On an arm-hub channel, USB-reset the hub first (`RESET_SCRIPT`): a flap
/// clears the kernel's queue but not the frames the hub firmware already
/// holds, which it transmits on the next open. Otherwise, or when the reset
/// cannot run, flap the interface — preferring the installed bring-up script
/// because the dual-channel adapter is most reliable when both channels are
/// flapped together. A direct interface the script does not configure is
/// flapped on its own ([`script_flaps`]). A purge performed
/// for the other arm within the last three seconds counts for this arm too.
///
/// Returns false when the flap could not be run at all — most often because
/// escalation failed: `run_root` uses `sudo -n`, so an operator account
/// without the provisioned NOPASSWD rule (and without a cached credential)
/// cannot purge. The callers say so in their stall report, and the next
/// session's bring-up refuses to enable into a queue that is still poisoned
/// (`almond_axol.cli.can.setup.purge_stale_tx`).
pub fn purge_tx_queue(iface: &str) -> bool {
    let mut last = LAST_PURGE.lock().unwrap();
    let reset = reset_script_for(iface, Path::new(RESET_SCRIPT));
    let script = bringup_script().filter(|_| script_flaps(iface, Path::new(DIRECT_LIST)));
    if (reset.is_some() || script.is_some()) && last.is_some_and(|t| t.elapsed() < PURGE_DEDUPE) {
        return true;
    }
    if let Some(path) = &reset {
        // Falls through to the flap when the reset cannot run — most often a
        // robot whose sudo grant predates the script (`axol provision`).
        if run_root(&["bash", &path.to_string_lossy()]).is_ok_and(|st| st.success()) {
            *last = Some(Instant::now());
            return true;
        }
    }
    let result = match &script {
        Some(path) => run_root(&["bash", &path.to_string_lossy()]),
        None => run_root(&["ip", "link", "set", iface, "down"]).and_then(|st| {
            if st.success() {
                run_root(&["ip", "link", "set", iface, "up"])
            } else {
                Ok(st)
            }
        }),
    };
    match result {
        Ok(st) if st.success() => {
            *last = Some(Instant::now());
            true
        }
        _ => false,
    }
}

/// The reset script to purge `iface` with: only for an arm-hub channel, and
/// only once `axol can.setup` has installed it. Split out for the tests.
fn reset_script_for(iface: &str, provisioned: &Path) -> Option<PathBuf> {
    (ARM_HUB_IFACES.contains(&iface) && provisioned.is_file()).then(|| provisioned.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unique scratch directory; the crate has no dev-dependencies.
    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "axol-rt-safety-{}-{tag}-{:?}",
            std::process::id(),
            std::thread::current().id(),
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".almond/can")).unwrap();
        dir
    }

    #[test]
    fn prefers_the_provisioned_script_over_the_operator_copy() {
        // The bug this guards: keying only off $HOME found the legacy copy on
        // an un-provisioned robot and *nothing* on a provisioned one, so every
        // e-stop purge fell back to the single-interface flap that wedges the
        // dual-channel adapter's RX path.
        let dir = scratch("both");
        let provisioned = dir.join("etc-startup.sh");
        std::fs::write(&provisioned, "#!/bin/bash\n").unwrap();
        std::fs::write(dir.join(LEGACY_BRINGUP_SCRIPT), "#!/bin/bash\n").unwrap();
        assert_eq!(
            bringup_script_in(&provisioned, Some(&dir)),
            Some(provisioned)
        );
    }

    #[test]
    fn falls_back_to_the_operator_copy_before_provisioning() {
        let dir = scratch("legacy");
        let legacy = dir.join(LEGACY_BRINGUP_SCRIPT);
        std::fs::write(&legacy, "#!/bin/bash\n").unwrap();
        assert_eq!(
            bringup_script_in(&dir.join("absent.sh"), Some(&dir)),
            Some(legacy)
        );
    }

    #[test]
    fn no_script_anywhere_leaves_the_ip_link_fallback() {
        let dir = scratch("none");
        assert_eq!(bringup_script_in(&dir.join("absent.sh"), Some(&dir)), None);
        assert_eq!(bringup_script_in(&dir.join("absent.sh"), None), None);
    }

    #[test]
    fn arm_hub_channels_purge_with_the_usb_reset() {
        let dir = scratch("reset");
        let reset = dir.join("reset_adapter.sh");
        std::fs::write(&reset, "#!/bin/bash\n").unwrap();
        for iface in ARM_HUB_IFACES {
            assert_eq!(reset_script_for(iface, &reset), Some(reset.clone()));
        }
    }

    #[test]
    fn only_hub_channels_trust_no_ack_reports() {
        for iface in ARM_HUB_IFACES.into_iter().chain(MANTIS_HUB_IFACES) {
            assert!(reports_no_ack(iface));
        }
        // CANable adapters: the Jelly wheel bus (shared with the lift) and
        // the chest bus.
        assert!(!reports_no_ack("can_alm_axol_b"));
        assert!(!reports_no_ack("can_alm_axol_c"));
    }

    #[test]
    fn script_flaps_profile_buses_and_listed_direct_interfaces_only() {
        let dir = scratch("direct");
        let list = dir.join("direct_interfaces");
        for iface in ARM_HUB_IFACES
            .into_iter()
            .chain(MANTIS_HUB_IFACES)
            .chain(SINGLE_BUS_IFACES)
        {
            assert!(script_flaps(iface, &list));
        }
        // No list: a direct interface is flapped on its own, never by a
        // script that would leave its queue full and report success.
        assert!(!script_flaps("can0", &list));
        std::fs::write(&list, "# comment\ncan0\n  can1  \n").unwrap();
        assert!(script_flaps("can0", &list));
        assert!(script_flaps("can1", &list));
        assert!(!script_flaps("can2", &list));
        assert!(!script_flaps("can", &list));
    }

    #[test]
    fn other_buses_and_unset_up_hosts_keep_the_flap() {
        // The wheel/chest adapters are single-channel and not the hub; a
        // reset of the hub for their stall would drop a healthy arm session.
        let dir = scratch("noreset");
        let reset = dir.join("reset_adapter.sh");
        std::fs::write(&reset, "#!/bin/bash\n").unwrap();
        assert_eq!(reset_script_for("can_alm_axol_b", &reset), None);
        assert_eq!(reset_script_for("can0", &reset), None);
        assert_eq!(
            reset_script_for("can_alm_axol_l", &dir.join("absent.sh")),
            None
        );
    }
}
