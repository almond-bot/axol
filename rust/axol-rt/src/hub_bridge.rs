//! `axol-rt hub-bridge`: the buses of an Almond CAN Hub rev 2 as local vcan
//! interfaces.
//!
//! The rev 2 hub carries its four CAN buses over Ethernet (UDP, formats in
//! [`crate::hub_proto`]). Everything in axol that talks CAN (`serve`,
//! `proxy`, `jelly`, python-can) opens raw SocketCAN sockets on interfaces
//! named like `can_alm_axol_l`. This bridge makes each hub bus such an
//! interface, a vcan, so none of them has to change: a frame a local socket
//! writes to the vcan goes to the hub, a frame the hub sends is written to
//! the vcan, error frames included.
//!
//! One process per hub, run as a root service:
//!
//! 1. Make sure each vcan exists with the right MTU and is up. Interfaces
//!    are never deleted: consumers keep their sockets across bridge restarts.
//! 2. INFO, once: log serial + firmware, refuse anything but a rev 2 hub
//!    speaking control protocol version 1.
//! 3. OPEN every bus, naming the local UDP port its frames go to. An open
//!    bus is bridged and terminated by the hub.
//! 4. Forward both ways and send KEEPALIVE every 250 ms. A bus the hub no
//!    longer lists as ours, or a hub that stops answering, is re-opened with
//!    backoff (200 ms doubling to 2 s).
//! 5. SIGTERM / SIGINT: CLOSE every bus (hub: listen-only, termination off),
//!    exit 0.
//!
//! The hub releases a bus by itself when its owner sends nothing for the
//! lease (1 s by default), so a `kill -9` or a dead host never leaves a bus
//! terminated and driven by nobody.
//!
//! Single thread, one `ppoll` over every fd. SIGTERM / SIGINT are blocked
//! except inside `ppoll`, so a signal cannot slip in between the stop-flag
//! check and the wait. Logging is one stderr line (journald) per state
//! change, never per frame. Each state change also rewrites the status file
//! `<status-dir>/hub-bridge-<serial>.json` that the Python side reads.

use crate::hub_proto::{
    self as hp, BusStatus, CanFrame, CnlReader, CnlWriter, Info, Op, OpenParams,
};
use std::ffi::CString;
use std::fs;
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddrV4, UdpSocket};
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const USAGE: &str =
    "usage: axol-rt hub-bridge --hub <ipv4> --bus <n>=<iface> [--bus <n>=<iface> ...]
                          [--fd] [--bitrate 1000000] [--data-bitrate 5000000]
                          [--lease-ms 1000] [--status-dir /run/almond-axol]";

/// What `hubctl.py` sends: four keep-alives per default lease.
const KEEPALIVE_INTERVAL: Duration = Duration::from_millis(250);
/// First re-OPEN delay after a failure; doubles up to [`RETRY_CAP`].
const RETRY_FIRST: Duration = Duration::from_millis(200);
const RETRY_CAP: Duration = Duration::from_secs(2);
/// The hub answers OPEN once the controller is on the bus, at most 400 ms
/// after the request (`OPEN_REPLY_TIMEOUT_US`); allow for the network.
const OPEN_TIMEOUT: Duration = Duration::from_millis(1000);
/// Per CLOSE attempt at shutdown (two attempts).
const CLOSE_TIMEOUT: Duration = Duration::from_millis(300);
/// Per INFO attempt at start-up; INFO is retried until the hub answers.
const INFO_TIMEOUT: Duration = Duration::from_millis(1000);
/// Longest `ppoll` wait, so a stop flag set by another thread (tests) is
/// seen promptly. Signals interrupt the wait directly.
const MAX_WAIT: Duration = Duration::from_millis(100);
/// Frames read from one vcan per wakeup, and datagrams read from one data
/// socket: bounded so one busy direction cannot starve the others.
const MAX_FRAMES_PER_WAKEUP: usize = 256;
const MAX_DATAGRAMS_PER_WAKEUP: usize = 64;
const DEFAULT_STATUS_DIR: &str = "/run/almond-axol";
/// vcan MTUs: `CANFD_MTU` lets local sockets send FD frames, `CAN_MTU` does not.
const MTU_FD: u32 = 72;
const MTU_CLASSIC: u32 = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub hub: Ipv4Addr,
    /// (hub bus number, local vcan name)
    pub buses: Vec<(u8, String)>,
    pub fd: bool,
    pub bitrate: u32,
    pub data_bitrate: u32,
    pub lease_ms: u16,
    pub status_dir: PathBuf,
    /// The hub's control port; only tests point it elsewhere.
    pub ctrl_port: u16,
}

/// Parse the subcommand's arguments (everything after `hub-bridge`).
pub fn parse_args(args: &[String]) -> Result<Config, String> {
    let mut hub = None;
    let mut buses: Vec<(u8, String)> = Vec::new();
    let mut cfg = Config {
        hub: Ipv4Addr::UNSPECIFIED,
        buses: Vec::new(),
        fd: false,
        bitrate: 1_000_000,
        data_bitrate: 5_000_000,
        lease_ms: 1000,
        status_dir: PathBuf::from(DEFAULT_STATUS_DIR),
        ctrl_port: hp::CTRL_PORT,
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let mut value = || iter.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--hub" => {
                let v = value()?;
                hub = Some(
                    v.parse::<Ipv4Addr>()
                        .map_err(|_| format!("--hub {v}: not an IPv4 address"))?,
                );
            }
            "--bus" => buses.push(parse_bus(value()?)?),
            "--fd" => cfg.fd = true,
            "--bitrate" => cfg.bitrate = number(value()?, "--bitrate")?,
            "--data-bitrate" => cfg.data_bitrate = number(value()?, "--data-bitrate")?,
            "--lease-ms" => cfg.lease_ms = number(value()?, "--lease-ms")?,
            "--status-dir" => cfg.status_dir = PathBuf::from(value()?),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    cfg.hub = hub.ok_or("--hub <ipv4> is required")?;
    if buses.is_empty() {
        return Err("at least one --bus <n>=<iface> is required".into());
    }
    for (i, (bus, iface)) in buses.iter().enumerate() {
        if buses[..i].iter().any(|(b, _)| b == bus) {
            return Err(format!("bus {bus} given twice"));
        }
        if buses[..i].iter().any(|(_, f)| f == iface) {
            return Err(format!("interface {iface} given twice"));
        }
    }
    // Two keep-alives must fit in a lease, or one lost datagram drops the bus.
    if cfg.lease_ms < 2 * KEEPALIVE_INTERVAL.as_millis() as u16 {
        return Err(format!(
            "--lease-ms must be at least {}",
            2 * KEEPALIVE_INTERVAL.as_millis()
        ));
    }
    cfg.buses = buses;
    Ok(cfg)
}

fn parse_bus(spec: &str) -> Result<(u8, String), String> {
    let (bus, iface) = spec
        .split_once('=')
        .ok_or_else(|| format!("--bus {spec}: expected <n>=<iface>, e.g. 0=can_alm_axol_l"))?;
    let bus: u8 = bus
        .parse()
        .map_err(|_| format!("--bus {spec}: bad bus number"))?;
    if bus >= 8 {
        return Err(format!("--bus {spec}: bus numbers are 0..3"));
    }
    // IFNAMSIZ is 16 including the terminator.
    let valid = !iface.is_empty()
        && iface.len() <= 15
        && iface
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-' || c == b'.');
    if !valid {
        return Err(format!("--bus {spec}: bad interface name"));
    }
    Ok((bus, iface.to_string()))
}

fn number<T: std::str::FromStr>(value: &str, flag: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} {value}: not a valid number"))
}

fn log(message: &str) {
    eprintln!("hub-bridge: {message}");
}

fn other_error(message: String) -> io::Error {
    io::Error::other(message)
}

static SIGNAL_STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    SIGNAL_STOP.store(true, Ordering::SeqCst);
}

/// Run the bridge until SIGTERM / SIGINT; `Err` on a fatal error (the hub is
/// not a rev 2 hub, a bus cannot be opened with these settings, an
/// interface vanished).
pub fn run(cfg: &Config) -> io::Result<()> {
    let mtu = if cfg.fd { MTU_FD } else { MTU_CLASSIC };
    // Before the signal mask changes: `ip` inherits it.
    for (_, iface) in &cfg.buses {
        ensure_vcan(iface, mtu)?;
    }
    SIGNAL_STOP.store(false, Ordering::SeqCst);
    let sigmask = install_signal_handlers()?;
    bridge(cfg, &SIGNAL_STOP, Some(sigmask))
}

/// Everything after interface setup: INFO, then forward until `stop`.
/// `sigmask` is the mask `ppoll` waits with (`None`: leave the mask alone).
fn bridge(cfg: &Config, stop: &AtomicBool, sigmask: Option<libc::sigset_t>) -> io::Result<()> {
    let ctrl = UdpSocket::bind("0.0.0.0:0")?;
    ctrl.set_nonblocking(true)?;
    let hub_ctrl = SocketAddrV4::new(cfg.hub, cfg.ctrl_port);
    let Some(info) = wait_for_info(&ctrl, hub_ctrl, stop, sigmask.as_ref())? else {
        return Ok(());
    };
    check_buses(&info, cfg)?;
    log(&format!(
        "hub {} is an Almond CAN Hub rev {}, serial {}, firmware {}",
        cfg.hub,
        info.hw_revision,
        info.serial(),
        info.firmware()
    ));
    let mut bridge = Bridge::new(cfg, stop, sigmask, ctrl, hub_ctrl, info)?;
    let result = bridge.serve();
    bridge.shutdown();
    result
}

// --- start-up ----------------------------------------------------------------

/// Ask the hub who it is until it answers (or `stop`). A hub that is not
/// there yet is waited for: the vcans already exist, so consumers can start.
fn wait_for_info(
    ctrl: &UdpSocket,
    hub: SocketAddrV4,
    stop: &AtomicBool,
    sigmask: Option<&libc::sigset_t>,
) -> io::Result<Option<Info>> {
    let mut seq: u16 = 1;
    let mut warned = false;
    let mut buf = [0u8; 512];
    loop {
        if stop.load(Ordering::SeqCst) {
            return Ok(None);
        }
        let _ = ctrl.send_to(&hp::request(Op::Info, seq, 0, &[]), hub);
        let deadline = Instant::now() + INFO_TIMEOUT;
        while Instant::now() < deadline && !stop.load(Ordering::SeqCst) {
            let mut pfd = [pollfd(ctrl.as_raw_fd())];
            poll(
                &mut pfd,
                deadline
                    .saturating_duration_since(Instant::now())
                    .min(MAX_WAIT),
                sigmask,
            )?;
            while let Some(n) = recv_from_hub(ctrl, &mut buf, *hub.ip()) {
                match hp::parse_reply(&buf[..n]) {
                    Some(reply) if reply.op == Op::Info && reply.seq == seq => {
                        return check_info(&reply, hub).map(Some);
                    }
                    _ => {}
                }
            }
        }
        if !warned {
            log(&format!("no answer from the hub at {hub}; still trying"));
            warned = true;
        }
        seq = seq.wrapping_add(1);
    }
}

/// Refuse a hub this bridge does not understand. The hub echoes the request
/// header, so a hub speaking another control protocol version answers with
/// "bad parameter" rather than with its own version number.
fn check_info(reply: &hp::Reply<'_>, hub: SocketAddrV4) -> io::Result<Info> {
    let ip = hub.ip();
    if reply.version != hp::CTRL_VERSION {
        return Err(other_error(format!(
            "hub at {ip} speaks control protocol version {}, this bridge speaks {}",
            reply.version,
            hp::CTRL_VERSION
        )));
    }
    if reply.status == hp::STATUS_BAD_PARAM {
        return Err(other_error(format!(
            "hub at {ip} refused INFO (bad parameter): it speaks a different control protocol \
             version than this bridge ({})",
            hp::CTRL_VERSION
        )));
    }
    if reply.status != hp::STATUS_OK {
        return Err(other_error(format!(
            "hub at {ip} refused INFO: {}",
            hp::status_text(reply.status)
        )));
    }
    let info = Info::parse(reply.payload).ok_or_else(|| {
        other_error(format!(
            "INFO reply from {ip} is {} bytes, expected {}: not an Almond CAN Hub rev 2",
            reply.payload.len(),
            hp::INFO_LEN
        ))
    })?;
    if info.hw_revision != hp::HW_REVISION {
        return Err(other_error(format!(
            "device at {ip} reports hardware revision {}: not an Almond CAN Hub rev {}",
            info.hw_revision,
            hp::HW_REVISION
        )));
    }
    Ok(info)
}

fn check_buses(info: &Info, cfg: &Config) -> io::Result<()> {
    for (bus, _) in &cfg.buses {
        if *bus >= info.num_buses {
            return Err(other_error(format!(
                "the hub has {} buses (0..{}); there is no bus {bus}",
                info.num_buses,
                info.num_buses.saturating_sub(1)
            )));
        }
    }
    Ok(())
}

// --- the bridge ----------------------------------------------------------------

/// A bus as the status file and the log report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// First OPEN not answered yet.
    Opening,
    Open,
    /// Another host or the USB link holds the bus; retrying.
    Busy,
    /// Not open (failed, released, hub silent, or the bridge stopped); retrying.
    Down,
}

impl State {
    fn as_str(self) -> &'static str {
        match self {
            State::Opening => "opening",
            State::Open => "open",
            State::Busy => "busy",
            State::Down => "down",
        }
    }
}

/// Where a bus is in the OPEN cycle. A failed attempt keeps the published
/// [`State`] (down / busy) through the retries, so a bus that stays down is
/// logged once, not once per attempt.
#[derive(Clone, Copy, Debug)]
enum Phase {
    /// No OPEN in flight; the next one goes out at `at`.
    Waiting {
        at: Instant,
    },
    Opening {
        seq: u16,
        deadline: Instant,
    },
    Open {
        since: Instant,
    },
}

struct Bus {
    index: u8,
    iface: String,
    vcan: VcanSocket,
    /// Receives this bus's frames from the hub (its port is OPEN's host
    /// port) and sends this host's frames to the hub's data port.
    udp: UdpSocket,
    hub_data: SocketAddrV4,
    state: State,
    phase: Phase,
    backoff: Duration,
    /// cannelloni sequence number of the next datagram to the hub.
    tx_seq: u8,
    /// Frames local sockets sent while the bus was not open; reported once
    /// when it opens again.
    dropped: u64,
}

struct Bridge<'a> {
    cfg: &'a Config,
    stop: &'a AtomicBool,
    sigmask: Option<libc::sigset_t>,
    ctrl: UdpSocket,
    hub_ctrl: SocketAddrV4,
    seq: u16,
    info: Info,
    buses: Vec<Bus>,
    /// The latest KEEPALIVE: its sequence number and when it was sent.
    keepalive: Option<(u16, Instant)>,
    next_keepalive: Instant,
    /// Last valid control reply from the hub.
    hub_heard: Instant,
    lease: Duration,
    writer: CnlWriter,
    status_path: PathBuf,
    status_dirty: bool,
    status_failed: bool,
}

impl<'a> Bridge<'a> {
    fn new(
        cfg: &'a Config,
        stop: &'a AtomicBool,
        sigmask: Option<libc::sigset_t>,
        ctrl: UdpSocket,
        hub_ctrl: SocketAddrV4,
        info: Info,
    ) -> io::Result<Self> {
        let now = Instant::now();
        let mut buses = Vec::with_capacity(cfg.buses.len());
        for (index, iface) in &cfg.buses {
            let vcan = VcanSocket::open(iface, cfg.fd)
                .map_err(|e| other_error(format!("CAN socket on {iface}: {e}")))?;
            let udp = UdpSocket::bind("0.0.0.0:0")?;
            udp.set_nonblocking(true)?;
            buses.push(Bus {
                index: *index,
                iface: iface.clone(),
                vcan,
                udp,
                hub_data: SocketAddrV4::new(
                    cfg.hub,
                    info.data_port_base.wrapping_add(*index as u16),
                ),
                state: State::Opening,
                phase: Phase::Waiting { at: now },
                backoff: RETRY_FIRST,
                tx_seq: 0,
                dropped: 0,
            });
        }
        let status_path = cfg
            .status_dir
            .join(format!("hub-bridge-{}.json", info.serial()));
        Ok(Bridge {
            cfg,
            stop,
            sigmask,
            ctrl,
            hub_ctrl,
            seq: 1,
            info,
            buses,
            keepalive: None,
            next_keepalive: now,
            hub_heard: now,
            lease: Duration::from_millis(cfg.lease_ms as u64),
            writer: CnlWriter::new(),
            status_path,
            status_dirty: true,
            status_failed: false,
        })
    }

    fn serve(&mut self) -> io::Result<()> {
        let mut pfds = vec![pollfd(self.ctrl.as_raw_fd())];
        for bus in &self.buses {
            pfds.push(pollfd(bus.vcan.fd));
            pfds.push(pollfd(bus.udp.as_raw_fd()));
        }
        loop {
            if self.stop.load(Ordering::SeqCst) {
                return Ok(());
            }
            let now = Instant::now();
            self.run_timers(now);
            if self.status_dirty {
                self.write_status();
            }
            let wait = self
                .next_deadline(now)
                .saturating_duration_since(Instant::now());
            poll(&mut pfds, wait.min(MAX_WAIT), self.sigmask.as_ref())?;
            if pfds[0].revents != 0 {
                self.read_control()?;
            }
            for i in 0..self.buses.len() {
                if pfds[1 + 2 * i].revents != 0 {
                    let fd_mode = self.cfg.fd;
                    vcan_to_hub(&mut self.buses[i], &mut self.writer, fd_mode)?;
                }
                if pfds[2 + 2 * i].revents != 0 {
                    hub_to_vcan(&self.buses[i], *self.hub_ctrl.ip(), self.cfg.fd);
                }
            }
        }
    }

    fn next_seq(&mut self) -> u16 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    fn any_open(&self) -> bool {
        self.buses
            .iter()
            .any(|b| matches!(b.phase, Phase::Open { .. }))
    }

    /// Re-OPENs that are due, OPENs that timed out, a silent hub, keep-alives.
    fn run_timers(&mut self, now: Instant) {
        for i in 0..self.buses.len() {
            match self.buses[i].phase {
                Phase::Waiting { at } if now >= at => self.send_open(i, now),
                Phase::Opening { deadline, .. } if now >= deadline => {
                    self.retry(i, now, State::Down, "no reply to OPEN")
                }
                _ => {}
            }
        }
        if !self.any_open() {
            return;
        }
        if now.saturating_duration_since(self.hub_heard) > self.lease {
            for i in 0..self.buses.len() {
                if matches!(self.buses[i].phase, Phase::Open { .. }) {
                    self.retry(i, now, State::Down, "the hub stopped answering keep-alives");
                }
            }
            return;
        }
        if now >= self.next_keepalive {
            let seq = self.next_seq();
            let _ = self.ctrl.send_to(
                &hp::request(Op::Keepalive, seq, hp::BUS_ALL, &[]),
                self.hub_ctrl,
            );
            self.keepalive = Some((seq, now));
            self.next_keepalive = now + KEEPALIVE_INTERVAL;
        }
    }

    fn next_deadline(&self, now: Instant) -> Instant {
        let mut next = now + MAX_WAIT;
        for bus in &self.buses {
            next = next.min(match bus.phase {
                Phase::Waiting { at } => at,
                Phase::Opening { deadline, .. } => deadline,
                Phase::Open { .. } => next,
            });
        }
        if self.any_open() {
            next = next
                .min(self.next_keepalive)
                .min(self.hub_heard + self.lease);
        }
        next
    }

    fn send_open(&mut self, i: usize, now: Instant) {
        let seq = self.next_seq();
        let bus = &mut self.buses[i];
        let params = OpenParams {
            fd: self.cfg.fd,
            lease_ms: self.cfg.lease_ms,
            bitrate: self.cfg.bitrate,
            data_bitrate: self.cfg.data_bitrate,
            host_port: bus.udp.local_addr().map(|a| a.port()).unwrap_or(0),
        };
        // A send error (no route while the link is down) shows up as the
        // OPEN timing out.
        let _ = self.ctrl.send_to(
            &hp::request(Op::Open, seq, bus.index, &params.encode()),
            self.hub_ctrl,
        );
        bus.phase = Phase::Opening {
            seq,
            deadline: now + OPEN_TIMEOUT,
        };
    }

    /// The bus is not open: publish `state` and try again after the backoff.
    fn retry(&mut self, i: usize, now: Instant, state: State, reason: &str) {
        let bus = &mut self.buses[i];
        bus.phase = Phase::Waiting {
            at: now + bus.backoff,
        };
        bus.backoff = next_backoff(bus.backoff);
        self.set_state(i, state, reason);
    }

    /// Publish a bus's state: one log line and a status-file rewrite, only
    /// when it actually changes.
    fn set_state(&mut self, i: usize, state: State, detail: &str) {
        let bus = &mut self.buses[i];
        if bus.state == state {
            return;
        }
        bus.state = state;
        self.status_dirty = true;
        let detail = if detail.is_empty() {
            String::new()
        } else {
            format!(" ({detail})")
        };
        log(&format!(
            "bus {} -> {}: {}{detail}",
            bus.index,
            bus.iface,
            state.as_str()
        ));
    }

    fn read_control(&mut self) -> io::Result<()> {
        let mut buf = [0u8; 512];
        while let Some(n) = recv_from_hub(&self.ctrl, &mut buf, *self.hub_ctrl.ip()) {
            let Some(reply) = hp::parse_reply(&buf[..n]) else {
                continue;
            };
            let now = Instant::now();
            self.hub_heard = now;
            match reply.op {
                Op::Keepalive => self.on_keepalive_reply(&reply, now),
                Op::Open => self.on_open_reply(&reply, now)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// A bus that was open when the KEEPALIVE went out and is missing from
    /// the reply's mask has been released by the hub (lease ran out, link
    /// dropped, hub rebooted). Buses that opened after it went out are not
    /// judged by it.
    fn on_keepalive_reply(&mut self, reply: &hp::Reply<'_>, now: Instant) {
        let Some((seq, sent)) = self.keepalive else {
            return;
        };
        if reply.seq != seq {
            return;
        }
        self.keepalive = None;
        let mask = reply.payload.first().copied().unwrap_or(0);
        for i in 0..self.buses.len() {
            let bus = &self.buses[i];
            if let Phase::Open { since } = bus.phase {
                if since <= sent && mask & (1u8 << bus.index) == 0 {
                    self.retry(
                        i,
                        now,
                        State::Down,
                        "released by the hub: lease ran out or link dropped",
                    );
                }
            }
        }
    }

    fn on_open_reply(&mut self, reply: &hp::Reply<'_>, now: Instant) -> io::Result<()> {
        let Some(i) = self.buses.iter().position(|b| {
            b.index == reply.bus
                && matches!(b.phase, Phase::Opening { seq, .. } if seq == reply.seq)
        }) else {
            return Ok(()); // a reply to an attempt that already timed out
        };
        let status = BusStatus::parse(reply.payload);
        match reply.status {
            hp::STATUS_OK => {
                let bus = &mut self.buses[i];
                bus.phase = Phase::Open { since: now };
                bus.backoff = RETRY_FIRST;
                let mut detail = status
                    .map(|st| open_detail(&st, self.cfg.fd))
                    .unwrap_or_default();
                if bus.dropped > 0 {
                    detail += &format!(
                        "; dropped {} frames sent on {} while it was not open",
                        bus.dropped, bus.iface
                    );
                    bus.dropped = 0;
                }
                self.set_state(i, State::Open, &detail);
            }
            hp::STATUS_BUSY => {
                let owner = status
                    .map(|st| st.owner_text())
                    .unwrap_or_else(|| "another host or link".into());
                self.retry(i, now, State::Busy, &format!("held by {owner}"));
            }
            // These will not change by retrying: wrong settings.
            hp::STATUS_BAD_BUS | hp::STATUS_BAD_BITRATE | hp::STATUS_BAD_PARAM => {
                return Err(other_error(format!(
                    "the hub refused to open bus {} ({} bit/s{}): {}",
                    reply.bus,
                    self.cfg.bitrate,
                    if self.cfg.fd {
                        format!(", FD {} bit/s", self.cfg.data_bitrate)
                    } else {
                        String::new()
                    },
                    hp::status_text(reply.status)
                )));
            }
            other => {
                let reason = format!("OPEN failed: {}", hp::status_text(other));
                self.retry(i, now, State::Down, &reason);
            }
        }
        Ok(())
    }

    /// CLOSE every bus this process may hold, so the hub switches the
    /// termination off now rather than when the lease runs out.
    fn shutdown(&mut self) {
        // A bus another host holds is not ours to close.
        let mut pending: Vec<(usize, u16)> = self
            .buses
            .iter()
            .enumerate()
            .filter(|(_, b)| !(b.state == State::Busy && matches!(b.phase, Phase::Waiting { .. })))
            .map(|(i, _)| (i, 0))
            .collect();
        let mut buf = [0u8; 512];
        for _attempt in 0..2 {
            if pending.is_empty() {
                break;
            }
            for entry in pending.iter_mut() {
                entry.1 = self.next_seq();
                let request = hp::request(Op::Close, entry.1, self.buses[entry.0].index, &[]);
                let _ = self.ctrl.send_to(&request, self.hub_ctrl);
            }
            let deadline = Instant::now() + CLOSE_TIMEOUT;
            while !pending.is_empty() && Instant::now() < deadline {
                let mut pfd = [pollfd(self.ctrl.as_raw_fd())];
                // Signals stay blocked: a second SIGTERM must not cut this short.
                if poll(
                    &mut pfd,
                    deadline.saturating_duration_since(Instant::now()),
                    None,
                )
                .is_err()
                {
                    break;
                }
                while let Some(n) = recv_from_hub(&self.ctrl, &mut buf, *self.hub_ctrl.ip()) {
                    let Some(reply) = hp::parse_reply(&buf[..n]) else {
                        continue;
                    };
                    if reply.op != Op::Close {
                        continue;
                    }
                    if let Some(k) = pending.iter().position(|&(_, seq)| seq == reply.seq) {
                        let bus = &self.buses[pending[k].0];
                        let what = match reply.status {
                            hp::STATUS_OK => "closed".to_string(),
                            hp::STATUS_NOT_OWNER => {
                                "not closed: another host or link holds it now".into()
                            }
                            other => format!("CLOSE refused: {}", hp::status_text(other)),
                        };
                        log(&format!("bus {} -> {}: {what}", bus.index, bus.iface));
                        pending.remove(k);
                    }
                }
            }
        }
        for (i, _) in pending {
            let bus = &self.buses[i];
            log(&format!(
                "bus {} -> {}: no reply to CLOSE; the hub releases it when the lease runs out",
                bus.index, bus.iface
            ));
        }
        for bus in &mut self.buses {
            bus.state = State::Down;
        }
        self.write_status();
    }

    fn write_status(&mut self) {
        self.status_dirty = false;
        let buses: Vec<(u8, &str, &str)> = self
            .buses
            .iter()
            .map(|b| (b.index, b.iface.as_str(), b.state.as_str()))
            .collect();
        let updated = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let json = status_json(
            self.cfg.hub,
            &self.info.serial(),
            &self.info.firmware(),
            std::process::id(),
            &buses,
            updated,
        );
        match write_atomically(&self.status_path, json.as_bytes()) {
            Ok(()) => self.status_failed = false,
            Err(err) => {
                if !self.status_failed {
                    log(&format!(
                        "cannot write {}: {err}",
                        self.status_path.display()
                    ));
                }
                self.status_failed = true;
            }
        }
    }
}

fn open_detail(st: &BusStatus, fd: bool) -> String {
    let rate = if fd {
        format!(
            "{} kbit/s, FD {} kbit/s",
            st.bitrate / 1000,
            st.data_bitrate / 1000
        )
    } else {
        format!("{} kbit/s", st.bitrate / 1000)
    };
    format!(
        "{rate}, termination {}",
        if st.term_on { "on" } else { "off" }
    )
}

fn next_backoff(current: Duration) -> Duration {
    (current * 2).min(RETRY_CAP)
}

/// Frames that may go to the hub: never error frames, which only travel
/// hub -> host (the hub drops them too, but they must not take up a bus's
/// datagrams). The bridge's own socket does not subscribe to error frames,
/// so this is the second line, not the first.
fn forwardable_to_hub(frame: &CanFrame) -> bool {
    !frame.is_error()
}

/// Read what local sockets wrote to the vcan and send it to the hub at once:
/// frames already waiting share a datagram, nothing waits to be batched.
fn vcan_to_hub(bus: &mut Bus, writer: &mut CnlWriter, fd_mode: bool) -> io::Result<()> {
    let open = matches!(bus.phase, Phase::Open { .. });
    writer.reset(bus.tx_seq);
    for _ in 0..MAX_FRAMES_PER_WAKEUP {
        let frame = match bus.vcan.recv() {
            Ok(Some(frame)) => frame,
            Ok(None) => break,
            // The interface went down: reported once, nothing to forward.
            Err(err) if err.raw_os_error() == Some(libc::ENETDOWN) => break,
            Err(err) => {
                return Err(other_error(format!("CAN receive on {}: {err}", bus.iface)));
            }
        };
        if !forwardable_to_hub(&frame) || (frame.fd && !fd_mode) {
            continue;
        }
        if !open {
            bus.dropped += 1;
            continue;
        }
        if !writer.add(&frame) {
            send_datagram(bus, writer);
            writer.add(&frame);
        }
    }
    if writer.count() > 0 {
        send_datagram(bus, writer);
    }
    Ok(())
}

fn send_datagram(bus: &mut Bus, writer: &mut CnlWriter) {
    // A full socket buffer or no route drops the datagram: CAN frames are
    // not retried late.
    let _ = bus.udp.send_to(writer.bytes(), bus.hub_data);
    bus.tx_seq = bus.tx_seq.wrapping_add(1);
    writer.reset(bus.tx_seq);
}

/// Write every frame of the datagrams the hub sent for this bus to its vcan.
fn hub_to_vcan(bus: &Bus, hub: Ipv4Addr, fd_mode: bool) {
    let mut buf = [0u8; 2048];
    for _ in 0..MAX_DATAGRAMS_PER_WAKEUP {
        let Some(n) = recv_from_hub(&bus.udp, &mut buf, hub) else {
            return;
        };
        let Some(reader) = CnlReader::parse(&buf[..n]) else {
            continue;
        };
        for frame in reader {
            let Ok(frame) = frame else {
                break; // the rest of a malformed datagram cannot be trusted
            };
            if frame.fd && !fd_mode {
                continue; // a classic vcan cannot carry it
            }
            // A full or downed vcan drops the frame; consumers see a gap.
            let _ = bus.vcan.send(&frame);
        }
    }
}

/// One datagram from `hub`, or `None` when nothing is waiting. Datagrams
/// from anywhere else are discarded.
fn recv_from_hub(sock: &UdpSocket, buf: &mut [u8], hub: Ipv4Addr) -> Option<usize> {
    loop {
        match sock.recv_from(buf) {
            Ok((n, src)) if src.ip() == IpAddr::V4(hub) => return Some(n),
            Ok(_) => continue,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
}

// --- status file ---------------------------------------------------------------

/// The status file the Python side reads, one JSON object:
/// `{"hub": ip, "serial": ..., "firmware": "3.01", "pid": n,
///   "buses": {"0": {"iface": ..., "state": "open"|"opening"|"busy"|"down"}},
///   "updated": unix_time}`.
fn status_json(
    hub: Ipv4Addr,
    serial: &str,
    firmware: &str,
    pid: u32,
    buses: &[(u8, &str, &str)],
    updated: f64,
) -> String {
    let buses: Vec<String> = buses
        .iter()
        .map(|(index, iface, state)| {
            format!(
                "\"{index}\": {{\"iface\": {}, \"state\": {}}}",
                json_string(iface),
                json_string(state)
            )
        })
        .collect();
    format!(
        "{{\"hub\": {}, \"serial\": {}, \"firmware\": {}, \"pid\": {pid}, \"buses\": {{{}}}, \"updated\": {updated:.3}}}\n",
        json_string(&hub.to_string()),
        json_string(serial),
        json_string(firmware),
        buses.join(", ")
    )
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Readers never see a half-written file: write a temporary file next to
/// it, then rename over it.
fn write_atomically(path: &Path, contents: &[u8]) -> io::Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("status");
    let tmp = dir.join(format!(".{name}.tmp"));
    fs::write(&tmp, contents)?;
    fs::rename(&tmp, path)
}

// --- interfaces ----------------------------------------------------------------

/// Make `iface` a vcan with `mtu` that is up. An existing vcan is left alone
/// when it already matches; it is taken down only to change the MTU (Linux
/// refuses that on an interface that is up). A name that belongs to anything
/// but a vcan (a real CAN adapter, say a rev 1 hub's gs_usb channel renamed
/// by udev) is refused.
fn ensure_vcan(iface: &str, mtu: u32) -> io::Result<()> {
    let sys = Path::new("/sys/class/net").join(iface);
    if !sys.exists() {
        if run_ip(&["link", "add", iface, "type", "vcan"]).is_err() {
            // The module may not be loaded and autoloading may be off.
            let _ = Command::new("modprobe").arg("vcan").status();
            run_ip(&["link", "add", iface, "type", "vcan"])?;
        }
        log(&format!("created vcan {iface}"));
    } else if !is_vcan(iface)? {
        return Err(other_error(format!(
            "{iface} exists and is not a vcan interface (a real CAN adapter?); not touching it"
        )));
    }
    let current_mtu: u32 = read_sys(&sys.join("mtu"))?.parse().unwrap_or(0);
    let mut up = interface_is_up(&sys)?;
    if current_mtu != mtu {
        if up {
            run_ip(&["link", "set", iface, "down"])?;
            up = false;
        }
        run_ip(&["link", "set", iface, "mtu", &mtu.to_string()])?;
        log(&format!("{iface}: MTU {current_mtu} -> {mtu}"));
    }
    if !up {
        run_ip(&["link", "set", iface, "up"])?;
    }
    Ok(())
}

fn is_vcan(iface: &str) -> io::Result<bool> {
    let out = Command::new("ip")
        .args(["-d", "-o", "link", "show", "dev", iface])
        .output()?;
    if !out.status.success() {
        return Err(other_error(format!(
            "ip link show {iface}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    // `ip -d` prints the link kind as its own word: "... vcan addrgenmode ..."
    Ok(String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .any(|w| w == "vcan"))
}

fn interface_is_up(sys: &Path) -> io::Result<bool> {
    let flags = read_sys(&sys.join("flags"))?;
    let flags = u32::from_str_radix(flags.trim_start_matches("0x"), 16).unwrap_or(0);
    Ok(flags & libc::IFF_UP as u32 != 0)
}

fn read_sys(path: &Path) -> io::Result<String> {
    Ok(fs::read_to_string(path)?.trim().to_string())
}

fn run_ip(args: &[&str]) -> io::Result<()> {
    let out = Command::new("ip").args(args).output()?;
    if out.status.success() {
        return Ok(());
    }
    Err(other_error(format!(
        "ip {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr).trim()
    )))
}

// --- SocketCAN -----------------------------------------------------------------

const SOL_CAN_RAW: libc::c_int = libc::SOL_CAN_BASE + libc::CAN_RAW;
#[cfg(test)] // the bridge itself never subscribes to error frames
const CAN_RAW_ERR_FILTER: libc::c_int = 2;
const CAN_RAW_FD_FRAMES: libc::c_int = 5;
/// `sizeof(struct can_frame)` / `sizeof(struct canfd_frame)`.
const CAN_MTU: usize = 16;
const CANFD_MTU: usize = 72;
const CANFD_BRS: u8 = 0x01;
const CANFD_ESI: u8 = 0x02;

/// `struct canfd_frame`; a classic `struct can_frame` is its first 16 bytes
/// (`len` is `can_dlc` there).
#[repr(C)]
struct CanFdFrameRaw {
    can_id: u32,
    len: u8,
    flags: u8,
    res0: u8,
    res1: u8,
    data: [u8; 64],
}

#[repr(C)]
struct SockaddrCan {
    can_family: libc::sa_family_t,
    can_ifindex: libc::c_int,
    rx_id: u32,
    tx_id: u32,
}

/// The bridge's raw socket on a vcan: non-blocking, every frame type, FD
/// when the bus is. `CAN_RAW_RECV_OWN_MSGS` stays off, so the frames the
/// bridge writes reach every other local socket but never come back to it.
struct VcanSocket {
    fd: RawFd,
}

impl VcanSocket {
    fn open(iface: &str, fd_frames: bool) -> io::Result<Self> {
        let fd = unsafe {
            libc::socket(
                libc::PF_CAN,
                libc::SOCK_RAW | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
                libc::CAN_RAW,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let sock = VcanSocket { fd };
        if fd_frames {
            sock.setsockopt(CAN_RAW_FD_FRAMES, 1u32)?;
        }
        let name =
            CString::new(iface).map_err(|_| other_error("interface name with NUL".into()))?;
        let ifindex = unsafe { libc::if_nametoindex(name.as_ptr()) };
        if ifindex == 0 {
            return Err(io::Error::last_os_error());
        }
        let addr = SockaddrCan {
            can_family: libc::AF_CAN as libc::sa_family_t,
            can_ifindex: ifindex as libc::c_int,
            rx_id: 0,
            tx_id: 0,
        };
        let rc = unsafe {
            libc::bind(
                fd,
                &addr as *const SockaddrCan as *const libc::sockaddr,
                std::mem::size_of::<SockaddrCan>() as libc::socklen_t,
            )
        };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(sock)
    }

    fn setsockopt(&self, opt: libc::c_int, value: u32) -> io::Result<()> {
        let rc = unsafe {
            libc::setsockopt(
                self.fd,
                SOL_CAN_RAW,
                opt,
                &value as *const u32 as *const libc::c_void,
                std::mem::size_of::<u32>() as libc::socklen_t,
            )
        };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// One frame if one is waiting.
    fn recv(&self) -> io::Result<Option<CanFrame>> {
        loop {
            let mut raw = CanFdFrameRaw {
                can_id: 0,
                len: 0,
                flags: 0,
                res0: 0,
                res1: 0,
                data: [0; 64],
            };
            let n = unsafe {
                libc::recv(
                    self.fd,
                    &mut raw as *mut CanFdFrameRaw as *mut libc::c_void,
                    CANFD_MTU,
                    libc::MSG_DONTWAIT,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                return match err.kind() {
                    io::ErrorKind::WouldBlock => Ok(None),
                    io::ErrorKind::Interrupted => continue,
                    _ => Err(err),
                };
            }
            let fd = match n as usize {
                CAN_MTU => false,
                CANFD_MTU => true,
                _ => continue,
            };
            return Ok(Some(CanFrame {
                id: raw.can_id,
                len: raw.len.min(if fd { 64 } else { 8 }),
                fd,
                brs: fd && raw.flags & CANFD_BRS != 0,
                esi: fd && raw.flags & CANFD_ESI != 0,
                data: raw.data,
            }));
        }
    }

    /// Write one frame. CANFD_FDF is left to the kernel, which sets it for
    /// frames written at CANFD_MTU.
    fn send(&self, frame: &CanFrame) -> io::Result<()> {
        let mut raw = CanFdFrameRaw {
            can_id: frame.id,
            len: frame.len,
            flags: 0,
            res0: 0,
            res1: 0,
            data: [0; 64],
        };
        raw.data[..frame.len as usize].copy_from_slice(frame.payload());
        if frame.fd {
            raw.flags =
                if frame.brs { CANFD_BRS } else { 0 } | if frame.esi { CANFD_ESI } else { 0 };
        }
        let size = if frame.fd { CANFD_MTU } else { CAN_MTU };
        let n = unsafe {
            libc::write(
                self.fd,
                &raw as *const CanFdFrameRaw as *const libc::c_void,
                size,
            )
        };
        if n < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl Drop for VcanSocket {
    fn drop(&mut self) {
        unsafe { libc::close(self.fd) };
    }
}

// --- waiting -------------------------------------------------------------------

fn pollfd(fd: RawFd) -> libc::pollfd {
    libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    }
}

/// `ppoll` for up to `timeout`. With `sigmask`, SIGTERM / SIGINT (blocked
/// everywhere else) can arrive only here; an interrupted wait returns with
/// no fd ready and the caller checks the stop flag.
fn poll(
    pfds: &mut [libc::pollfd],
    timeout: Duration,
    sigmask: Option<&libc::sigset_t>,
) -> io::Result<()> {
    for p in pfds.iter_mut() {
        p.revents = 0;
    }
    let ts = libc::timespec {
        tv_sec: timeout.as_secs() as libc::time_t,
        tv_nsec: timeout.subsec_nanos() as libc::c_long,
    };
    let mask = sigmask.map_or(std::ptr::null(), |m| m as *const libc::sigset_t);
    let rc = unsafe { libc::ppoll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, &ts, mask) };
    if rc < 0 {
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            for p in pfds.iter_mut() {
                p.revents = 0;
            }
            return Ok(());
        }
        return Err(err);
    }
    Ok(())
}

/// Install the stop handlers and block SIGTERM / SIGINT; returns the mask
/// `ppoll` waits with (the old one, the two signals open).
fn install_signal_handlers() -> io::Result<libc::sigset_t> {
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_signal as *const () as libc::sighandler_t;
        libc::sigemptyset(&mut action.sa_mask);
        for sig in [libc::SIGINT, libc::SIGTERM] {
            if libc::sigaction(sig, &action, std::ptr::null_mut()) < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        let mut block: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut block);
        libc::sigaddset(&mut block, libc::SIGINT);
        libc::sigaddset(&mut block, libc::SIGTERM);
        let mut old: libc::sigset_t = std::mem::zeroed();
        let rc = libc::pthread_sigmask(libc::SIG_BLOCK, &block, &mut old);
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        libc::sigdelset(&mut old, libc::SIGINT);
        libc::sigdelset(&mut old, libc::SIGTERM);
        Ok(old)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub_proto::{CAN_EFF_FLAG, CAN_ERR_FLAG};
    use std::sync::{Arc, Mutex};

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn parses_the_documented_command_line() {
        let cfg = parse_args(&args(
            "--hub 192.168.77.2 --bus 0=can_alm_axol_l --bus 1=can_alm_axol_r --fd \
             --bitrate 500000 --data-bitrate 2000000 --lease-ms 800 --status-dir /tmp/x",
        ))
        .unwrap();
        assert_eq!(cfg.hub, Ipv4Addr::new(192, 168, 77, 2));
        assert_eq!(
            cfg.buses,
            vec![(0, "can_alm_axol_l".into()), (1, "can_alm_axol_r".into())]
        );
        assert!(cfg.fd);
        assert_eq!(
            (cfg.bitrate, cfg.data_bitrate, cfg.lease_ms),
            (500_000, 2_000_000, 800)
        );
        assert_eq!(cfg.status_dir, PathBuf::from("/tmp/x"));
        assert_eq!(cfg.ctrl_port, 20100);

        let cfg = parse_args(&args("--hub 10.0.0.7 --bus 3=can_alm_axol_b")).unwrap();
        assert!(!cfg.fd);
        assert_eq!(
            (cfg.bitrate, cfg.data_bitrate, cfg.lease_ms),
            (1_000_000, 5_000_000, 1000)
        );
        assert_eq!(cfg.status_dir, PathBuf::from("/run/almond-axol"));
    }

    #[test]
    fn refuses_bad_command_lines() {
        for bad in [
            "--bus 0=can0",                                  // no hub
            "--hub 192.168.77.2",                            // no bus
            "--hub hub.local --bus 0=can0",                  // not an IPv4 address
            "--hub 192.168.77.2 --bus 0",                    // no iface
            "--hub 192.168.77.2 --bus x=can0",               // bad number
            "--hub 192.168.77.2 --bus 9=can0",               // no such bus
            "--hub 192.168.77.2 --bus 0=a_very_long_name_x", // > 15 chars
            "--hub 192.168.77.2 --bus 0=can/0",              // not a name
            "--hub 192.168.77.2 --bus 0=a --bus 0=b",        // bus twice
            "--hub 192.168.77.2 --bus 0=a --bus 1=a",        // iface twice
            "--hub 192.168.77.2 --bus 0=a --lease-ms 300",   // under two keep-alives
            "--hub 192.168.77.2 --bus 0=a --lease-ms 70000", // not a u16
            "--hub 192.168.77.2 --bus 0=a --bitrate",        // missing value
            "--hub 192.168.77.2 --bus 0=a --frobnicate",     // unknown
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn never_forwards_error_frames_to_the_hub() {
        let ack = CanFrame::classic(CAN_ERR_FLAG | 0x20 | 0x200, &[0, 0, 0, 0, 0, 0, 8, 0]);
        assert!(!forwardable_to_hub(&ack));
        assert!(forwardable_to_hub(&CanFrame::classic(
            0x7FF,
            &[8, 0, 0xCC, 0, 0, 0, 0, 0]
        )));
        assert!(forwardable_to_hub(&CanFrame::classic(
            CAN_EFF_FLAG | 0x1ABC_DE01,
            &[1]
        )));
        assert!(forwardable_to_hub(&CanFrame::fd(
            0x123, &[0; 64], true, false
        )));
    }

    #[test]
    fn backoff_doubles_to_two_seconds() {
        let mut d = RETRY_FIRST;
        let mut seen = vec![d.as_millis()];
        for _ in 0..6 {
            d = next_backoff(d);
            seen.push(d.as_millis());
        }
        assert_eq!(seen, [200, 400, 800, 1600, 2000, 2000, 2000]);
    }

    fn info_reply(status: u8, hw_revision: u8) -> Vec<u8> {
        let mut payload = vec![0u8; hp::INFO_LEN];
        payload[0..2].copy_from_slice(&0x0301u16.to_le_bytes());
        payload[2] = hw_revision;
        payload[3] = 4;
        payload[4..12].copy_from_slice(&[0xE6, 0x61, 0x41, 0x04, 0x03, 0x5C, 0x9A, 0x2F]);
        payload[30..32].copy_from_slice(&20000u16.to_le_bytes());
        let mut out = vec![b'A', b'H', 1, 0x81, 1, 0, 0, status];
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn accepts_only_a_rev_2_hub_speaking_version_1() {
        let hub = SocketAddrV4::new(Ipv4Addr::new(192, 168, 77, 2), 20100);
        let good = info_reply(0, 2);
        let info = check_info(&hp::parse_reply(&good).unwrap(), hub).unwrap();
        assert_eq!(
            (info.serial().as_str(), info.firmware().as_str()),
            ("E6614104035C9A2F", "3.01")
        );

        let rev1 = info_reply(0, 1);
        let err = check_info(&hp::parse_reply(&rev1).unwrap(), hub).unwrap_err();
        assert!(
            err.to_string().contains("not an Almond CAN Hub rev 2"),
            "{err}"
        );

        let other_version = info_reply(hp::STATUS_BAD_PARAM, 2);
        let err = check_info(&hp::parse_reply(&other_version).unwrap(), hub).unwrap_err();
        assert!(
            err.to_string()
                .contains("different control protocol version"),
            "{err}"
        );

        let mut v2 = info_reply(0, 2);
        v2[2] = 2;
        let err = check_info(&hp::parse_reply(&v2).unwrap(), hub).unwrap_err();
        assert!(
            err.to_string()
                .contains("speaks control protocol version 2"),
            "{err}"
        );

        let short = &good[..hp::HEADER_LEN + 20];
        assert!(check_info(&hp::parse_reply(short).unwrap(), hub).is_err());

        let cfg = parse_args(&args("--hub 192.168.77.2 --bus 3=a --bus 4=b")).unwrap();
        assert!(check_buses(&info, &cfg).is_err());
        let cfg = parse_args(&args("--hub 192.168.77.2 --bus 3=a")).unwrap();
        assert!(check_buses(&info, &cfg).is_ok());
    }

    #[test]
    fn status_file_is_the_documented_json() {
        let json = status_json(
            Ipv4Addr::new(192, 168, 77, 2),
            "E6614104035C9A2F",
            "3.01",
            42,
            &[(0, "can_alm_axol_l", "open"), (3, "can_alm_axol_b", "busy")],
            1765130000.5,
        );
        assert_eq!(
            json,
            "{\"hub\": \"192.168.77.2\", \"serial\": \"E6614104035C9A2F\", \"firmware\": \"3.01\", \
             \"pid\": 42, \"buses\": {\"0\": {\"iface\": \"can_alm_axol_l\", \"state\": \"open\"}, \
             \"3\": {\"iface\": \"can_alm_axol_b\", \"state\": \"busy\"}}, \"updated\": 1765130000.500}\n"
        );
        assert_eq!(json_string("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
    }

    #[test]
    fn status_file_is_replaced_atomically() {
        let dir = std::env::temp_dir().join(format!("hub-bridge-status-{}", std::process::id()));
        let path = dir.join("nested").join("hub-bridge-X.json");
        write_atomically(&path, b"one").unwrap();
        write_atomically(&path, b"two").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "two");
        let names: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("hub-bridge-X.json")]);
        let _ = fs::remove_dir_all(dir);
    }

    // --- against a fake hub ----------------------------------------------------

    /// What the fake hub has seen, and how it should misbehave.
    #[derive(Default)]
    struct FakeHub {
        /// OPEN requests answered "busy" before the first success.
        busy_answers: u32,
        opens: u32,
        closes: u32,
        /// The host port of an open bus 0.
        owner_port: Option<u16>,
        /// Leave bus 0 out of the next keep-alive mask (as if the lease ran out).
        release_once: bool,
        received: Vec<CanFrame>,
    }

    fn fake_status(open: bool, link: u8) -> Vec<u8> {
        let mut st = vec![0u8; hp::BUS_STATUS_LEN];
        st[0] = if open { hp::BUS_STATE_OPEN } else { 1 };
        st[2] = link;
        st[5] = open as u8;
        st[12..16].copy_from_slice(&0x7F00_0001u32.to_le_bytes());
        st[20..24].copy_from_slice(&1_000_000u32.to_le_bytes());
        st
    }

    fn fake_reply(request: &[u8], status: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = request[..hp::HEADER_LEN].to_vec();
        out[3] |= 0x80;
        out[7] = status;
        out.extend_from_slice(payload);
        out
    }

    /// A hub on loopback: control socket plus bus 0's data socket.
    fn run_fake_hub(
        ctrl: UdpSocket,
        data: UdpSocket,
        hub: Arc<Mutex<FakeHub>>,
        stop: Arc<AtomicBool>,
    ) {
        ctrl.set_read_timeout(Some(Duration::from_millis(5)))
            .unwrap();
        data.set_nonblocking(true).unwrap();
        let data_port = data.local_addr().unwrap().port();
        let mut buf = [0u8; 2048];
        while !stop.load(Ordering::SeqCst) {
            if let Ok((n, from)) = ctrl.recv_from(&mut buf) {
                let req = &buf[..n];
                let mut h = hub.lock().unwrap();
                let reply = match req[3] {
                    0x01 => {
                        let mut info = vec![0u8; hp::INFO_LEN];
                        info[0..2].copy_from_slice(&0x0301u16.to_le_bytes());
                        info[2] = 2;
                        info[3] = 4;
                        info[4..12].copy_from_slice(b"FAKEHUB!");
                        info[30..32].copy_from_slice(&data_port.to_le_bytes());
                        fake_reply(req, 0, &info)
                    }
                    0x02 if h.busy_answers > 0 => {
                        h.busy_answers -= 1;
                        fake_reply(req, hp::STATUS_BUSY, &fake_status(true, 1))
                    }
                    0x02 => {
                        h.opens += 1;
                        h.owner_port = Some(u16::from_le_bytes([req[8 + 16], req[8 + 17]]));
                        fake_reply(req, 0, &fake_status(true, 2))
                    }
                    0x03 => {
                        h.closes += 1;
                        h.owner_port = None;
                        fake_reply(req, 0, &fake_status(false, 0))
                    }
                    0x04 => {
                        if std::mem::take(&mut h.release_once) {
                            h.owner_port = None;
                        }
                        fake_reply(req, 0, &[h.owner_port.is_some() as u8])
                    }
                    _ => fake_reply(req, hp::STATUS_BAD_PARAM, &[]),
                };
                let _ = ctrl.send_to(&reply, from);
            }
            while let Ok(n) = data.recv(&mut buf) {
                if let Some(reader) = CnlReader::parse(&buf[..n]) {
                    let mut h = hub.lock().unwrap();
                    h.received.extend(reader.map(|f| f.unwrap()));
                }
            }
        }
    }

    fn wait_until(what: &str, timeout: Duration, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + timeout;
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn status_state(path: &Path) -> Option<String> {
        let text = fs::read_to_string(path).ok()?;
        let at = text.find("\"state\": \"")? + 10;
        Some(text[at..].split('"').next()?.to_string())
    }

    /// The whole bridge against a fake hub on loopback: busy then open,
    /// frames both ways (error frames only towards the host), a released
    /// bus re-opened, CLOSE on stop.
    ///
    /// Needs a classic vcan that is up (no root needed then):
    /// `sudo ip link add vcanhb type vcan && sudo ip link set vcanhb mtu 16 up`,
    /// then `cargo test hub_bridge -- --ignored`. `AXOL_RT_TEST_VCAN`
    /// picks another interface.
    #[test]
    #[ignore = "needs a classic vcan interface (see the doc comment)"]
    fn bridges_a_vcan_to_a_fake_hub() {
        let iface = std::env::var("AXOL_RT_TEST_VCAN").unwrap_or_else(|_| "vcanhb".into());
        if !Path::new("/sys/class/net").join(&iface).exists() {
            eprintln!("skipping: no {iface} interface");
            return;
        }
        ensure_vcan(&iface, MTU_CLASSIC).expect("vcan up with MTU 16 (or run as root)");

        let ctrl = UdpSocket::bind("127.0.0.1:0").unwrap();
        let data = UdpSocket::bind("127.0.0.1:0").unwrap();
        let ctrl_port = ctrl.local_addr().unwrap().port();
        let to_bridge = data.try_clone().unwrap();
        let hub = Arc::new(Mutex::new(FakeHub {
            busy_answers: 1,
            ..FakeHub::default()
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let fake = std::thread::spawn({
            let (hub, stop) = (Arc::clone(&hub), Arc::clone(&stop));
            move || run_fake_hub(ctrl, data, hub, stop)
        });

        let status_dir =
            std::env::temp_dir().join(format!("hub-bridge-test-{}", std::process::id()));
        let cfg = Config {
            hub: Ipv4Addr::LOCALHOST,
            buses: vec![(0, iface.clone())],
            fd: false,
            bitrate: 1_000_000,
            data_bitrate: 5_000_000,
            lease_ms: 1000,
            status_dir: status_dir.clone(),
            ctrl_port,
        };
        let status_path = status_dir.join(format!("hub-bridge-{}.json", "46414B4548554221"));
        let bridge_stop = Arc::new(AtomicBool::new(false));
        let bridge_thread = std::thread::spawn({
            let stop = Arc::clone(&bridge_stop);
            move || bridge(&cfg, &stop, None)
        });

        // "busy" first, re-opened after the 200 ms backoff
        wait_until("busy in the status file", Duration::from_secs(2), || {
            status_state(&status_path).as_deref() == Some("busy") || hub.lock().unwrap().opens > 0
        });
        wait_until("the bus to open", Duration::from_secs(3), || {
            status_state(&status_path).as_deref() == Some("open")
        });
        assert_eq!(hub.lock().unwrap().opens, 1);

        // local socket -> hub; an error frame written locally never leaves
        let app = VcanSocket::open(&iface, false).unwrap();
        app.setsockopt(CAN_RAW_ERR_FILTER, 0x1FFF_FFFF).unwrap();
        let sent = [
            CanFrame::classic(0x5A1, &[1, 2, 3]),
            CanFrame::classic(CAN_EFF_FLAG | 0x1ABC_DE01, &[9]),
        ];
        app.send(&sent[0]).unwrap();
        let _ = app.send(&CanFrame::classic(CAN_ERR_FLAG | 0x20, &[0; 8]));
        app.send(&sent[1]).unwrap();
        wait_until("frames at the hub", Duration::from_secs(2), || {
            hub.lock().unwrap().received.len() >= 2
        });
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(hub.lock().unwrap().received, sent);

        // hub -> local socket, error frame included
        let port = hub.lock().unwrap().owner_port.unwrap();
        let from_hub = [
            CanFrame::classic(0x5B0, &[7, 7]),
            CanFrame::classic(CAN_ERR_FLAG | 0x20 | 0x200, &[0, 0, 0, 0, 0, 0, 8, 0]),
        ];
        let mut w = CnlWriter::new();
        w.reset(0);
        for f in &from_hub {
            assert!(w.add(f));
        }
        to_bridge.send_to(w.bytes(), ("127.0.0.1", port)).unwrap();
        let mut got = Vec::new();
        wait_until("frames on the vcan", Duration::from_secs(2), || {
            while let Ok(Some(f)) = app.recv() {
                if f.id == 0x5B0 || f.is_error() {
                    got.push(f);
                }
            }
            got.len() >= 2
        });
        assert_eq!(got, from_hub);

        // released by the hub -> re-opened with backoff
        hub.lock().unwrap().release_once = true;
        wait_until("a second OPEN", Duration::from_secs(3), || {
            hub.lock().unwrap().opens >= 2
        });
        wait_until("open again", Duration::from_secs(2), || {
            status_state(&status_path).as_deref() == Some("open")
        });

        // stop: CLOSE, status down
        bridge_stop.store(true, Ordering::SeqCst);
        bridge_thread.join().unwrap().unwrap();
        assert!(hub.lock().unwrap().closes >= 1);
        assert_eq!(status_state(&status_path).as_deref(), Some("down"));

        stop.store(true, Ordering::SeqCst);
        fake.join().unwrap();
        let _ = fs::remove_dir_all(status_dir);
    }
}
