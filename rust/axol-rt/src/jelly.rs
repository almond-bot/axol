//! Realtime wheel controller for the Jelly mobile base.
//!
//! Python owns VR mapping and the optional lift. This service owns the wheel
//! motor lifecycle, command watchdog, axis snap, vector slew, x-drive mix,
//! gyro heading hold, park/unpark state machine, and every wheel CAN frame.
//!
//! # The wheel CAN timeout is the runaway safety layer
//!
//! Every wheel is armed with the Damiao loss-of-comms alarm (`TIMEOUT`
//! register, `Config::can_timeout_ms`, RAM only and readback-verified) at
//! enable; a wheel that goes that long without a command frame faults
//! `LOST_COMM` and torques off by itself, whether or not this process is
//! still running. The loop's job is then to never feed that alarm with
//! anything but a live motion command:
//!
//! - While the Python target is fresh (`Config::timeout`) every tick sends
//!   one frame per wheel — velocity, or the parked MIT hold — which is what
//!   keeps the alarm fed.
//! - When the target goes stale (`Config::timeout`) while *driving*, the
//!   loop stops the base itself: it ramps the command to zero at
//!   `Config::stop_slew`, never replaying the stale command, and parks the
//!   wheels into the hold as soon as they are slow. The wheels stay enabled
//!   and every tick still sends one frame per wheel, so a short headset or
//!   Wi-Fi gap costs a stop, not a torque-off. A fresh target inside
//!   `Config::link_timeout` resumes from there with the normal slew.
//! - Only once the target has been stale for `Config::link_timeout` is the
//!   link treated as lost. Wheels that are still not parked then (parking
//!   off or failed) get one zero-velocity frame and then **silence**: no
//!   keepalive. The alarm trips and the wheels torque off. Once that has
//!   certainly happened (`can_timeout_ms` plus two ticks) and the wheels
//!   have stopped rolling they are re-enabled straight into the park hold
//!   (IMPEDANCE mode set *before* enable, so no velocity target can replay).
//! - Nothing here keeps the alarm fed except this loop's own ticks. If the
//!   Python side stops sending targets, the target ages out exactly as for a
//!   headset gap. If the Python side's socket closes, this service disables
//!   the wheels and exits. If this process dies or wedges, no frame reaches
//!   the wheels and the alarm torques them off within `can_timeout_ms`.
//! - A stationary hold is not a runaway risk, so a parked Jelly keeps its
//!   hold with or without a source — the hold frames are the one thing
//!   streamed unlinked, and they carry no velocity.
//! - When a fresh target arrives, wheels the alarm tripped (or that were
//!   torqued off any other way) are cleared and re-enabled (IMPEDANCE →
//!   enable → VELOCITY, so nothing stale replays) and the ramp restarts from
//!   rest. Other faults (over-current, thermal, under-voltage) are reported
//!   but never cleared blindly.
//!
//! # A position hold only where the position is true
//!
//! The hold streams the alarm forever, so a hold that drives the wheels is a
//! runaway the CAN timeout never catches. Damiao feedback folds positions
//! into ±PMAX, but the motor servos the MIT target against its own
//! multi-turn position, which keeps counting until power-off. After a few
//! minutes of driving one way, a hold at the reported position targeted
//! hundreds of radians from the wheel and drove the base at full torque.
//! So every park picks one of two holds (`Hold`):
//!
//! - `Hold::Position`: the firm `hold_kp`/`hold_kd` hold at the reported
//!   positions, only when each motor's own position register
//!   (`DM_REG_POSITION`) is inside 0.9·PMAX and agrees with the report
//!   (`anchor_problem`).
//! - `Hold::Brake` otherwise: zero stiffness, zero target, `hold_kd`
//!   damping. Its torque only opposes the wheel's speed, so no position,
//!   folded or not, can make it move the base. It can creep on a slope.
//!
//! Either way a parked wheel that moves is a runaway (`hold_runaway`): more
//! than `PARK_SLIP_MAX` off a position anchor, or faster than
//! `PARK_RUNAWAY_SPEED`. The wheels are disabled and parking stays off for
//! the session.

use crate::bringup;
use crate::can::CanSock;
use crate::proto::{self, MitRanges};
use crate::safety::{guarded_send, purge_tx_queue, SendOutcome};
use crate::txn;
use std::io::{self, Read, Write};
use std::net::Shutdown;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const IDS: [u8; 4] = [1, 2, 3, 4];
const PMAX: f64 = 400.0;
const PARK_MAX_SPEED: f64 = 0.5;
/// A parked wheel faster than this (rad/s) is a runaway. Neither hold drives
/// a still wheel, so it can only come from a hard shove, an unstable hold or a
/// wrong target.
const PARK_RUNAWAY_SPEED: f64 = 3.0;
/// How far a wheel under the position hold may move off its anchor (rad,
/// about a third of a turn). A working hold saturates at TMAX well inside
/// this (10 Nm / kp 60 ≈ 0.2 rad).
const PARK_SLIP_MAX: f64 = 2.0;
/// Damiao register holding the motor's own multi-turn position (float, rad).
/// Unlike the feedback frame it is not folded into ±PMAX, and it is what the
/// MIT loop servos a position target against.
const DM_REG_POSITION: u8 = 80;
/// Largest gap between the feedback position and `DM_REG_POSITION` a position
/// anchor accepts (rad). Covers the few ms between the two reads on a wheel
/// still creeping under `PARK_MAX_SPEED`; a fold is 2·PMAX.
const ANCHOR_TOLERANCE: f64 = 0.5;
const DM_REG_WRITE: u8 = 0x55;
/// Damiao loss-of-comms alarm register: uint32, 50 µs ticks, 0 disables.
const DM_REG_TIMEOUT: u8 = 9;
const DM_TIMEOUT_MS_PER_TICK: f64 = 0.05;
/// Control-mode register values.
const MODE_MIT: u32 = 1;
const MODE_VELOCITY: u32 = 3;
/// Feedback status nibbles the loop clears and re-enables on its own: the two
/// the CAN timeout leaves behind. Anything else is a real fault that stays put
/// until an operator looks.
const STATUS_DISABLED: u8 = 0x0;
const STATUS_ENABLED: u8 = 0x1;
const STATUS_LOST_COMM: u8 = 0xD;
/// Minimum spacing between wheel re-enable attempts while the source is live
/// but a wheel keeps reporting a fault (dead bus, motor unpowered). Each
/// attempt is several CAN round trips, so it must not run every tick.
const WHEEL_RECOVER_MIN: Duration = Duration::from_secs(1);
/// Spacing of attempts to anchor tripped wheels into the park hold while no
/// source is attached (a base still rolling on a slope is retried until it
/// settles).
const PARK_RETRY: Duration = Duration::from_millis(200);
/// Per-wheel request/response budget for the explicit feedback polls used
/// while the wheels are not being streamed (tripped or torqued off).
const POLL_TIMEOUT: Duration = Duration::from_millis(20);
/// Settle between the register/enable writes of a re-enable sequence so the
/// motor applies each before the next arrives.
const ENABLE_STEP_SETTLE: Duration = Duration::from_millis(5);
static SIGNAL_STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    SIGNAL_STOP.store(true, Ordering::SeqCst);
}

#[derive(Clone, Copy, Debug)]
struct Config {
    max_speed: f64,
    turn_scale: f64,
    slew: f64,
    axis_snap_deg: f64,
    yaw_gain: f64,
    yaw_max: f64,
    /// Stiffness of the position hold (Nm/rad); 0 always brakes instead.
    hold_kp: f64,
    /// Damping of both holds (Nm·s/rad); 0 disables parking.
    hold_kd: f64,
    frequency: f64,
    /// Seconds a target stays fresh. Past it, a driving base ramps to a stop
    /// and parks with the wheels still enabled.
    timeout: f64,
    can_timeout_ms: f64,
    /// Ramp (normalized command per second) used to stop on a stale target.
    stop_slew: f64,
    /// Seconds without a fresh target before the link counts as lost and
    /// wheels that are not parked go quiet (the CAN alarm torques them off).
    /// Equal to `timeout` skips the ramp-and-hold stop.
    link_timeout: f64,
}

#[derive(Clone, Copy)]
struct Target {
    vx: f64,
    vy: f64,
    wz: f64,
    at: Instant,
}
#[derive(Clone, Copy)]
struct Yaw {
    rate: f64,
    at: Instant,
}
#[derive(Clone, Copy, Default)]
struct Inputs {
    target: Option<Target>,
    yaw: Option<Yaw>,
}

fn read_message(stream: &mut UnixStream) -> io::Result<Option<Vec<u8>>> {
    let mut header = [0u8; 4];
    match stream.read_exact(&mut header) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let n = u32::from_le_bytes(header) as usize;
    if n == 0 || n > 4096 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad Jelly message size",
        ));
    }
    let mut body = vec![0; n];
    stream.read_exact(&mut body)?;
    Ok(Some(body))
}
fn write_message(stream: &Arc<Mutex<UnixStream>>, body: &[u8]) -> io::Result<()> {
    let mut s = stream.lock().unwrap();
    s.write_all(&(body.len() as u32).to_le_bytes())?;
    s.write_all(body)
}
fn write_error(stream: &Arc<Mutex<UnixStream>>, error: &str) {
    let mut p = vec![b'E'];
    p.extend_from_slice(error.as_bytes());
    let _ = write_message(stream, &p);
}
fn f64_at(data: &[u8], at: usize) -> io::Result<f64> {
    data.get(at..at + 8)
        .and_then(|v| v.try_into().ok())
        .map(f64::from_le_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated Jelly message"))
}
fn parse_config(data: &[u8]) -> io::Result<Config> {
    if data.len() != 104 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Jelly config must contain 13 f64 values",
        ));
    }
    let c = Config {
        max_speed: f64_at(data, 0)?,
        turn_scale: f64_at(data, 8)?,
        slew: f64_at(data, 16)?,
        axis_snap_deg: f64_at(data, 24)?,
        yaw_gain: f64_at(data, 32)?,
        yaw_max: f64_at(data, 40)?,
        hold_kp: f64_at(data, 48)?,
        hold_kd: f64_at(data, 56)?,
        frequency: f64_at(data, 64)?,
        timeout: f64_at(data, 72)?,
        can_timeout_ms: f64_at(data, 80)?,
        stop_slew: f64_at(data, 88)?,
        link_timeout: f64_at(data, 96)?,
    };
    if !(1.0..=500.0).contains(&c.frequency)
        || !(c.timeout.is_finite() && c.timeout > 0.0)
        || c.max_speed < 0.0
        || c.slew < 0.0
        || !(c.hold_kp.is_finite() && c.hold_kp >= 0.0)
        || !(c.hold_kd.is_finite() && c.hold_kd >= 0.0)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Jelly config values",
        ));
    }
    if !(c.stop_slew.is_finite() && c.stop_slew > 0.0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Jelly stop_slew must be a positive number",
        ));
    }
    if !(c.link_timeout.is_finite() && c.link_timeout >= c.timeout) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Jelly link_timeout ({} s) must be a number at least command_timeout ({} s)",
                c.link_timeout, c.timeout
            ),
        ));
    }
    // The motor-side timeout is the safety layer; refuse a config that
    // disables it or that the command stream cannot reliably feed.
    let period_ms = 1000.0 / c.frequency;
    if !(c.can_timeout_ms.is_finite() && c.can_timeout_ms > 0.0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Jelly can_timeout_ms must be a positive number — the wheel \
             loss-of-comms alarm is the runaway safety layer and cannot be disabled",
        ));
    }
    if c.can_timeout_ms < 2.0 * period_ms {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Jelly can_timeout_ms ({} ms) must be at least twice the command \
                 period ({period_ms} ms at {} Hz), or a single late tick trips the wheels",
                c.can_timeout_ms, c.frequency
            ),
        ));
    }
    Ok(c)
}

/// Whether a feedback status nibble is one the loop may clear and re-enable.
fn recoverable(status: u8) -> bool {
    status == STATUS_DISABLED || status == STATUS_LOST_COMM
}

fn status_name(status: u8) -> &'static str {
    match status {
        STATUS_DISABLED => "disabled",
        STATUS_ENABLED => "enabled",
        0x8 => "over-voltage",
        0x9 => "under-voltage",
        0xA => "over-current",
        0xB => "mos-over-temp",
        0xC => "rotor-over-temp",
        STATUS_LOST_COMM => "lost-comm",
        0xE => "overload",
        _ => "unknown",
    }
}

pub fn run(socket_path: &str, iface: &str) -> io::Result<()> {
    SIGNAL_STOP.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
    let _ = std::fs::remove_file(socket_path);
    let listener = UnixListener::bind(socket_path)?;
    let (mut stream, _) = listener.accept()?;
    let output = Arc::new(Mutex::new(stream.try_clone()?));
    let Some(first) = read_message(&mut stream)? else {
        return Ok(());
    };
    if first.first() != Some(&b'C') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Jelly expected config first",
        ));
    }
    let cfg = parse_config(&first[1..])?;
    let inputs = Arc::new(Mutex::new(Inputs::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let controller = std::thread::spawn({
        let inputs = Arc::clone(&inputs);
        let stop = Arc::clone(&stop);
        let output = Arc::clone(&output);
        let iface = iface.to_owned();
        move || {
            if let Err(e) = control_loop(&iface, cfg, &inputs, &stop, &output) {
                write_error(&output, &e.to_string());
                let _ = output.lock().unwrap().shutdown(Shutdown::Both);
            } else if SIGNAL_STOP.load(Ordering::SeqCst) {
                let _ = output.lock().unwrap().shutdown(Shutdown::Both);
            }
        }
    });
    let result = (|| -> io::Result<()> {
        while let Some(p) = read_message(&mut stream)? {
            match p.first().copied() {
                Some(b'T') if p.len() == 33 => {
                    let age = f64_at(&p, 25)?.max(0.0);
                    inputs.lock().unwrap().target = Some(Target {
                        vx: f64_at(&p, 1)?.clamp(-1.0, 1.0),
                        vy: f64_at(&p, 9)?.clamp(-1.0, 1.0),
                        wz: f64_at(&p, 17)?.clamp(-1.0, 1.0),
                        at: Instant::now()
                            .checked_sub(Duration::from_secs_f64(age))
                            .unwrap_or_else(Instant::now),
                    });
                }
                Some(b'Y') if p.len() == 17 => {
                    let age = f64_at(&p, 9)?.max(0.0);
                    inputs.lock().unwrap().yaw = Some(Yaw {
                        rate: f64_at(&p, 1)?,
                        at: Instant::now()
                            .checked_sub(Duration::from_secs_f64(age))
                            .unwrap_or_else(Instant::now),
                    });
                }
                Some(b'Q') if p.len() == 1 => break,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unknown Jelly message",
                    ))
                }
            }
        }
        Ok(())
    })();
    stop.store(true, Ordering::Release);
    let _ = controller.join();
    let _ = std::fs::remove_file(socket_path);
    result
}

fn write_register(sock: &CanSock, id: u8, rid: u8, value: [u8; 4]) -> io::Result<()> {
    let mut p = [0u8; 8];
    p[0] = id;
    p[2] = DM_REG_WRITE;
    p[3] = rid;
    p[4..].copy_from_slice(&value);
    sock.send(proto::DM_REG_ARB, &p)
}
fn set_mode(sock: &CanSock, mode: u32) -> io::Result<()> {
    set_mode_for(sock, &IDS, mode)
}
fn set_mode_for(sock: &CanSock, ids: &[u8], mode: u32) -> io::Result<()> {
    for &id in ids {
        write_register(sock, id, proto::DM_REG_CTRL_MODE, mode.to_le_bytes())?;
    }
    Ok(())
}

/// Write the loss-of-comms alarm to every wheel and verify the readback.
///
/// RAM-only on purpose: re-asserted on every enable, so the safety layer never
/// depends on what a motor happens to have in flash. A wheel that does not
/// read back the requested value fails the enable — driving with an
/// unverified timeout is exactly the runaway case.
fn arm_can_timeout(sock: &CanSock, can_timeout_ms: f64) -> io::Result<()> {
    let ticks = (can_timeout_ms / DM_TIMEOUT_MS_PER_TICK).round() as u32;
    for id in IDS {
        write_register(sock, id, DM_REG_TIMEOUT, ticks.to_le_bytes())?;
    }
    let mut mismatched = Vec::new();
    for id in IDS {
        let readback = bringup::read_dm_register(sock, id as u16, DM_REG_TIMEOUT)?;
        if readback.round() as u32 != ticks {
            mismatched.push(format!(
                "wheel {id}={}ms",
                readback * DM_TIMEOUT_MS_PER_TICK
            ));
        }
    }
    if !mismatched.is_empty() {
        return Err(io::Error::other(format!(
            "Jelly wheel CAN timeout readback mismatch (wanted {can_timeout_ms} ms): {} — \
             refusing to drive without the loss-of-comms safety layer",
            mismatched.join(", ")
        )));
    }
    Ok(())
}

/// Put torqued-off `ids` into MIT mode with their command state zeroed.
///
/// A Damiao keeps its last command target across a fault or a torque-off and
/// the enable alone can act on it; only a control-mode *change* zeroes the
/// command state, and writing the mode a wheel is already in is not one. A
/// wheel disabled out of a park hold is still in MIT with that hold latched
/// (after a runaway trip, the very target that ran away), so VELOCITY is
/// written first to guarantee the MIT write is a change. Both are harmless
/// while the wheels are torqued off.
fn mit_zeroed(sock: &CanSock, ids: &[u8]) -> io::Result<()> {
    set_mode_for(sock, ids, MODE_VELOCITY)?;
    std::thread::sleep(ENABLE_STEP_SETTLE);
    set_mode_for(sock, ids, MODE_MIT)?;
    std::thread::sleep(ENABLE_STEP_SETTLE);
    Ok(())
}

/// Enable `ids` into VELOCITY mode without replaying a stale target.
///
/// MIT first with the command state zeroed (`mit_zeroed`; zero gains,
/// torque-free), clear the fault, enable, then switch to VELOCITY — a second
/// zeroing — so the first thing the wheel acts on is the next frame this loop
/// sends.
fn enable_for_velocity(sock: &CanSock, ids: &[u8]) -> io::Result<()> {
    mit_zeroed(sock, ids)?;
    for &id in ids {
        sock.send(id as u16, &proto::DM_CLEAR_ERRORS)?;
    }
    std::thread::sleep(ENABLE_STEP_SETTLE);
    for &id in ids {
        sock.send(id as u16, &proto::DM_ENABLE)?;
    }
    std::thread::sleep(ENABLE_STEP_SETTLE);
    set_mode_for(sock, ids, MODE_VELOCITY)?;
    std::thread::sleep(ENABLE_STEP_SETTLE);
    Ok(())
}

/// Ask every wheel for a feedback frame (request/response, no command) and
/// record position, velocity, and status for the ones that answer.
///
/// Used while the wheels are *not* being streamed — tripped or torqued off —
/// where the echo-driven `collect_feedback` has nothing to collect. Returns
/// which wheels answered; a silent wheel keeps its previous values.
///
/// Anything already queued is discarded first: a wheel echoes a feedback
/// frame for every clear-errors / enable / disable command too, and such an
/// echo (carrying the status from *before* the enable) would otherwise
/// satisfy the request and be taken for the wheel's current state.
fn poll_feedback(
    sock: &CanSock,
    ranges: &[MitRanges; 4],
    positions: &mut [f64; 4],
    velocities: &mut [f64; 4],
    statuses: &mut [u8; 4],
) -> io::Result<[bool; 4]> {
    sock.drain_nonblocking()?;
    let mut answered = [false; 4];
    for (i, id) in IDS.into_iter().enumerate() {
        if let Some((data, _)) = txn::dm_request_feedback(sock, id as u16, POLL_TIMEOUT)? {
            let d =
                proto::dm_decode_feedback(&data, ranges[i].p_max, ranges[i].v_max, ranges[i].t_max);
            positions[i] = d.position;
            velocities[i] = d.velocity;
            statuses[i] = d.status;
            answered[i] = true;
        }
    }
    Ok(answered)
}
fn velocity_frame(v: f64) -> [u8; 8] {
    let mut p = [0; 8];
    p[..4].copy_from_slice(&(v as f32).to_le_bytes());
    p
}
fn mix(vx: f64, vy: f64, wz: f64, cfg: Config) -> [f64; 4] {
    let w = wz * cfg.turn_scale;
    let mut raw = [vx - vy - w, -(vx + vy + w), vx + vy - w, -(vx - vy + w)];
    let scale = raw.iter().fold(1.0f64, |a, v| a.max(v.abs()));
    for v in &mut raw {
        *v = *v / scale * cfg.max_speed;
    }
    raw
}
fn snap(mut vx: f64, mut vy: f64, deg: f64) -> (f64, f64) {
    if deg > 0.0 && (vx != 0.0 || vy != 0.0) {
        let h = vy.atan2(vx);
        let q = std::f64::consts::FRAC_PI_2;
        let near = (h / q).round() * q;
        if (h - near).abs() <= deg.to_radians() {
            let mag = vx.hypot(vy);
            vx = mag * near.cos();
            vy = mag * near.sin();
        }
    }
    (vx, vy)
}
fn collect_feedback(
    sock: &CanSock,
    ranges: &[MitRanges; 4],
    positions: &mut [f64; 4],
    velocities: &mut [f64; 4],
    statuses: &mut [u8; 4],
    deadline: Instant,
) -> io::Result<usize> {
    let mut seen = [false; 4];
    while seen.iter().any(|value| !value) {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let Some(f) = sock.recv_timeout(deadline - now)? else {
            break;
        };
        if !(0x11..=0x14).contains(&f.id) {
            continue;
        }
        let i = (f.id - 0x11) as usize;
        if f.data[1] <= 0x0f && matches!(f.data[2], 0x33 | 0x55 | 0xaa | 0xcc) {
            continue;
        }
        let d =
            proto::dm_decode_feedback(&f.data, ranges[i].p_max, ranges[i].v_max, ranges[i].t_max);
        seen[i] = true;
        positions[i] = d.position;
        velocities[i] = d.velocity;
        statuses[i] = d.status;
    }
    Ok(seen.into_iter().filter(|value| *value).count())
}

/// Once the first enable may have reached a wheel, every exit must return all
/// wheels to velocity mode, command zero speed, and disable them.  Arming the
/// guard before the send also covers a write whose result is ambiguous.
struct WheelDisableGuard<'a> {
    sock: &'a CanSock,
    iface: &'a str,
    armed: bool,
    bus_dead: bool,
}

impl Drop for WheelDisableGuard<'_> {
    fn drop(&mut self) {
        if !self.armed || self.bus_dead {
            return;
        }
        let mut cleanup_failed = false;
        // A wheel whose CAN timeout tripped while the source was away sits in
        // LOST_COMM; the torque-off below is only confirmable from a clean
        // DISABLED status, so clear the fault first.
        for id in IDS {
            if let Err(err) = self.sock.send(id as u16, &proto::DM_CLEAR_ERRORS) {
                cleanup_failed = true;
                eprintln!(
                    "{}: wheel 0x{id:02X} rollback clear-errors failed: {err}",
                    self.iface
                );
            }
        }
        if let Err(err) = set_mode(self.sock, MODE_VELOCITY) {
            cleanup_failed = true;
            eprintln!("{}: wheel rollback mode switch failed: {err}", self.iface);
        }
        for id in IDS {
            if let Err(err) = self.sock.send(0x200 + id as u16, &velocity_frame(0.0)) {
                cleanup_failed = true;
                eprintln!(
                    "{}: wheel 0x{id:02X} rollback zero failed: {err}",
                    self.iface
                );
            }
            for _ in 0..3 {
                if let Err(err) = self.sock.send(id as u16, &proto::DM_DISABLE) {
                    cleanup_failed = true;
                    eprintln!(
                        "{}: wheel 0x{id:02X} rollback disable failed: {err}",
                        self.iface
                    );
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        if cleanup_failed {
            let purged = purge_tx_queue(self.iface);
            eprintln!(
                "{}: wheel rollback had failed writes{}",
                self.iface,
                if purged {
                    "; stale TX queue purged"
                } else {
                    "; QUEUE PURGE FAILED, flap the interface before re-powering"
                }
            );
        }
    }
}

/// Everything the loop knows about one wheel set between ticks.
struct Wheels {
    ranges: [MitRanges; 4],
    pos: [f64; 4],
    vel: [f64; 4],
    /// Feedback status nibble per wheel, from the last echo or poll.
    status: [u8; 4],
    /// Which wheels answered the last explicit poll (`poll_feedback`).
    answered: [bool; 4],
}

/// Continuous wheel angles for the status packet (rad, zero at the first
/// feedback of the session). Damiao feedback folds each position into ±PMAX;
/// samples taken a status interval apart are far closer than one fold, so the
/// shortest step between two of them is the wheel's true motion.
#[derive(Default)]
struct Odometer {
    last: Option<[f64; 4]>,
    total: [f64; 4],
}

/// `CLOCK_MONOTONIC` in seconds: the clock Python's `time.monotonic()` reads,
/// so the status packet can say when its wheel sample was taken.
pub(crate) fn monotonic_s() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, writable timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

impl Odometer {
    fn update(&mut self, pos: &[f64; 4], ranges: &[MitRanges; 4]) -> [f64; 4] {
        match self.last {
            None => self.total = [0.0; 4],
            Some(last) => {
                for i in 0..4 {
                    let span = 2.0 * ranges[i].p_max;
                    let mut step = pos[i] - last[i];
                    if span > 0.0 {
                        step -= span * (step / span).round();
                    }
                    self.total[i] += step;
                }
            }
        }
        self.last = Some(*pos);
        self.total
    }
}

impl Wheels {
    fn any_tripped(&self) -> bool {
        self.status.iter().any(|s| recoverable(*s))
    }
    fn faults(&self) -> Vec<String> {
        IDS.iter()
            .enumerate()
            .filter(|(i, _)| !self.answered[*i] || self.status[*i] != STATUS_ENABLED)
            .map(|(i, id)| {
                if self.answered[i] {
                    format!("wheel {id}={}", status_name(self.status[i]))
                } else {
                    format!("wheel {id}=silent")
                }
            })
            .collect()
    }
}

/// Which park hold the wheels are under (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hold {
    /// Firm hold at these reported positions, verified against the motors.
    Position([f64; 4]),
    /// Damping only: no stiffness, no target.
    Brake,
}

/// Switch the wheels to an MIT park hold: `Hold::Position` when
/// `anchor_problem` finds nothing wrong (and `hold_kp` is set), else
/// `Hold::Brake`, logged once per session via `brake_noted`.
///
/// Returns `None` while a wheel is still measurably moving or did not answer
/// (the caller retries).
///
/// With `reenable` the wheels are expected to be torqued off (their CAN
/// timeout tripped after the source went away): they are polled for fresh
/// state, the mode is switched to MIT *first* (`mit_zeroed`: a mode change
/// zeroes the motor's command state, and MIT with zero gains is torque-free)
/// and only
/// then cleared and re-enabled, so no velocity target can be replayed by the
/// enable. The hold frames that follow are the only thing they then act on.
/// The re-enable is then confirmed by a fresh poll: every wheel must report
/// `ENABLED`, or the attempt is an error (the caller reports it and retries).
/// That poll also consumes the feedback echoes the clear/enable commands
/// produced, so the hold-frame echoes collected next are the wheels' current
/// state rather than a stale pre-enable `DISABLED`.
fn park(
    sock: &CanSock,
    iface: &str,
    cfg: &Config,
    wheels: &mut Wheels,
    brake_noted: &mut bool,
    reenable: bool,
) -> io::Result<Option<Hold>> {
    if reenable {
        wheels.answered = poll_feedback(
            sock,
            &wheels.ranges,
            &mut wheels.pos,
            &mut wheels.vel,
            &mut wheels.status,
        )?;
        if wheels.answered.iter().any(|a| !a) {
            return Ok(None);
        }
    }
    if wheels.vel.iter().any(|v| v.abs() > PARK_MAX_SPEED) {
        return Ok(None);
    }
    let brake_reason = if cfg.hold_kp <= 0.0 {
        Some("hold_kp is 0".to_owned())
    } else {
        match read_positions(sock) {
            Ok(internal) => anchor_problem(&wheels.pos, &internal),
            Err(err) => Some(err.to_string()),
        }
    };
    if let Some(reason) = &brake_reason {
        if !*brake_noted {
            eprintln!(
                "{iface}: Jelly park hold is braking only ({reason}) — a parked Jelly \
                 can creep on a slope. Power-cycle the base to restore the firm hold."
            );
        }
        *brake_noted = true;
    }
    if reenable {
        // Torqued off out of a lapsed hold the wheels may still be in MIT
        // with that hold latched; force a real mode change before enabling.
        mit_zeroed(sock, &IDS)?;
        for id in IDS {
            sock.send(id as u16, &proto::DM_CLEAR_ERRORS)?;
        }
        std::thread::sleep(ENABLE_STEP_SETTLE);
        for id in IDS {
            sock.send(id as u16, &proto::DM_ENABLE)?;
        }
        std::thread::sleep(ENABLE_STEP_SETTLE);
        wheels.answered = poll_feedback(
            sock,
            &wheels.ranges,
            &mut wheels.pos,
            &mut wheels.vel,
            &mut wheels.status,
        )?;
        let faults = wheels.faults();
        if !faults.is_empty() {
            // Left as they are: MIT mode with zero gains is torque-free and
            // the loss-of-comms alarm torques off whatever did enable.
            return Err(io::Error::other(format!(
                "wheels not enabled after re-enable: {}",
                faults.join(", ")
            )));
        }
    } else {
        // Enabled wheels driving in VELOCITY: switching to MIT is a change,
        // so it zeroes the velocity target before the first hold frame.
        set_mode(sock, MODE_MIT)?;
    }
    Ok(Some(match brake_reason {
        None => Hold::Position(wheels.pos),
        Some(_) => Hold::Brake,
    }))
}

/// Read every wheel's own multi-turn position (`DM_REG_POSITION`).
///
/// Short per-wheel budget: this runs inside a control tick, and a wheel that
/// does not answer only means the park brakes instead.
fn read_positions(sock: &CanSock) -> io::Result<[f64; 4]> {
    let mut out = [0.0; 4];
    'wheels: for (i, id) in IDS.into_iter().enumerate() {
        for _ in 0..3 {
            if let Some((value, _)) =
                txn::dm_read_register(sock, id as u16, DM_REG_POSITION, POLL_TIMEOUT)?
            {
                out[i] = value;
                continue 'wheels;
            }
        }
        return Err(io::Error::other(format!(
            "wheel {id} position register did not answer"
        )));
    }
    Ok(out)
}

/// Why a position hold at the `reported` (feedback) positions would not hold
/// the wheels still, or `None` when it would. `internal` is each motor's own
/// multi-turn position, the one its MIT loop compares the target against.
fn anchor_problem(reported: &[f64; 4], internal: &[f64; 4]) -> Option<String> {
    for i in 0..4 {
        if !internal[i].is_finite() || internal[i].abs() > 0.9 * PMAX {
            return Some(format!(
                "wheel {} is at {:.0} rad, near the ±{PMAX:.0} rad position range",
                IDS[i], internal[i]
            ));
        }
        if (internal[i] - reported[i]).abs() > ANCHOR_TOLERANCE {
            return Some(format!(
                "wheel {} reports {:.2} rad but is at {:.2} rad",
                IDS[i], reported[i], internal[i]
            ));
        }
    }
    None
}

/// One wheel's frame under `hold`.
fn hold_frame(hold: &Hold, i: usize, cfg: &Config, ranges: &MitRanges) -> [u8; 8] {
    match hold {
        Hold::Position(anchor) => {
            proto::mit_encode(anchor[i], 0.0, cfg.hold_kp, cfg.hold_kd, 0.0, ranges)
        }
        Hold::Brake => proto::mit_encode(0.0, 0.0, 0.0, cfg.hold_kd, 0.0, ranges),
    }
}

/// The first parked wheel that is running away under `hold`, and how.
fn hold_runaway(hold: &Hold, pos: &[f64; 4], vel: &[f64; 4]) -> Option<(usize, String)> {
    for i in 0..4 {
        if vel[i].abs() > PARK_RUNAWAY_SPEED {
            return Some((i, format!("spinning at {:+.1} rad/s", vel[i])));
        }
        if let Hold::Position(anchor) = hold {
            if (pos[i] - anchor[i]).abs() > PARK_SLIP_MAX {
                return Some((i, format!("{:+.1} rad off its anchor", pos[i] - anchor[i])));
            }
        }
    }
    None
}

/// Clear and re-enable wheels the CAN timeout (or a torque-off) left faulted,
/// so a returning command source can drive again.
///
/// Polls every wheel and re-runs the enable sequence on those reporting
/// `DISABLED` or `LOST_COMM`, then polls again so the cached status reflects
/// the re-enabled state. Other faults are reported and left alone — an
/// over-current or thermal trip is not ours to clear blindly.
///
/// Returns `(healthy, touched)`: whether every wheel is now enabled and
/// fault-free, and whether any wheel was actually re-enabled (the caller only
/// restarts its slew ramp / park state in that case).
fn recover_wheels(
    sock: &CanSock,
    iface: &str,
    wheels: &mut Wheels,
    last_faults: &mut Vec<String>,
) -> io::Result<(bool, bool)> {
    wheels.answered = poll_feedback(
        sock,
        &wheels.ranges,
        &mut wheels.pos,
        &mut wheels.vel,
        &mut wheels.status,
    )?;
    let tripped: Vec<u8> = IDS
        .iter()
        .enumerate()
        .filter(|(i, _)| wheels.answered[*i] && recoverable(wheels.status[*i]))
        .map(|(_, id)| *id)
        .collect();
    let touched = !tripped.is_empty();
    if touched {
        eprintln!(
            "{iface}: Jelly re-enabling wheels after loss-of-comms trip: {}",
            tripped
                .iter()
                .map(|id| format!("wheel {id}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        enable_for_velocity(sock, &tripped)?;
        wheels.answered = poll_feedback(
            sock,
            &wheels.ranges,
            &mut wheels.pos,
            &mut wheels.vel,
            &mut wheels.status,
        )?;
    }
    let faults = wheels.faults();
    if !faults.is_empty() && faults != *last_faults {
        if wheels.answered.iter().all(|a| !a) {
            eprintln!(
                "{iface}: Jelly wheels not answering — the base stays torqued off until they do"
            );
        } else {
            eprintln!(
                "{iface}: Jelly wheel fault(s) the loop will not clear on its own: {}",
                faults.join(", ")
            );
        }
    }
    let healthy = faults.is_empty();
    *last_faults = faults;
    Ok((healthy, touched))
}

/// What the loop does with the command source this tick.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// Fresh target: drive it.
    Live,
    /// Stale target inside `link_timeout` on a base that was driving (or is
    /// already stopping): ramp to zero at `stop_slew` and park, wheels on.
    Stopping,
    /// No target, or the link is lost: motion is off; only a park hold
    /// streams (see the module docs).
    Lost,
}

/// Decide the tick's [`Phase`] from the target's age (seconds, `None` before
/// the first target) and the previous tick's state. `parked` is whether a
/// park hold is active; `tripped` whether any wheel has dropped out of
/// enable. A base parked when its target goes stale keeps its hold in
/// `Lost`, and a tripped wheel ends a stop early so the lost path can
/// re-anchor it.
fn link_phase(
    target_age: Option<f64>,
    linked: bool,
    stopping: bool,
    parked: bool,
    tripped: bool,
    cfg: &Config,
) -> Phase {
    match target_age {
        Some(age) if age <= cfg.timeout => Phase::Live,
        Some(age) if age <= cfg.link_timeout && (stopping || (linked && !parked)) && !tripped => {
            Phase::Stopping
        }
        _ => Phase::Lost,
    }
}

/// Move `cmd` toward `target` by at most `max_delta` (one vector limit across
/// translation and rotation together).
fn slew_toward(cmd: &mut [f64; 3], target: [f64; 3], max_delta: f64) {
    let delta = [target[0] - cmd[0], target[1] - cmd[1], target[2] - cmd[2]];
    let norm = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
    let k = if norm > max_delta && norm > 0.0 {
        max_delta / norm
    } else {
        1.0
    };
    for i in 0..3 {
        cmd[i] += delta[i] * k;
    }
}

fn control_loop(
    iface: &str,
    cfg: Config,
    inputs: &Mutex<Inputs>,
    stop: &AtomicBool,
    output: &Arc<Mutex<UnixStream>>,
) -> io::Result<()> {
    let sock = CanSock::open(iface)?;
    sock.set_send_timeout(Duration::from_millis(20))?;
    let _ = sock.drain();
    for id in IDS {
        sock.send(id as u16, &proto::DM_CLEAR_ERRORS)?;
    }
    // Arm the loss-of-comms alarm first (RAM only, so it is re-applied every
    // session and never depends on flash state), and prove every wheel took
    // it before any torque is applied.
    arm_can_timeout(&sock, cfg.can_timeout_ms)?;
    // Widen the position-mapping range (RAM only) before the ranges are read
    // back. Positions are only reported; nothing here acts on them.
    for id in IDS {
        write_register(&sock, id, proto::DM_REG_PMAX, (PMAX as f32).to_le_bytes())?;
    }
    let mut wheels = Wheels {
        ranges: [MitRanges {
            p_max: PMAX,
            v_max: 45.0,
            kp_max: 500.0,
            kd_max: 5.0,
            t_max: 18.0,
        }; 4],
        pos: [0.0; 4],
        vel: [0.0; 4],
        status: [STATUS_DISABLED; 4],
        answered: [false; 4],
    };
    // This guard predates the first enable attempt so any later register,
    // mode, command, feedback, or IPC failure rolls the wheels back.
    let mut disable = WheelDisableGuard {
        sock: &sock,
        iface,
        armed: false,
        bus_dead: false,
    };
    for (i, id) in IDS.into_iter().enumerate() {
        wheels.ranges[i].p_max = bringup::read_dm_register(&sock, id as u16, proto::DM_REG_PMAX)?;
        wheels.ranges[i].v_max = bringup::read_dm_register(&sock, id as u16, proto::DM_REG_VMAX)?;
        wheels.ranges[i].t_max = bringup::read_dm_register(&sock, id as u16, proto::DM_REG_TMAX)?;
    }
    // Bracketed enable (MIT → clear → enable → VELOCITY): a wheel left in
    // VELOCITY mode by a crashed session never replays its old target.
    disable.armed = true;
    enable_for_velocity(&sock, &IDS)?;
    let period = Duration::from_secs_f64(1.0 / cfg.frequency);
    let mut cmd = [0.0; 3];
    let mut hold: Option<Hold> = None;
    let mut brake_noted = false;
    let mut park_failed = false;
    let mut send_failed = false;
    let mut yaw_err = 0.0;
    let mut yaw_bias = 0.0;
    let mut next = Instant::now() + period;
    let mut next_status = Instant::now();
    let mut odometer = Odometer::default();
    // When all four wheels last answered in the same tick (`monotonic_s`), or
    // 0 before the first time. A reader extrapolates the angles from here with
    // the measured speeds, so a sample is placed in time to well under the
    // 20 ms the loop runs at.
    let mut wheels_fed_at = 0.0;
    let mut enobufs = None;
    // The enable sequence above was echoed with feedback frames; drop them so
    // the reply count below is for these zero-velocity frames.
    sock.drain_nonblocking()?;
    for id in IDS {
        sock.send(0x200 + id as u16, &velocity_frame(0.0))?;
    }
    let initial_feedback = collect_feedback(
        &sock,
        &wheels.ranges,
        &mut wheels.pos,
        &mut wheels.vel,
        &mut wheels.status,
        Instant::now() + Duration::from_millis(200),
    )?;
    if initial_feedback != IDS.len() {
        return Err(io::Error::other(format!(
            "Jelly startup received {initial_feedback}/{} wheel replies",
            IDS.len()
        )));
    }
    eprintln!(
        "{iface}: Jelly wheels enabled (loss-of-comms alarm {} ms: the wheels torque off \
         on their own when the command stream stops)",
        cfg.can_timeout_ms
    );
    write_message(output, b"R")?;

    // Source-link state (see the module docs).
    let mut linked = false; // the target was fresh on the previous tick
    let mut stopping = false; // stale while driving: stopping, wheels on (`Phase::Stopping`)
    let mut stop_since = Instant::now();
    let mut wheels_ok = true; // every wheel enabled and healthy
    let mut last_faults: Vec<String> = Vec::new();
    let mut next_recover = Instant::now();
    // The trip is certain this long after the last velocity frame; then the
    // wheels are torque-off and merely need to stop rolling before being
    // anchored into the park hold.
    let trip_settle = Duration::from_secs_f64(cfg.can_timeout_ms / 1e3) + 2 * period;
    // Unlinked and not holding: when the last velocity frame went out, and
    // when to next try anchoring. Freshly enabled wheels have never been given
    // a velocity, so with no source yet they are anchored on the very first
    // tick rather than left to trip first.
    let t0 = Instant::now();
    let mut silent_since = t0.checked_sub(trip_settle).unwrap_or(t0);
    let mut next_park = t0;

    // One guarded frame per wheel; a stall is the e-stop path. Whatever is
    // still queued on the socket — a reply that missed the previous tick's
    // window, or the echoes a clear/enable sequence produced — is discarded
    // first, so the feedback collected after this batch is the wheels'
    // answer to *this* batch. (Without that a pre-enable DISABLED echo was
    // read as the hold's status and dropped the park hold every tick.)
    let send_all = |frames: [(u16, [u8; 8]); 4], enobufs: &mut Option<Instant>| -> io::Result<()> {
        sock.drain_nonblocking()?;
        for (arb, frame) in frames {
            if let SendOutcome::Stalled = guarded_send(&sock, arb, &frame, enobufs)? {
                return Err(io::Error::other("Jelly CAN TX stalled"));
            }
        }
        Ok(())
    };
    let hold_frames = |hold: &Hold, ranges: &[MitRanges; 4]| -> [(u16, [u8; 8]); 4] {
        let mut out = [(0u16, [0u8; 8]); 4];
        for i in 0..4 {
            out[i] = (IDS[i] as u16, hold_frame(hold, i, &cfg, &ranges[i]));
        }
        out
    };
    let velocity_frames = |speeds: &[f64; 4]| -> [(u16, [u8; 8]); 4] {
        let mut out = [(0u16, [0u8; 8]); 4];
        for i in 0..4 {
            out[i] = (0x200 + IDS[i] as u16, velocity_frame(speeds[i]));
        }
        out
    };

    let result = (|| -> io::Result<()> {
        while !stop.load(Ordering::Acquire) && !SIGNAL_STOP.load(Ordering::SeqCst) {
            super_sleep_until(next);
            let now = Instant::now();
            next += period;
            let input = *inputs.lock().unwrap();
            let target_age = input.target.map(|t| now.duration_since(t.at).as_secs_f64());
            let fresh_target = input
                .target
                .filter(|_| target_age.is_some_and(|age| age <= cfg.timeout));
            let phase = link_phase(
                target_age,
                linked,
                stopping,
                hold.is_some(),
                wheels.any_tripped(),
                &cfg,
            );

            let mut speeds = [0.0; 4];
            let mut yaw_corr = 0.0;
            let mut sent = false;
            let mut poll_failed = false;
            let send_result: io::Result<()> = (|| {
                if phase == Phase::Lost {
                    // ---- no live source: motion is off; only the hold streams
                    if linked || stopping {
                        let was_stopping = stopping;
                        linked = false;
                        stopping = false;
                        if hold.is_none() {
                            // Not parked: one stop, then silence. From here the
                            // CAN timeout is what stops the wheels — never a
                            // re-sent stale command.
                            if was_stopping && wheels.any_tripped() {
                                eprintln!(
                                    "{iface}: Jelly wheel dropped out of enable while stopping \
                                     for a silent command source — link lost, wheels off; \
                                     going quiet on CAN, then re-anchor"
                                );
                            } else if was_stopping {
                                eprintln!(
                                    "{iface}: Jelly command source still silent after {:.0} ms \
                                     — link lost, wheels not parked; going quiet on CAN \
                                     (wheels torque off after {:.0} ms, then re-anchor)",
                                    cfg.link_timeout * 1e3,
                                    cfg.can_timeout_ms
                                );
                            } else {
                                eprintln!(
                                    "{iface}: Jelly command source silent for {:.0} ms while \
                                     driving — link lost, going quiet on CAN (wheels torque \
                                     off after {:.0} ms, then re-anchor)",
                                    cfg.timeout * 1e3,
                                    cfg.can_timeout_ms
                                );
                            }
                            send_all(velocity_frames(&[0.0; 4]), &mut enobufs)?;
                            sent = true;
                            silent_since = now;
                            next_park = now + trip_settle;
                            wheels_ok = false; // the silence is about to trip them
                            next_recover = now;
                        } else if was_stopping {
                            eprintln!(
                                "{iface}: Jelly command source still silent after {:.0} ms \
                                 — link lost; the base is stopped, keeping the park hold",
                                cfg.link_timeout * 1e3
                            );
                        } else {
                            eprintln!(
                                "{iface}: Jelly command source silent for {:.0} ms while \
                                 parked — keeping the park hold",
                                cfg.timeout * 1e3
                            );
                        }
                    }
                    cmd = [0.0; 3];
                    yaw_err = 0.0;
                    if hold.is_some() && wheels.any_tripped() {
                        // The hold lapsed anyway (a stall of this loop past the
                        // CAN timeout): the wheels are torque-off, so treat
                        // them like a tripped drive and re-anchor.
                        eprintln!(
                            "{iface}: Jelly park hold lapsed (wheel loss-of-comms) — re-anchoring"
                        );
                        hold = None;
                        wheels_ok = false;
                        silent_since = now;
                        next_park = now + trip_settle;
                    }
                    if let Some(h) = hold {
                        send_all(hold_frames(&h, &wheels.ranges), &mut enobufs)?;
                        sent = true;
                    } else if cfg.hold_kd > 0.0
                        && !park_failed
                        && now >= next_park
                        && now.duration_since(silent_since) >= trip_settle
                    {
                        next_park = now + PARK_RETRY;
                        // A wheel that is unpowered or behind a dead bus is
                        // retried next window (the base is torque-off, which is
                        // the safe state); only the streaming path below treats
                        // a TX stall as the e-stop.
                        match park(&sock, iface, &cfg, &mut wheels, &mut brake_noted, true) {
                            Ok(Some(h)) => {
                                hold = Some(h);
                                wheels_ok = true;
                                last_faults.clear();
                                send_all(hold_frames(&h, &wheels.ranges), &mut enobufs)?;
                                sent = true;
                                eprintln!(
                                    "{iface}: Jelly wheels re-enabled into the park hold \
                                     (no command source)"
                                );
                            }
                            Ok(None) => {}
                            Err(err) => {
                                let report = vec![format!("re-anchor failed: {err}")];
                                if report != last_faults {
                                    eprintln!(
                                        "{iface}: Jelly wheels not answering or refusing to \
                                         re-enable ({err}) — the base stays torqued off until \
                                         they do"
                                    );
                                }
                                last_faults = report;
                                poll_failed = true;
                            }
                        }
                    }
                    return Ok(());
                }

                // ---- live source, or stopping on a stale one
                let (mut target, slew) = match fresh_target {
                    Some(t) => {
                        if stopping {
                            stopping = false;
                            linked = true;
                            eprintln!(
                                "{iface}: Jelly command source live again after a {:.0} ms \
                                 gap — resuming control from the stop",
                                now.duration_since(stop_since).as_secs_f64() * 1e3
                                    + cfg.timeout * 1e3
                            );
                        } else if !linked {
                            linked = true;
                            eprintln!("{iface}: Jelly command source live — resuming control");
                        }
                        (t, cfg.slew)
                    }
                    None => {
                        if !stopping {
                            stopping = true;
                            linked = false;
                            stop_since = now;
                            eprintln!(
                                "{iface}: Jelly command source silent for {:.0} ms while \
                                 driving — ramping to a stop and holding, wheels stay on \
                                 (link counts as lost after {:.0} ms)",
                                cfg.timeout * 1e3,
                                cfg.link_timeout * 1e3
                            );
                        }
                        // Never the stale command: ramp to zero.
                        let zero = Target {
                            vx: 0.0,
                            vy: 0.0,
                            wz: 0.0,
                            at: now,
                        };
                        (zero, cfg.stop_slew)
                    }
                };
                // A wheel the CAN timeout tripped (a source outage, or a stall
                // of this very loop) reports LOST_COMM on the feedback it echoes
                // for each command; re-enable it before commanding it, and ramp
                // from rest since it has stopped. Only for a live source: a
                // stopping base never re-enables wheels.
                if fresh_target.is_some() && wheels_ok && wheels.any_tripped() {
                    wheels_ok = false;
                    next_recover = now;
                    eprintln!(
                        "{iface}: Jelly wheel dropped out of enable mid-stream (loss-of-comms \
                         or torque-off) — re-enabling"
                    );
                }
                if fresh_target.is_some() && !wheels_ok && now >= next_recover {
                    next_recover = now + WHEEL_RECOVER_MIN;
                    let (healthy, reenabled) =
                        match recover_wheels(&sock, iface, &mut wheels, &mut last_faults) {
                            Ok(outcome) => outcome,
                            Err(err) => {
                                let report = vec![format!("re-enable failed: {err}")];
                                if report != last_faults {
                                    eprintln!(
                                        "{iface}: Jelly wheels not answering or refusing to \
                                         re-enable ({err}) — the base stays torqued off until \
                                         they do"
                                    );
                                }
                                last_faults = report;
                                poll_failed = true;
                                (false, false)
                            }
                        };
                    wheels_ok = healthy;
                    if reenabled {
                        // Those wheels stopped and are back in VELOCITY mode:
                        // ramp from rest and let the park re-anchor them all.
                        cmd = [0.0; 3];
                        hold = None;
                    }
                }

                (target.vx, target.vy) = snap(target.vx, target.vy, cfg.axis_snap_deg);
                slew_toward(
                    &mut cmd,
                    [target.vx, target.vy, target.wz],
                    slew * period.as_secs_f64(),
                );
                let moving = cmd.iter().any(|v| v.abs() >= 1e-3);
                let driving = moving
                    || [target.vx, target.vy, target.wz]
                        .iter()
                        .any(|v| v.abs() >= 1e-3);
                let translating = cmd[0].hypot(cmd[1]) > 0.1;
                let turning = cmd[2].abs() > 0.05;
                if cfg.yaw_gain != 0.0 {
                    if let Some(y) = input.yaw {
                        if now.duration_since(y.at) <= Duration::from_millis(300) {
                            if translating && !turning {
                                yaw_err += (y.rate - yaw_bias) * period.as_secs_f64();
                                yaw_corr =
                                    (-cfg.yaw_gain * yaw_err).clamp(-cfg.yaw_max, cfg.yaw_max);
                            } else {
                                yaw_err = 0.0;
                                if !driving {
                                    yaw_bias += 0.02 * (y.rate - yaw_bias);
                                }
                            }
                        } else {
                            yaw_err = 0.0;
                        }
                    }
                }
                speeds = mix(cmd[0], cmd[1], cmd[2] + yaw_corr, cfg);
                if driving && hold.is_some() {
                    set_mode(&sock, MODE_VELOCITY)?;
                    hold = None;
                }
                if !driving && cfg.hold_kd > 0.0 && !park_failed && hold.is_none() {
                    hold = park(&sock, iface, &cfg, &mut wheels, &mut brake_noted, false)?;
                }
                match hold {
                    Some(h) => send_all(hold_frames(&h, &wheels.ranges), &mut enobufs)?,
                    None => send_all(velocity_frames(&speeds), &mut enobufs)?,
                }
                sent = true;
                Ok(())
            })();
            send_failed = send_result.is_err() || poll_failed;
            if let Err(e) = send_result {
                disable.bus_dead = true;
                let _ = purge_tx_queue(iface);
                return Err(e);
            }
            if sent {
                // Every command frame is echoed with a feedback frame; that
                // echo is also where a mid-stream LOST_COMM shows up.
                let answered = collect_feedback(
                    &sock,
                    &wheels.ranges,
                    &mut wheels.pos,
                    &mut wheels.vel,
                    &mut wheels.status,
                    now + period.mul_f64(0.8),
                )?;
                if answered == IDS.len() {
                    wheels_fed_at = monotonic_s();
                }
                if let Some(h) = hold {
                    if let Some((i, how)) = hold_runaway(&h, &wheels.pos, &wheels.vel) {
                        // The hold keeps the CAN timeout fed, so a parked
                        // wheel that runs is stopped here: disable, and never
                        // re-park this session.
                        eprintln!(
                            "{iface}: Jelly wheel {} {how} while parked — torquing the \
                             wheels off; parking is off until teleop restarts",
                            IDS[i]
                        );
                        hold = None;
                        park_failed = true;
                        wheels_ok = false;
                        next_recover = now;
                        for id in IDS {
                            for _ in 0..3 {
                                // Best effort: if these are lost, an unlinked
                                // loop streams nothing more and the CAN timeout
                                // trips; a live source re-enables the wheels
                                // into VELOCITY before commanding them.
                                let _ = sock.send(id as u16, &proto::DM_DISABLE);
                            }
                        }
                    }
                }
            }
            if now >= next_status {
                // Every tick at the default 50 Hz. A dataset recording at
                // 30 fps still sees one, two or no new samples per frame, so
                // the packet also carries the measured speeds and the sample
                // time for the reader to extrapolate to its frame time.
                next_status = now + Duration::from_millis(20);
                let wheel_pos = odometer.update(&wheels.pos, &wheels.ranges);
                let mut p = vec![b'U'];
                for v in cmd
                    .into_iter()
                    .chain(speeds)
                    .chain([yaw_corr, yaw_err, yaw_bias])
                {
                    p.extend_from_slice(&v.to_le_bytes());
                }
                p.push(
                    (hold.is_some() as u8)
                        | ((park_failed as u8) << 1)
                        | ((send_failed as u8) << 2)
                        | ((linked as u8) << 3)
                        | ((!wheels_ok as u8) << 4),
                );
                for v in wheel_pos
                    .into_iter()
                    .chain(wheels.vel)
                    .chain([wheels_fed_at])
                {
                    p.extend_from_slice(&v.to_le_bytes());
                }
                write_message(output, &p)?;
            }
        }
        Ok(())
    })();
    result
}

fn super_sleep_until(deadline: Instant) {
    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let left = deadline - now;
        if left > Duration::from_micros(200) {
            std::thread::sleep(left - Duration::from_micros(100));
        } else {
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vcan tests share `vcan0`: run in parallel, each test's fake
    /// wheels would answer the other's register reads.
    static VCAN: Mutex<()> = Mutex::new(());

    fn test_config() -> Config {
        parse_config(&wire(PY_CONFIG)).unwrap()
    }

    #[test]
    fn monotonic_matches_python_clock() {
        // Python's time.monotonic() is CLOCK_MONOTONIC: same epoch as
        // Instant on Linux, so two reads a few ms apart stay close.
        let a = monotonic_s();
        let start = Instant::now();
        std::thread::sleep(Duration::from_millis(5));
        let b = monotonic_s();
        let elapsed = start.elapsed().as_secs_f64();
        assert!(a > 0.0);
        assert!((b - a - elapsed).abs() < 2e-3, "{} vs {elapsed}", b - a);
    }

    #[test]
    fn odometer_unwraps_folded_feedback() {
        let ranges = [MitRanges {
            p_max: PMAX,
            v_max: 45.0,
            kp_max: 500.0,
            kd_max: 5.0,
            t_max: 18.0,
        }; 4];
        let mut odo = Odometer::default();
        assert_eq!(odo.update(&[1.0, -2.0, 399.5, -399.5], &ranges), [0.0; 4]);
        // Wheels 3 and 4 cross the fold: the feedback jumps by 2·PMAX but the
        // wheel only moved one radian.
        let total = odo.update(&[1.5, -2.5, -399.5, 399.5], &ranges);
        let expected = [0.5, -0.5, 1.0, -1.0];
        for (got, want) in total.iter().zip(expected) {
            assert!((got - want).abs() < 1e-9, "{got} != {want}");
        }
    }

    #[test]
    fn forward_mix_has_calibrated_signs() {
        let c = Config {
            max_speed: 20.0,
            turn_scale: 1.0,
            slew: 0.5,
            axis_snap_deg: 15.0,
            yaw_gain: 2.0,
            yaw_max: 0.3,
            hold_kp: 60.0,
            hold_kd: 1.5,
            frequency: 50.0,
            timeout: 0.3,
            can_timeout_ms: 200.0,
            stop_slew: 4.0,
            link_timeout: 1.0,
        };
        assert_eq!(mix(1.0, 0.0, 0.0, c), [20.0, -20.0, 20.0, -20.0]);
    }

    /// Mirrors `struct.pack("<13d", ...)` in `almond_axol/robot/jelly.py`.
    fn wire(values: [f64; 13]) -> Vec<u8> {
        values.into_iter().flat_map(f64::to_le_bytes).collect()
    }

    const PY_CONFIG: [f64; 13] = [
        20.0, 1.0, 0.5, 15.0, 2.0, 0.3, 60.0, 1.5, 50.0, 0.2, 200.0, 4.0, 1.0,
    ];

    #[test]
    fn python_config_layout_roundtrips() {
        let cfg = parse_config(&wire(PY_CONFIG)).unwrap();
        assert_eq!(cfg.frequency, 50.0);
        assert_eq!(cfg.hold_kp, 60.0);
        assert_eq!(cfg.timeout, 0.2);
        assert_eq!(cfg.can_timeout_ms, 200.0);
        assert_eq!(cfg.stop_slew, 4.0);
        assert_eq!(cfg.link_timeout, 1.0);
    }

    #[test]
    fn older_config_layouts_are_rejected() {
        // A Python side that predates the CAN-timeout field must not be able
        // to start the core with an implicit (zero = disabled) alarm, nor one
        // that predates the stop ramp with an implicit (zero) link timeout.
        for n in [10, 11, 12] {
            let old: Vec<u8> = PY_CONFIG[..n]
                .iter()
                .copied()
                .flat_map(f64::to_le_bytes)
                .collect();
            assert!(parse_config(&old).is_err(), "{n} values");
        }
    }

    #[test]
    fn stop_slew_must_be_positive() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut values = PY_CONFIG;
            values[11] = bad;
            let err = parse_config(&wire(values)).unwrap_err();
            assert!(err.to_string().contains("stop_slew"), "{bad}: {err}");
        }
    }

    #[test]
    fn link_timeout_must_be_at_least_the_command_timeout() {
        for bad in [0.1, f64::NAN, f64::INFINITY] {
            let mut values = PY_CONFIG;
            values[12] = bad;
            let err = parse_config(&wire(values)).unwrap_err();
            assert!(err.to_string().contains("link_timeout"), "{bad}: {err}");
        }
        // Equal turns the ramp-and-hold stop off.
        let mut values = PY_CONFIG;
        values[12] = values[9];
        assert!(parse_config(&wire(values)).is_ok());
    }

    #[test]
    fn a_stale_target_while_driving_stops_and_holds_until_the_link_timeout() {
        let cfg = test_config(); // timeout 0.2 s, link_timeout 1.0 s
        let phase = |age: Option<f64>, linked, stopping, parked, tripped| {
            link_phase(age, linked, stopping, parked, tripped, &cfg)
        };
        // Fresh is live whatever came before.
        assert_eq!(phase(Some(0.0), false, false, false, false), Phase::Live);
        assert_eq!(phase(Some(0.2), false, true, true, false), Phase::Live);
        // Driving when it went stale: stop and hold, wheels on.
        assert_eq!(
            phase(Some(0.25), true, false, false, false),
            Phase::Stopping
        );
        // Already stopping: stays stopping, parked or not, up to the link timeout.
        assert_eq!(phase(Some(0.6), false, true, false, false), Phase::Stopping);
        assert_eq!(phase(Some(1.0), false, true, true, false), Phase::Stopping);
        // Past the link timeout the link is lost.
        assert_eq!(phase(Some(1.01), false, true, false, false), Phase::Lost);
        assert_eq!(phase(Some(1.01), false, true, true, false), Phase::Lost);
        // Parked when it went stale: keep the hold on the lost path, as before.
        assert_eq!(phase(Some(0.25), true, false, true, false), Phase::Lost);
        // A wheel that dropped out of enable ends the stop so it can re-anchor.
        assert_eq!(phase(Some(0.25), true, false, false, true), Phase::Lost);
        assert_eq!(phase(Some(0.5), false, true, false, true), Phase::Lost);
        // No source yet, or a source already lost, never starts a stop.
        assert_eq!(phase(None, false, false, false, false), Phase::Lost);
        assert_eq!(phase(Some(0.5), false, false, false, false), Phase::Lost);
    }

    #[test]
    fn link_timeout_equal_to_command_timeout_skips_the_stop() {
        let mut values = PY_CONFIG;
        values[12] = values[9];
        let cfg = parse_config(&wire(values)).unwrap();
        assert_eq!(
            link_phase(Some(0.21), true, false, false, false, &cfg),
            Phase::Lost
        );
    }

    #[test]
    fn stop_ramp_reaches_zero_from_full_speed_in_a_quarter_second() {
        let cfg = test_config();
        let dt = 1.0 / cfg.frequency;
        let mut cmd: [f64; 3] = [0.6, -0.8, 0.0]; // full deflection, diagonal
        let mut ticks = 0;
        while cmd.iter().any(|v| v.abs() > 1e-9) {
            let before = cmd;
            slew_toward(&mut cmd, [0.0; 3], cfg.stop_slew * dt);
            ticks += 1;
            // Never overshoots or reverses: each axis shrinks toward zero.
            for i in 0..3 {
                assert!(cmd[i].abs() <= before[i].abs() + 1e-12);
                assert!(cmd[i] * before[i] >= -1e-12);
            }
            assert!(ticks <= 100, "ramp never settled");
        }
        // 1.0 at 4.0/s and 50 Hz: 12.5 ticks, so 13.
        assert_eq!(ticks, 13);
        // The normal ramp would take 4 s.
        let mut slow: [f64; 3] = [0.6, -0.8, 0.0];
        slew_toward(&mut slow, [0.0; 3], 0.25 * dt);
        assert!((slow[0].hypot(slow[1]) - (1.0 - 0.25 * dt)).abs() < 1e-12);
    }

    #[test]
    fn can_timeout_cannot_be_disabled() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut values = PY_CONFIG;
            values[10] = bad;
            let err = parse_config(&wire(values)).unwrap_err();
            assert!(err.to_string().contains("can_timeout_ms"), "{bad}: {err}");
        }
    }

    #[test]
    fn can_timeout_must_be_at_least_two_command_periods() {
        // 50 Hz → 20 ms period; 39 ms would trip on a single late tick.
        let mut values = PY_CONFIG;
        values[10] = 39.0;
        assert!(parse_config(&wire(values)).is_err());
        values[10] = 40.0;
        assert!(parse_config(&wire(values)).is_ok());
    }

    #[test]
    fn timeout_register_ticks_match_python_scale() {
        // 200 ms at 50 µs per tick = 4000, the value the readback must echo.
        let ticks = (200.0 / DM_TIMEOUT_MS_PER_TICK).round() as u32;
        assert_eq!(ticks, 4000);
        assert!(proto::DM_UINT32_REGS.contains(&DM_REG_TIMEOUT));
    }

    #[test]
    fn only_timeout_trips_and_torque_off_are_recoverable() {
        assert!(recoverable(STATUS_DISABLED));
        assert!(recoverable(STATUS_LOST_COMM));
        assert!(!recoverable(STATUS_ENABLED));
        for fault in [0x8u8, 0x9, 0xA, 0xB, 0xC, 0xE] {
            assert!(!recoverable(fault), "{}", status_name(fault));
        }
    }

    #[test]
    fn feedback_status_nibble_is_recorded() {
        // A LOST_COMM echo (status nibble 0xD, motor id 1 in the low nibble).
        let ranges = MitRanges {
            p_max: PMAX,
            v_max: 45.0,
            kp_max: 500.0,
            kd_max: 5.0,
            t_max: 18.0,
        };
        let data = [0xD1u8, 0x80, 0x00, 0x80, 0x08, 0x00, 30, 30];
        let d = proto::dm_decode_feedback(&data, ranges.p_max, ranges.v_max, ranges.t_max);
        assert_eq!(d.status, STATUS_LOST_COMM);
        assert!(recoverable(d.status));
    }

    #[test]
    fn wheel_faults_name_silent_and_faulted_wheels() {
        let mut w = Wheels {
            ranges: [MitRanges {
                p_max: PMAX,
                v_max: 45.0,
                kp_max: 500.0,
                kd_max: 5.0,
                t_max: 18.0,
            }; 4],
            pos: [0.0; 4],
            vel: [0.0; 4],
            status: [STATUS_ENABLED, 0xA, STATUS_ENABLED, STATUS_LOST_COMM],
            answered: [true, true, false, true],
        };
        assert_eq!(
            w.faults(),
            vec![
                "wheel 2=over-current",
                "wheel 3=silent",
                "wheel 4=lost-comm"
            ]
        );
        assert!(w.any_tripped());
        w.status = [STATUS_ENABLED; 4];
        w.answered = [true; 4];
        assert!(w.faults().is_empty());
        assert!(!w.any_tripped());
    }

    /// Four simulated Damiao wheels on a (virtual) CAN interface. Like the
    /// real motors they answer *every* frame addressed to them with a
    /// feedback frame — including clear-errors (whose echo still carries the
    /// pre-enable status) and enable — and answer 0x7FF register writes and
    /// feedback requests on their MST_ID.
    ///
    /// `position` is each motor's own multi-turn position, answered on
    /// `DM_REG_POSITION` reads; the feedback frames always report zero, so a
    /// non-zero value models a wheel whose position has folded past ±PMAX.
    fn fake_wheels(iface: &str, position: f32, ready: Arc<AtomicBool>, stop: Arc<AtomicBool>) {
        let sock = CanSock::open(iface).unwrap();
        ready.store(true, Ordering::Release);
        let mut enabled = [false; 4];
        let feedback = |i: usize, enabled: bool| -> [u8; 8] {
            let status = if enabled {
                STATUS_ENABLED
            } else {
                STATUS_LOST_COMM
            };
            // Position and velocity at mid-scale (zero), motor id in the low
            // nibble of byte 0.
            [
                (status << 4) | (i as u8 + 1),
                0x80,
                0x00,
                0x80,
                0x00,
                0x00,
                30,
                30,
            ]
        };
        while !stop.load(Ordering::Relaxed) {
            let Some(f) = sock.recv_timeout(Duration::from_millis(5)).unwrap() else {
                continue;
            };
            match f.id {
                1..=4 => {
                    let i = f.id as usize - 1;
                    if f.data == proto::DM_CLEAR_ERRORS || f.data == proto::DM_DISABLE {
                        enabled[i] = false;
                    } else if f.data == proto::DM_ENABLE {
                        enabled[i] = true;
                    }
                    // Clear-errors is echoed with the status *before* it and
                    // enable with the status after it, as on the motor.
                    sock.send(0x10 + f.id as u16, &feedback(i, enabled[i]))
                        .unwrap();
                }
                0x7FF => {
                    let id = f.data[0] as usize;
                    if !(1..=4).contains(&id) {
                        continue;
                    }
                    match f.data[2] {
                        0xCC => sock
                            .send(0x10 + id as u16, &feedback(id - 1, enabled[id - 1]))
                            .unwrap(),
                        0x55 | 0x33 => {
                            let mut echo = f.data;
                            echo[1] = 0;
                            if f.data[2] == 0x33 && f.data[3] == DM_REG_POSITION {
                                echo[4..].copy_from_slice(&position.to_le_bytes());
                            }
                            sock.send(0x10 + id as u16, &echo).unwrap();
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    /// Re-anchoring tripped wheels into the park hold must leave the loop
    /// looking at the wheels' *post-enable* status. The clear-errors and
    /// enable commands are each echoed with a feedback frame; before the fix
    /// the clear-errors echo (still LOST_COMM / DISABLED) sat in the socket
    /// and was read as the reply to the first hold frame, so the very next
    /// tick declared the park hold lapsed, went silent, really tripped the
    /// wheels, and re-anchored — forever, every ~250 ms.
    ///
    /// Needs a virtual CAN interface (`modprobe vcan && ip link add vcan0
    /// type vcan && ip link set up vcan0`); skips when there is none.
    #[test]
    fn reanchor_reads_post_enable_status_not_stale_echoes() {
        let _vcan = VCAN.lock().unwrap_or_else(|e| e.into_inner());
        let iface = "vcan0";
        let Ok(sock) = CanSock::open(iface) else {
            eprintln!("skipping: no {iface} interface");
            return;
        };
        let ready = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let motors = std::thread::spawn({
            let ready = Arc::clone(&ready);
            let stop = Arc::clone(&stop);
            let iface = iface.to_owned();
            move || fake_wheels(&iface, 0.0, ready, stop)
        });
        // Frames sent before the wheel socket is bound are not delivered.
        while !ready.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let ranges = MitRanges {
            p_max: PMAX,
            v_max: 45.0,
            kp_max: 500.0,
            kd_max: 5.0,
            t_max: 18.0,
        };
        let mut wheels = Wheels {
            ranges: [ranges; 4],
            pos: [0.0; 4],
            vel: [0.0; 4],
            status: [STATUS_LOST_COMM; 4],
            answered: [false; 4],
        };
        let cfg = test_config();
        let mut brake_noted = false;
        let hold = park(&sock, iface, &cfg, &mut wheels, &mut brake_noted, true)
            .unwrap()
            .expect("stationary wheels park");
        assert!(
            matches!(hold, Hold::Position(_)),
            "true positions get the firm hold"
        );
        assert_eq!(
            wheels.status, [STATUS_ENABLED; 4],
            "status right after re-enable"
        );
        assert!(!wheels.any_tripped());

        // The first hold tick, as the loop streams it: the echoes collected
        // must be the hold frames', not leftovers of the enable sequence.
        for i in 0..4 {
            let frame = hold_frame(&hold, i, &cfg, &wheels.ranges[i]);
            sock.send(IDS[i] as u16, &frame).unwrap();
        }
        let seen = collect_feedback(
            &sock,
            &wheels.ranges,
            &mut wheels.pos,
            &mut wheels.vel,
            &mut wheels.status,
            Instant::now() + Duration::from_millis(200),
        )
        .unwrap();
        assert_eq!(seen, 4);
        assert_eq!(
            wheels.status, [STATUS_ENABLED; 4],
            "status after the first hold tick"
        );
        assert!(
            !wheels.any_tripped(),
            "a stale pre-enable echo would drop the hold"
        );

        stop.store(true, Ordering::Relaxed);
        motors.join().unwrap();
    }

    fn decode_mit(f: [u8; 8]) -> [u32; 5] {
        [
            u16::from_be_bytes([f[0], f[1]]) as u32,
            ((f[2] as u32) << 4) | (f[3] as u32 >> 4),
            (((f[3] & 0x0F) as u32) << 8) | f[4] as u32,
            ((f[5] as u32) << 4) | (f[6] as u32 >> 4),
            (((f[6] & 0x0F) as u32) << 8) | f[7] as u32,
        ]
    }

    const RANGES: MitRanges = MitRanges {
        p_max: PMAX,
        v_max: 30.0,
        kp_max: 500.0,
        kd_max: 5.0,
        t_max: 10.0,
    };

    /// Positions read off a customer's base after about four minutes of
    /// driving forward: the feedback had folded past +PMAX to the far end of
    /// the range while the motors' own positions kept counting. A position
    /// hold at the folded values sat 800 rad from the wheels and drove the
    /// base backwards at full torque.
    #[test]
    fn folded_feedback_positions_get_no_position_hold() {
        let reported = [-381.96, 390.98, -383.42, 388.71];
        let internal = [418.19, -408.95, 416.64, -411.31];
        let problem = anchor_problem(&reported, &internal).expect("folded wheels refused");
        assert!(problem.contains("wheel 1"), "{problem}");
        // Driving on brings the folded value back under 0.9·PMAX, which is
        // what slipped past a feedback-only check.
        assert!(anchor_problem(&[-300.0; 4], &[500.0; 4]).is_some());
    }

    #[test]
    fn mismatched_or_unreadable_positions_get_no_position_hold() {
        let reported = [1.0, 2.0, 3.0, 4.0];
        assert!(
            anchor_problem(&reported, &[1.0, 2.0, 3.0, 4.0 + 2.0 * ANCHOR_TOLERANCE]).is_some()
        );
        assert!(anchor_problem(&reported, &[1.0, f64::NAN, 3.0, 4.0]).is_some());
    }

    #[test]
    fn matching_positions_get_the_position_hold() {
        // The values a freshly powered base reported, with read jitter.
        let reported = [0.2798, 0.9005, 2.2024, 1.9274];
        let internal = [0.2800, 0.9007, 2.2025, 1.9275];
        assert_eq!(anchor_problem(&reported, &internal), None);
    }

    #[test]
    fn brake_frame_has_no_stiffness_or_target() {
        let cfg = test_config();
        let [p, v, kp, kd, t] = decode_mit(hold_frame(&Hold::Brake, 2, &cfg, &RANGES));
        assert_eq!(kp, 0, "no stiffness, so the target position is ignored");
        assert_eq!(p, proto::float_to_uint(0.0, -PMAX, PMAX, 16));
        assert_eq!(v, proto::float_to_uint(0.0, -30.0, 30.0, 12));
        assert_eq!(t, proto::float_to_uint(0.0, -10.0, 10.0, 12));
        assert_eq!(kd, proto::float_to_uint(1.5, 0.0, 5.0, 12));
    }

    #[test]
    fn position_frame_holds_each_wheel_at_its_anchor() {
        let cfg = test_config();
        let hold = Hold::Position([0.27, 0.90, 2.19, 1.92]);
        let [p, _, kp, kd, _] = decode_mit(hold_frame(&hold, 2, &cfg, &RANGES));
        assert_eq!(p, proto::float_to_uint(2.19, -PMAX, PMAX, 16));
        assert_eq!(kp, proto::float_to_uint(60.0, 0.0, 500.0, 12));
        assert_eq!(kd, proto::float_to_uint(1.5, 0.0, 5.0, 12));
    }

    #[test]
    fn a_parked_wheel_that_moves_is_a_runaway() {
        let anchor = [0.27, 0.90, 2.19, 1.92];
        let still = [0.0; 4];
        // A hold saturated against a push stays well inside the slip limit;
        // feedback velocity noise on a still base is ~0.01 rad/s.
        let pushed = [0.45, 0.72, 2.19, 1.92];
        assert_eq!(
            hold_runaway(&Hold::Position(anchor), &pushed, &[0.01, -0.02, 0.0, 0.5]),
            None
        );
        let slipped = [0.27, 0.90, 2.19 - 2.5, 1.92];
        assert_eq!(
            hold_runaway(&Hold::Position(anchor), &slipped, &still).map(|r| r.0),
            Some(2)
        );
        // The brake has no anchor, so slow creep is not a runaway; speed is.
        assert_eq!(hold_runaway(&Hold::Brake, &slipped, &still), None);
        let spin = [0.0, 0.0, 3.16, 0.0];
        assert_eq!(
            hold_runaway(&Hold::Brake, &anchor, &spin).map(|r| r.0),
            Some(2)
        );
    }

    #[test]
    fn hold_gains_must_be_non_negative_numbers() {
        for slot in [6, 7] {
            for bad in [-1.0, f64::NAN, f64::INFINITY] {
                let mut values = PY_CONFIG;
                values[slot] = bad;
                assert!(parse_config(&wire(values)).is_err(), "{slot}: {bad}");
            }
        }
        let mut values = PY_CONFIG;
        values[7] = 0.0;
        assert!(
            parse_config(&wire(values)).is_ok(),
            "kd 0 turns parking off"
        );
    }

    /// Needs a virtual CAN interface; skips when there is none (see
    /// `reanchor_reads_post_enable_status_not_stale_echoes`).
    #[test]
    fn park_brakes_when_a_wheel_position_has_folded() {
        let _vcan = VCAN.lock().unwrap_or_else(|e| e.into_inner());
        let iface = "vcan0";
        let Ok(sock) = CanSock::open(iface) else {
            eprintln!("skipping: no {iface} interface");
            return;
        };
        let ready = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let motors = std::thread::spawn({
            let ready = Arc::clone(&ready);
            let stop = Arc::clone(&stop);
            let iface = iface.to_owned();
            // Feedback reads 0 rad; the motor is really one fold (800 rad) on.
            move || fake_wheels(&iface, (2.0 * PMAX) as f32, ready, stop)
        });
        while !ready.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let mut wheels = Wheels {
            ranges: [RANGES; 4],
            pos: [0.0; 4],
            vel: [0.0; 4],
            status: [STATUS_LOST_COMM; 4],
            answered: [false; 4],
        };
        let mut brake_noted = false;
        let hold = park(
            &sock,
            iface,
            &test_config(),
            &mut wheels,
            &mut brake_noted,
            true,
        )
        .unwrap()
        .expect("stationary wheels park");
        assert_eq!(hold, Hold::Brake, "a folded wheel gets no position target");
        assert!(brake_noted);
        assert_eq!(
            wheels.status, [STATUS_ENABLED; 4],
            "and is still held, by the brake"
        );

        stop.store(true, Ordering::Relaxed);
        motors.join().unwrap();
    }

    /// A wheel torqued off out of a park hold is still in MIT with that hold
    /// latched (after a runaway trip, the target that ran away). Writing MIT
    /// again is not a mode change, so it would not zero that target and the
    /// enable would replay it. Every re-enable must write VELOCITY then MIT.
    #[test]
    fn reenable_forces_a_mode_change_before_enabling() {
        let _vcan = VCAN.lock().unwrap_or_else(|e| e.into_inner());
        let iface = "vcan0";
        let Ok(sock) = CanSock::open(iface) else {
            eprintln!("skipping: no {iface} interface");
            return;
        };
        let spy = CanSock::open(iface).unwrap();
        let ready = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let motors = std::thread::spawn({
            let ready = Arc::clone(&ready);
            let stop = Arc::clone(&stop);
            let iface = iface.to_owned();
            move || fake_wheels(&iface, 0.0, ready, stop)
        });
        while !ready.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let mut wheels = Wheels {
            ranges: [RANGES; 4],
            pos: [0.0; 4],
            vel: [0.0; 4],
            status: [STATUS_LOST_COMM; 4],
            answered: [false; 4],
        };
        let mut brake_noted = false;
        park(
            &sock,
            iface,
            &test_config(),
            &mut wheels,
            &mut brake_noted,
            true,
        )
        .unwrap()
        .expect("stationary wheels park");
        enable_for_velocity(&sock, &IDS).unwrap();
        stop.store(true, Ordering::Relaxed);
        motors.join().unwrap();

        // Per wheel: the modes written since the last enable, checked at each
        // enable (one from park, one from enable_for_velocity).
        let mut modes: [Vec<u32>; 4] = Default::default();
        let mut enables = [0; 4];
        while let Some(f) = spy.recv_timeout(Duration::from_millis(20)).unwrap() {
            if f.id == proto::DM_REG_ARB as u32
                && f.data[2] == DM_REG_WRITE
                && f.data[3] == proto::DM_REG_CTRL_MODE
            {
                let mode = u32::from_le_bytes(f.data[4..].try_into().unwrap());
                modes[f.data[0] as usize - 1].push(mode);
            } else if (1..=4).contains(&f.id) && f.data == proto::DM_ENABLE {
                let i = f.id as usize - 1;
                assert!(
                    modes[i].ends_with(&[MODE_VELOCITY, MODE_MIT]),
                    "wheel {} enabled after modes {:?}",
                    i + 1,
                    modes[i]
                );
                modes[i].clear();
                enables[i] += 1;
            }
        }
        assert_eq!(enables, [2; 4]);
    }
}
