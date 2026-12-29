//! The correction of one motor's uneven push.
//!
//! Some RMD-X8-P20 motors deliver a torque that differs from the one they
//! report, once and twice per electrical cycle (196.1 and 392.2 per joint
//! turn), by up to a few Nm. Their own torque reading is clean, so nothing
//! inside the motor corrects it, and the arm buzzes at 10-55 Hz whenever the
//! joint moves. The same motors read their output angle up to ~0.2 deg wrong
//! in a pattern fixed to the angle, which the position loop follows as steps.
//!
//! `axol tune.motor` measures both on the arm. The client sends the result in
//! an `M` message (see [`parse`]) between prep and arm, once it knows each
//! joint's zero and that the motor is the one measured. A joint without a
//! correction runs exactly the law it always did. Nothing is learned here.

use std::f64::consts::PI;

/// Seconds from the position sample to the torque acting on the joint: half
/// the encoder difference, the command tick, the wire, a half-tick hold, and
/// the motor's current loop. The reading correction leads by it.
pub const READING_LEAD: f64 = 0.00705;

/// One joint's correction.
pub struct Correction {
    pub side: u8,
    pub motor_id: u8,
    pub reading: Option<ReadingMap>,
    pub push: Option<PushMap>,
}

/// Parse an `M` message:
///
/// ```text
/// motor <side 0|1> <motor_id>
/// reading <start rad> <step rad> <error rad> ...
/// push <cycles per turn> <delay s>
/// up|dn <harmonic> <deg/s> <gravity Nm> <re Nm> <im Nm>
/// ```
///
/// `reading` and `push` belong to the `motor` above them and are each
/// optional. Angles are in the raw motor frame; `up` is a falling motor
/// angle. An empty message clears every correction.
pub fn parse(text: &str) -> Result<Vec<Correction>, String> {
    let mut out: Vec<Correction> = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let bad = || {
            let shown: String = line.chars().take(60).collect();
            format!("motor correction: bad line: {shown}")
        };
        let mut f = line.split_whitespace();
        let key = f.next().unwrap_or_default();
        let v: Vec<f64> = f
            .map(|x| x.parse().ok().filter(|x: &f64| x.is_finite()))
            .collect::<Option<_>>()
            .ok_or_else(bad)?;
        if key == "motor" {
            let [side, id] = v.as_slice() else {
                return Err(bad());
            };
            let (side, motor_id) = (*side as u8, *id as u8);
            if side > 1
                || !(1..=5).contains(&motor_id)
                || out.iter().any(|c| (c.side, c.motor_id) == (side, motor_id))
            {
                return Err(bad());
            }
            out.push(Correction {
                side,
                motor_id,
                reading: None,
                push: None,
            });
            continue;
        }
        let joint = out.last_mut().ok_or_else(bad)?;
        match (key, v.as_slice()) {
            ("reading", [start, step, err @ ..]) if joint.reading.is_none() => {
                let map = ReadingMap::new(*start, *step, err.to_vec()).ok_or_else(bad)?;
                joint.reading = Some(map);
            }
            ("push", [cycles, delay]) if joint.push.is_none() => {
                joint.push = Some(PushMap::new(*cycles, *delay));
            }
            ("up" | "dn", [h, speed, load, re, im]) => joint
                .push
                .as_mut()
                .and_then(|p| p.add(key == "dn", *h, *speed, *load, *re, *im))
                .ok_or_else(bad)?,
            _ => return Err(bad()),
        }
    }
    for c in &out {
        if c.push.as_ref().is_some_and(|p| !p.complete()) {
            return Err(format!(
                "motor correction: motor {} has an incomplete push table",
                c.motor_id
            ));
        }
    }
    Ok(out)
}

/// Notch that keeps the host damper out of the ripple band: its torque lands
/// ~200 deg late there, so it feeds the shake it should damp. Only corrected
/// joints run it.
pub struct Notch {
    b: (f64, f64),
    a2: f64,
    s: (f64, f64),
}

impl Notch {
    const HZ: f64 = 27.0;
    const Q: f64 = 0.7;

    pub fn new(rate: f64) -> Self {
        let k = (PI * Self::HZ / rate).tan();
        let n = 1.0 / (1.0 + k / Self::Q + k * k);
        Self {
            b: ((1.0 + k * k) * n, 2.0 * (k * k - 1.0) * n),
            a2: (1.0 - k / Self::Q + k * k) * n,
            s: (0.0, 0.0),
        }
    }

    pub fn update(&mut self, x: f64) -> f64 {
        let y = self.b.0 * x + self.s.0;
        self.s.0 = self.b.1 * (x - y) + self.s.1;
        self.s.1 = self.b.0 * x - self.a2 * y;
        y
    }

    pub fn reset(&mut self) {
        self.s = (0.0, 0.0);
    }
}

/// A joint's fixed position-reading error against its raw motor angle.
///
/// The output encoder of some X8-P20 shoulders reads up to ~0.4 deg off in a
/// pattern fixed to the angle, while the motor turns smoothly. The position
/// loop and the host damper chase it, and that torque steps the arm.
pub struct ReadingMap {
    start: f64,
    step: f64,
    err: Vec<f64>,
}

/// Largest reading error (rad) a map may claim: 0.6 deg.
const MAX_READING_ERROR: f64 = 0.0105;

impl ReadingMap {
    /// `None` unless finite, small, and zero at both ends (so the correction
    /// can't jump where the map stops).
    fn new(start: f64, step: f64, err: Vec<f64>) -> Option<Self> {
        let ok = start.is_finite()
            && step > 0.0
            && err.len() >= 2
            && err.iter().all(|e| e.abs() <= MAX_READING_ERROR)
            && err[0].abs() < 1e-6
            && err[err.len() - 1].abs() < 1e-6;
        ok.then_some(Self { start, step, err })
    }

    /// Reading minus true angle (rad) at reading `pos`; 0 off the map.
    pub fn error(&self, pos: f64) -> f64 {
        let x = (pos - self.start) / self.step;
        if !(x >= 0.0 && x < (self.err.len() - 1) as f64) {
            return 0.0;
        }
        let i = x as usize;
        self.err[i] + (x - i as f64) * (self.err[i + 1] - self.err[i])
    }

    #[cfg(test)]
    pub fn peak(&self) -> f64 {
        self.err.iter().fold(0.0, |m, e| m.max(e.abs()))
    }
}

/// The push that takes a motor's torque error off: complex amplitudes `c` (Nm)
/// by direction, speed and signed gravity torque, applied as `Re[c e^{i h theta}]` at
/// the motor's electrical angle `theta`.
pub struct PushMap {
    cycles: f64,
    /// Seconds from the position sample to the push.
    delay: f64,
    /// For falling and rising angle, for harmonic `i + 1`: by speed (rad/s),
    /// `(load, re, im)`.
    amp: [[Vec<(f64, Vec<LoadPoint>)>; PUSH_HARMONICS]; 2],
}

type LoadPoint = (f64, f64, f64);

const PUSH_HARMONICS: usize = 2;
/// Largest correction (Nm), per table entry and in total.
const PUSH_MAX: f64 = 8.0;
/// Command speed (rad/s) over which the correction fades in: 0.5 to 3 deg/s.
const PUSH_FADE: (f64, f64) = (0.0087, 0.052);
/// A harmonic fades out here (Hz): the 240 Hz command can't draw it cleanly.
const PUSH_TOP: (f64, f64) = (60.0, 80.0);
/// The whole correction fades out here, in multiples of the fastest speed
/// measured: past that nothing says it still fits.
const PUSH_BEYOND: (f64, f64) = (1.2, 1.5);

impl PushMap {
    fn new(cycles: f64, delay: f64) -> Self {
        Self {
            cycles,
            delay,
            amp: Default::default(),
        }
    }

    /// Add one table entry; speeds and loads must come rising.
    fn add(&mut self, down: bool, h: f64, deg_s: f64, load: f64, re: f64, im: f64) -> Option<()> {
        let harmonic = (h as usize).checked_sub(1)?;
        let rows = self.amp[down as usize].get_mut(harmonic)?;
        let speed = deg_s.to_radians();
        if rows.last().is_none_or(|r| r.0 != speed) {
            if speed <= rows.last().map_or(0.0, |r| r.0) {
                return None;
            }
            rows.push((speed, Vec::new()));
        }
        let loads = &mut rows.last_mut()?.1;
        let rising = loads.last().map_or(load.is_finite(), |l| load > l.0);
        (rising && re.hypot(im) <= PUSH_MAX).then(|| loads.push((load, re, im)))
    }

    fn complete(&self) -> bool {
        (100.0..400.0).contains(&self.cycles)
            && (0.0..=0.02).contains(&self.delay)
            && self.amp.iter().flatten().all(|rows| !rows.is_empty())
    }

    /// Torque (Nm) to add at true angle `pos` (rad, motor frame), commanded to
    /// move at `v` rad/s against `gravity` Nm. Loads and lower speeds are held
    /// at the ends of the table.
    pub fn torque(&self, pos: f64, v: f64, gravity: f64) -> f64 {
        let theta = self.cycles * (pos + v * self.delay);
        let speed = v.abs();
        let start = between(PUSH_FADE.0, PUSH_FADE.1, speed);
        let push: f64 = self.amp[(v > 0.0) as usize]
            .iter()
            .enumerate()
            .map(|(i, rows)| {
                let h = (i + 1) as f64;
                let hz = h * self.cycles * speed / (2.0 * PI);
                let top = rows[rows.len() - 1].0;
                let w = (1.0 - between(PUSH_TOP.0, PUSH_TOP.1, hz))
                    * (1.0 - between(PUSH_BEYOND.0 * top, PUSH_BEYOND.1 * top, speed));
                let n = rows.partition_point(|r| r.0 <= speed);
                let (slow, fast) = (&rows[n.saturating_sub(1)], &rows[n.min(rows.len() - 1)]);
                let (a, b) = (at_load(&slow.1, gravity), at_load(&fast.1, gravity));
                let x = between(slow.0, fast.0, speed);
                let (re, im) = (a.0 + x * (b.0 - a.0), a.1 + x * (b.1 - a.1));
                let (s, c) = (h * theta).sin_cos();
                w * (re * c - im * s)
            })
            .sum();
        (push * start).clamp(-PUSH_MAX, PUSH_MAX)
    }
}

/// How far `x` is from `lo` to `hi`, 0 to 1.
fn between(lo: f64, hi: f64, x: f64) -> f64 {
    if hi > lo {
        ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// `(re, im)` at `load`, held at the table's ends.
fn at_load(a: &[LoadPoint], load: f64) -> (f64, f64) {
    let n = a.partition_point(|c| c.0 <= load);
    let (lo, hi) = (a[n.saturating_sub(1)], a[n.min(a.len() - 1)]);
    let x = between(lo.0, hi.0, load);
    (lo.1 + x * (hi.1 - lo.1), lo.2 + x * (hi.2 - lo.2))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DELAY: f64 = 0.0055;

    #[test]
    fn notch_passes_slow_damping_and_blocks_the_ripple() {
        for (hz, lo, hi) in [
            (0.0, 0.999, 1.001),
            (3.0, 0.95, 1.01),
            (27.0, 0.0, 0.02),
            (24.0, 0.0, 0.3),
        ] {
            let mut n = Notch::new(240.0);
            let mut peak = 0.0f64;
            for k in 0..2400 {
                let y = n.update((2.0 * PI * hz * k as f64 / 240.0).cos());
                if k > 1200 {
                    peak = peak.max(y.abs());
                }
            }
            assert!((lo..=hi).contains(&peak), "{hz} Hz: {peak}");
        }
    }

    fn reading_error(p: f64) -> f64 {
        let edge = ((p - 0.1) / 0.1).min((2.1 - p) / 0.1).clamp(0.0, 1.0);
        edge * (0.0009 * (64.0 * p).sin()
            + 0.0009 * (55.0 * p + 1.0).sin()
            + 0.0010 * (27.0 * p).cos())
    }

    fn map(scale: f64) -> ReadingMap {
        let err = (0..=520)
            .map(|i| scale * reading_error(i as f64 * 0.0043))
            .collect();
        ReadingMap::new(0.0, 0.0043, err).unwrap()
    }

    /// A smooth arm on the firmware's position spring, whose position reading
    /// is off by `reading_error`; `kd` acts on the motor's own (true) speed.
    /// Returns the arm's 2-16 Hz-ish speed ripple (deg/s RMS).
    fn misread_sweep(speed: f64, ja: f64, map: Option<&ReadingMap>) -> f64 {
        const SUB: usize = 40;
        let (dt, v) = (1.0 / 240.0, speed.to_radians());
        let h = dt / SUB as f64;
        let (kp, kd) = (250.0, 5.0);
        let (mut p, mut w) = (if speed > 0.0 { 0.0f64 } else { 2.2 }, v);
        let (mut cmd, mut pcmd, mut u, mut seen) = (p, p, 0.0, p);
        let (mut sum, mut n) = (0.0f64, 0.0f64);
        while (0.0..=2.2).contains(&cmd) {
            cmd += v * dt;
            let next = map.map_or(0.0, |m| kp * m.error(seen + v * READING_LEAD));
            for i in 0..SUB {
                if i == SUB / 4 {
                    (pcmd, u) = (cmd, next); // the frame reaches the motor
                }
                if i == SUB / 3 {
                    seen = p + reading_error(p);
                }
                let tau = kp * (pcmd - p - reading_error(p)) + kd * (v - w) + u;
                w += h * tau / ja;
                p += h * w;
            }
            if (0.5..1.9).contains(&p) {
                sum += (w - v).powi(2);
                n += 1.0;
            }
        }
        (sum / n).sqrt().to_degrees()
    }

    #[test]
    fn correcting_the_reading_smooths_the_arm() {
        let (exact, low, high) = (map(1.0), map(0.7), map(1.3));
        for ja in [0.5, 1.0, 1.8] {
            for speed in [10.0, 25.0, 50.0, -50.0, 90.0] {
                let off = misread_sweep(speed, ja, None);
                let on = misread_sweep(speed, ja, Some(&exact));
                let (a, b) = (
                    misread_sweep(speed, ja, Some(&low)),
                    misread_sweep(speed, ja, Some(&high)),
                );
                // At 90 deg/s the pattern is too fast to reach a heavy arm:
                // there it only has to do no harm.
                let (good, rough) = if speed.abs() > 60.0 {
                    (1.1, 1.1)
                } else {
                    (0.5, 0.7)
                };
                assert!(on < good * off && a < rough * off && b < rough * off);
            }
        }
    }

    const PUSH: &str = "motor 1 2\nreading 0 1 0 0.001 0\npush 196.1 0.0055\n\
        up 1 25 -15 2 0\nup 1 25 -5 1 0\nup 2 25 5 0 0.4\n\
        dn 1 20 5 -0.3 0\ndn 1 30 5 -0.5 0\ndn 2 20 5 0 0\n";

    #[test]
    fn push_follows_angle_direction_speed_and_load() {
        let all = parse(PUSH).unwrap();
        assert_eq!((all.len(), all[0].side, all[0].motor_id), (1, 1, 2));
        let push = all[0].push.as_ref().unwrap();
        let v = 25f64.to_radians();
        for i in 0..200 {
            let pos = -2.0 + 0.0037 * i as f64;
            // Falling angle at 10 Nm: half-way between the two loads.
            let th = 196.1 * (pos - v * DELAY);
            let want = 1.5 * th.cos() - 0.4 * (2.0 * th).sin();
            assert!((push.torque(pos, -v, -10.0) - want).abs() < 1e-9);
            // Loads are held at the ends of the table, and keep their sign.
            assert_eq!(push.torque(pos, -v, -40.0), push.torque(pos, -v, -15.0));
            assert_eq!(push.torque(pos, -v, 15.0), push.torque(pos, -v, -5.0));
            // Rising: between the two speeds, then held below them.
            for (deg, nm) in [(25f64, 0.4), (30.0, 0.5), (10.0, 0.3)] {
                let v = deg.to_radians();
                let th = 196.1 * (pos + v * DELAY);
                assert!((push.torque(pos, v, 9.0) + nm * th.cos()).abs() < 1e-9);
            }
            // Silent at rest and well past the fastest speed measured.
            assert_eq!(push.torque(pos, 0.0, 15.0), 0.0);
            assert_eq!(push.torque(pos, 50f64.to_radians(), 15.0), 0.0);
        }
    }

    #[test]
    fn reading_is_zero_off_the_map() {
        let all = parse(PUSH).unwrap();
        let m = all[0].reading.as_ref().unwrap();
        assert_eq!(
            (m.error(-1.0), m.error(0.5), m.error(1.0), m.error(9.0)),
            (0.0, 0.0005, 0.001, 0.0)
        );
        assert_eq!(m.peak(), 0.001);
    }

    #[test]
    fn unusable_corrections_are_refused() {
        assert!(parse("").unwrap().is_empty());
        for (from, to) in [
            ("motor 1 2", "motor 2 2"),
            ("motor 1 2", "motor 1 6"),
            ("motor 1 2", ""),
            ("reading 0 1 0 0.001 0", "reading 0 1 0 0.02 0"),
            ("reading 0 1 0 0.001 0", "reading 0 1 0 0.001 0.001"),
            ("reading 0 1 0 0.001 0", "reading 0 0 0 0.001 0"),
            ("push 196.1 0.0055", "push 196.1 0.5"),
            ("push 196.1 0.0055", "push 10 0.0055"),
            ("dn 2 20 5 0 0", ""),
            ("up 1 25 -15 2 0", "up 1 25 -15 9 0"),
            ("up 1 25 -15 2 0", "up 1 25 -4 2 0"),
            ("up 1 25 -5 1 0", "up 1 20 -5 1 0"),
            ("up 1 25 -15 2 0", "up 1 25 -15 nan 0"),
            ("up 1 25 -15 2 0", "up 3 25 -15 1 0"),
            ("dn 2 20 5 0 0", "dn 2 20 5 0 0\nmotor 1 2"),
        ] {
            assert!(PUSH.contains(from));
            assert!(
                parse(&PUSH.replacen(from, to, 1)).is_err(),
                "{from} -> {to}"
            );
        }
    }
}
