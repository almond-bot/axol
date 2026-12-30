# Known issues: symptom → cause → fix

Everything here happened on a real robot while tuning (jelly at Almond, and
robots in the field). Check this list before improvising.

## Motion and control

**A shoulder swings / oscillates violently during calibration or homing,
one arm only.**
Cause: the MyActuator 0xA4 firmware position loop at stock gains, with the
rest of the arm held stiff on firmware loops. Reproduced on a robot's left
shoulder_1: the same 0xA4 move with the other joints limp was clean; with them
held, ~2 Hz growing oscillation. Not the encoder (read clean at ~1.2 kHz over
the full range). Fix: the calibration tools are impedance-only since commit
`676c115`; update the checkout. If a recording shows `a4_cmd` frames, find what
enabled 0xA4 (ground rule 1) and remove it.

**Ctrl-C during a sweep makes a joint jump several degrees and ring.**
Cause (fixed in `49e126d`): homing held the joint at its pre-sweep target.
Update the checkout.

**After each joint's sweep the shoulder lurches back fast; the elbow aims at
its hard stop.**
Cause (fixed in `a3483f3`): a fixed 4 s linear ramp to 0 before homing.
Update the checkout.

**In a friction sweep the arm drops about 5° and bounces each time it
turns around while held out.**
Cause (fixed): every move of the swept joint started at its measured
position, which under load sits `g/kp` behind the target, so the spring let
go at once. Update the checkout.

**The hand stair-steps while a shoulder moves at teleop speed; the robot has
RMD-X8-P20-150 shoulders (`axol motor.info --l --id 1`).**
Cause: the X8-P20-120 gain sets pass the -150 gearbox's ripple into the arm
(see `history.md`). The config uses the -150 set once a bring-up has
recorded the motor models in `~/.almond/motor_models.json`. Check: that
file names the -150 on both shoulders of both arms for this hub;
`effective_config` shows host damper 10 on shoulder_1 and shoulder_2; the
calibration file and the panel settings carry no `kp` / `kd_host` /
`stribeck_gain` for those joints from an older tuning. The first session on
a new computer or after an arm swap runs the old set and logs a warning:
start it again.

**The whole arm buzzes, and the hand feels small steps, while shoulder_1 or
shoulder_2 moves; `can_trace.py summary` says `quiet`.**
Cause: an uneven RMD-X8-P20 shoulder motor (`SKILL.md`, "Uneven shoulder
motor"). The buzz is loudest at wrist_3, but the wrist is only where it
shows: wrist_3 shook 50–62 mdeg while shoulder_1 moved and 3 mdeg while
shoulder_2 did. The buzz is strongest near 50 and 25°/s, where it lands on
the arm's own mode at about 27 Hz. Fix: `axol tune.motor`. Don't replace
wrist motors for it.

**The arm cycle fails its push check on both shoulder_1s, but each passes
moving alone.**
Cause: not known yet. With both shoulder_1s turning, each motor shakes two to
three times as much at its own once-per-cycle frequency as it does alone, only
while lifting, swelling and fading over about 7 s (0.13 alone, 0.17-0.26
together in the arm cycle). It happens with and without a correction and at
different speeds. It is not simply shake through the body, and the supply
voltage the motors report stays steady (`history.md`, "The two arms
together"). Hand off. To see it, run the arm cycle with `--joints shoulder_1`,
once with `--no-left`, once with `--no-right` and once with both.

**A shoulder pushes nearly twice as hard as asked, or reads about 0.55x in
the arm cycle's torque check.**
Cause: the motor's `CURRENT_SAMPLE_RES` setting doesn't match the resistor
it is built with. The model name doesn't tell which: RMD-X8-P20-120s on
firmware 2026042402 have 2, a batch on 2026051001 has 1, and the -150 has 1.
The motor's own torque reading looks normal, only gravity shows it. Older
software refused to start and told people to write the "expected" value,
which is how good motors got the wrong one. The arm cycle now measures it
and corrects it. Power-cycle, then run it again. **Never write this setting
from a table or from another robot.** It was a real fault on the robot with
the uneven motors, but fixing it did not change the buzz.

**The arm cycle's torque check is off on several joints of one arm.**
Usually the payload: `--payload-kg` (the panel's **Payload kg per gripper**)
doesn't match what the grippers hold, so every joint is off by the missing
weight. Run it with empty grippers and 0. The test changes a motor only when
the rest of its arm reads correctly.

**One arm's wrist_1 (or another MyActuator joint) jitters with an item in
the gripper and looks fine with the gripper empty; its motor torque is
several times choppier than the same joint on the other arm.**
Cause: the motor holds another firmware's current-loop gains. The set goes
with the firmware version (X6-P20: 0.5 / 0.05 up to 2026042402, 0.4 / 1e-4
on 2026052501; see `history.md`), and the current loop runs under impedance
too. Check: `axol motor.info` on the joint and on its twin (or the panel's
motor readout) and compare `current_kp` / `current_ki` and the firmware
version. Fix: update the checkout. A bring-up from disabled writes the
firmware's own set and logs `firmware loop gains written to ROM`; a joint
found holding is only logged, so disable or power-cycle the arm first. A
motor whose model or firmware is not in the table is left alone: hand off.
Do not copy one robot's gains onto another: they differ by firmware.

**Joints sag for a moment when a tuning tool starts.**
Expected: the motors reset (~2.5 s, no torque, no brakes) before the holds
engage. Start with the arms hanging at rest; an arm raised at start-up will
drop.

**`no status reply — cannot tell whether it is holding` at start.**
A motor isn't answering: arm power off, e-stop pressed, CAN cable. Not a
tuning problem.

**`neither it nor a ±360° single-turn wrap … the zero has not been set`.**
A joint's reading is impossible for its zero. Either a glitch read during a
motor reboot (seen once, right after a violent 0xA4 move), or a lost zero.
Power-cycle; if it persists, `axol motor.set-zero-pos --guided` (Almond-guided).

**Homing "goes wild", or a shoulder drives itself into its end stop**
(stall error 0x0002). A motor's firmware planner acceleration was written to
0 (0/10 dps/s on the X8) — an old tool did this. Only matters on the 0xA4
loop, which nothing uses by default now. Hand off to Almond: they read the
motor's stored values and restore stock (5000). Don't run the firmware tools
yourself (ground rule 1).

**The arm moved by itself right after a CAN reconnect / `can.setup`.**
The USB CAN hub replays up to 10 stale frames per channel after an interface
flap, and a MyActuator acts on a 0xA4 frame without being enabled. `can.setup`
USB-resets the hub now; after any "TX queue stalled", unplug and replug it.

**A run behaves like the previous run's gains.**
Joints still holding after a cut run keep their old settings. Power-cycle the
arm after an aborted run.

**`contact: … torque residual N Nm exceeded 8.0`** — `tune.motion`'s contact
watchdog: something touched the arm or the gravity model is far off. Check
the space, then the calibration — and on a robot with its own end-effector,
that its gravity comp is loaded (`robot_report.py` → `effective_config`
wrist_3 `mass` / `com` aren't the stock 0.75 kg defaults).
It can also be a false alarm on a fast motion: the watchdog allows for
gravity but not for the torque that speeds the arm up. `fast_swing` tripped
it 1.3 s in on shoulder_2 (12 Nm, nothing touched). Check with the person
that nothing was touched, then use a slower motion. Don't raise the limit.

**`tune.motion` fails bringing up / calibrating a gripper on a gripperless
robot.** Set the panel's `axol.has_gripper` to false (`tune.motion` follows
it); on an older checkout pass `--no-gripper`.

**`tune.motion` behaves differently from teleop.** Older checkouts ran the
bare calibrated defaults and ignored the panel settings (hand-tuned gains,
link mass, stiffness). Update the checkout; the first output line says
`Config: panel settings …`.

**An elbow runs into its end stop in teleop, or the arms keep clear of the
wrong body.**
The panel's Axol model doesn't match the robot. Set to Ox Cart on a legacy
Axol, it lets the elbows bend 24° past straight, which the legacy limits
don't allow. Fix the model in the panel settings before anyone uses teleop.

**A calibration run hit something / the arm went where it shouldn't.**
The calibration tools have no tracking guard (only `tune.motion` does). Full
range passes go to the joint limits (jelly's left shoulder_1 swept −87…177°).
Clear the space, stay at the e-stop. Ctrl-C **once**: a second Ctrl-C aborts
the return home and leaves the arm energized and holding.

**Buzz at ~110 Hz on wrist_2:** never raise its kd (5 buzzed; 2.25 ships).
`kd` is encoded on 0–5; larger values are silently clamped.

**A ~9–13 Hz shudder in the shoulders / mast.** The stand has a mode there.
shoulder_3's host damper is 0 because damping pumped it; a host-damper Q
below 1 once excited it on shoulder_1. If a robot shudders with the shipped
Q 1 damper, A/B `kd_host_q` / `kd_host` on that robot.

**Slow motion feels sticky / ripply on shoulder_3 or the wrists.**
By design the runtime cancels little low-speed friction there: Stribeck gain
0 (it added wrist sway when tested in 2026-10), and the Coulomb term is smoothed
through zero (17% of `fc` at 1 °/s). Lever: `stribeck_gain` A/B (Phase 4).

## Calibration

**`! Gravity fit rejected: fitted CoM shift N mm exceeds the 60 mm cap`.**
(`tune.gravity`, and `tune.factory --no-held-poses`; otherwise the factory's
whole-arm fit sets the gravity.)
Benign. The data is fine (measured gravity matches the model to within ~5%
scale); the fit can only move one link's CoM with its mass fixed, and light
links (elbow / wrist_1, 0.25 kg) can't absorb a distributed load error. The
model plus `Fo` stays within ~0.3 Nm. Jelly rejected 7 of 14 joints.

**Gravity was tuned by hand (link `mass` / `com` in the panel).**
Panel settings override the calibration file. Run `tune.factory
--keep-gravity` (also when their mass / CoM are in `calibration.json`): fits run against their gravity, and only friction, Stribeck and
`Fo` are saved. Without it, `Fo` would be fitted against a model the robot
never runs (their heavier wrist_3 alone shifts proximal gravity ~1 Nm).

**Calibration has no effect.**
The file is scoped to the Axol hub's serial; a file from another robot (or
no hub attached) is ignored. `robot_report.py` →
`calibration["calibration.json"].matches_this_hub`.
Or it was saved for another user. Where `ALMOND_HOME` isn't set
(`systemctl cat axol.service` shows it), the service and anything run with
`sudo` use `/root/.almond`, and a tool run without `sudo` uses the login
user's `~/.almond`. Compare both files, and run the report the same way as the
thing you are checking.

**A saved motor correction isn't used** (no `(corrected)` in the arm cycle,
a warning at start-up).
It is dropped on purpose when the motor or its firmware changed, when its zero
moved more than 10° (a re-zero at the end stop is followed), when they can't be read, or when the joint got its first slow-profile
friction calibration after the correction was measured. Run `tune.motor`
again. Software without `tune.motor` ignores the field.

**Settings keys under `axol.experiments.*`** (e.g. `friction_load_gain`,
`integrator_hz`) no longer exist; they are dropped silently. Harmless.

## Environment

**`cannot enter SCHED_FIFO … refusing to arm without real-time scheduling`.**
Rebuilding the core strips its capabilities. `sudo setcap
cap_sys_nice,cap_ipc_lock=ep rust/axol-rt/target/release/axol-rt` (or `axol
rt.install`). `tune.factory` doesn't need it; `tune.motion` and teleop do.

**`wrist IMU: … camera did not open in time — no IMU metrics`.**
The wrist cameras didn't come up (seen on both after a reboot). On a robot
that has cameras, fix them (below) rather than fall back: the encoder sway
is the fallback for robots without cameras. A robot without cameras: plan
with `--no-imu`.

**`ext_imu.py attach`: `the motion isn't in the IMU log`.** The IMU is on
the other arm (`--side`), loose in its mount, or its clock is more than
2 s off the robot's (`--search 10`, then fix the sync). `doesn't cover the
run`: it wasn't logging then, or its timestamps aren't Unix time.
`gravity must be included`: the logger outputs linear acceleration — log
the raw accelerometer.

**Fix the wrist cameras:** `sudo systemctl restart zed_x_daemon`, then check
an IMU opens before a session (a run prints the `wrist IMU (…)` line). Only one
process can own a ZED camera — teleop or the panel holding it blocks a run.

**Teleop over SSH refuses to start (SCHED_FIFO):** `sudo prlimit --pid $$
--rtprio=20:20` in that shell first.

**A flag "doesn't exist":** the system-wide `axol` (an older install) runs
instead of the checkout's. Use `~/axol/.venv/bin/axol` or `uv run axol`.
`axol serve` / the panel also run the installed version until it's updated.

**`tune.motion` keeps no log:** pipe it: `… 2>&1 | tee ~/run.log`.

**`Automatic CAN discovery failed: … requires root` from `axol serve`.**
CAN discovery needs root; run via the installed service, or `axol can.setup`.

**A tool can't open the bus / waits forever.**
Something else owns it: `axol serve` (systemd `axol.service`), teleop, a
tuner. `robot_report.py` → `system.processes_on_the_robot`.

**Updating the checkout.**
`git pull --ff-only` in `~/axol`. Rebuild the core only if `rust/` changed
(`git diff --stat OLD HEAD -- rust`), then re-grant real-time (above).
Dependencies only change with `pyproject.toml` / `uv.lock`; on a Jetson
never run a bare `uv sync` (AGENTS.md has the safe command).

## Measurement

**A buzz "doesn't follow the motor's angle".**
Check it on a constant-speed sweep before believing it. The arm cycle
speeds up and slows down all the time, which smears a pattern that repeats
by angle; the same buzz locked to 196 cycles per turn as soon as the speed
was constant. Buzz frequency = joint speed (°/s) × 196.1 / 360, and twice
that.

**A joint's own encoder says it jerks, or says it is smooth.**
On an uneven motor the position reading itself is wrong by up to 0.5°, so
steps in it can be false, and a setting can look better there while the arm
gets worse. Compare with the motor's own speed signal, a held light joint
(wrist_2, wrist_3) or the elbow.

**Results flip between runs.**
Creep ripple drifts ±30% between sessions, and a joint can switch between
a rough and a smooth state from one run to the next (right shoulder_3: ~32 vs
~20 mdeg). Only interleaved rounds in one session count; ≥ 3 rounds.

**The scorecard RMS looks huge (1–1.5°).** That is mostly tracking lag
(55–65 ms), not wobble. Judge wobble on the wrist IMU and on `lagfree`.

**The person says it feels "notchy" but the numbers improved.** Their hand is
a sensor too: stick-slip they feel is real. Trust a recording plus their
report together, and ask what exactly they feel and where.

**A video shows "oscillation" but the numbers say quiet / command jitter.**
Handheld 30 fps video can't resolve a few millimetres, and the arm follows its
input exactly — a jittery tracker looks like a shaking arm. Trust
`can_trace.py summary`.
