# What was tried, what won, what shipped (jelly, 2026-09-22 → 10-08)

Two weeks of tuning Almond's jelly robot (right arm mostly), plus later work
on robots in the field, on -150 shoulders and on uneven shoulder motors (own
sections at the end). Read this before proposing a change: most obvious
ideas were already tried, with numbers. Gains below are the shipped defaults unless marked.

## The problem and what causes it

- **Symptom:** slow teleop wobbles at the hand — a 1–3 Hz sway (what an
  operator feels) plus 3–15 Hz shake. Untuned, `slow_osc` read **4.3–4.5 mm**
  vertical at the wrist IMU.
- **Mechanism:** separate 1.2–2 Hz rings (ζ ≈ 0.5–0.6) kicked by stick-slip,
  not a sustained oscillation — one cycle predicts only 0–8% of the next.
  The ripple frequency stays near 2 Hz whatever the speed, so it is
  stick-slip, not cogging (cogging scales with speed).
- **Who:** shoulder_1 carries 65–75% of the 1–3 Hz sway, then shoulder_2 and
  the elbow; the elbow dominates 3–15 Hz.
- **Ceiling:** encoders explain 67–83% of the IMU wobble before tuning but
  only ~40% after learning — the rest is flex past the motor encoders that
  joint control can't see. The gearbox isn't it: the output encoder (0x60)
  agrees with the control position within ~7 mdeg.

## How the shipped configuration was reached

1. **Impedance at 240 Hz, firmware loops abandoned** (Sep 22–23).
   - Position controller (every joint on its firmware loop, 400 Hz): 85 Hz
     wrist buzz, then a CAN TX stall.
   - 0xA4 on shoulder_1/elbow inside impedance: ~0.6 mm tip shake at
     position_kp 1.0/1.4, but on the edge of stability (pkp 1.4 passed twice,
     then vibrated three times; 2.0 vibrated at once); lag 60–65 ms; no
     compliance, no feedforward, contact watchdog blind; `speed_kp` is its
     only damping and also the buzz knob.
   - The planner (`planner_accel` 60000) aborted on fast moves (lag 135–213
     ms); `planner_accel` 0 written by mistake made homing "go wild".
   - Damiao wrists on position-velocity: +14–39% tip shake, a 4 Hz ring.
   - Loop rate 240/400/480 made no measurable difference.
   - On another robot the stock 0xA4 loop later oscillated a shoulder
     (see known-issues). Firmware gains are now left stock and 0xA4 is
     opt-in everywhere.
2. **Friction calibrated in the runtime's own law** (`tune.friction
   --profile slow`, then `tune.factory`): sliding `(fc + fl·|g|)`, `fo`, and
   a Stribeck excess with `vs ≤ 5.7°/s` (left free, it swallowed the whole
   curve: fc 0, ±0.7 Nm flipping at rest). jelly's fits are every robot's
   fallback.
3. **shoulder_1** (s1_creep 3°/s ripple p2p 282 → 62 mdeg over 6 rounds):
   Stribeck 0.5 (pole 40) was the first big win on slow_osc (4.41 → 3.01
   mm); 0.7–0.9 at pole 20 were worse, 0.8 at pole 40 wins on creep;
   kd 5; kp 450 (kp 500: no gain); host damper 70 at 3.2 Hz Q 1 → **110 at
   2.6 Hz Q 1** (Oct 6: creep −29%, slow_osc 1–3 Hz −15% alone).
4. **elbow:** kp 130 → 200, kd 5, host damper 10 at 1.6 Hz Q 1.5,
   Stribeck 0.8. Damper centres at 3 / 4.5 Hz and kp 150–350 later: within
   noise at the tool, more acceleration.
5. **shoulder_2** (Oct 6): kp 250 → **500**, kd 3.5 → 5, host damper 35 →
   **70** (pose-tracked band), Stribeck **0.8** (creep −46…−59%).
6. **Result:** slow_osc **~2.5 mm** (−43% vs untuned); the Oct 6 sweep added
   ~−7% 1–3 Hz sway (per round −13…0%) with accel +6%.

Shipped defaults (both arms):

| joint | kp | kd | host damper | Stribeck (pole) |
|---|---|---|---|---|
| shoulder_1 | 450 | 5 | 110 at 2.6 Hz, Q 1 | 0.8 (40) |
| shoulder_2 | 500 | 5 | 70, pose-tracked band | 0.8 (40) |
| shoulder_3 | 180 | 5 | 0 — it pumped the 8.7–11 Hz mast mode | 0 |
| elbow | 200 | 5 | 10 at 1.6 Hz, Q 1.5 | 0.8 (40) |
| wrist_1 | 180 | 1.7 | 0 | 0 |
| wrist_2 | 130 | 2.25 — kd 5 buzzed at 110 Hz, never raise | 0 | 0 |
| wrist_3 | 130 | 2.0 | 0 | 0 |

## Per-joint lever results (creep = encoder ripple; tool = slow_osc IMU)

| joint | lever | creep | at the tool | status |
|---|---|---|---|---|
| s1 | Stribeck 0.5 → 0.8 (pole 40) | −25%…−35% | 1–3 Hz −30% (vs none) | shipped |
| s1 | Stribeck 1.0 | worse (130 vs 79) | — | rejected |
| s1 | kp 500 | worse (113 vs 79) | — | rejected |
| s1 | damper 110 at 2.6 Hz | −29% | 1–3 Hz −15% | shipped |
| s1 | damper 140 at 2.6 / at 2.2 Hz | — | −6% / 3–15 Hz +8–11% | not shipped |
| s1 | 480 Hz (with kp 450) | −25% once | no change | not shipped |
| s1 | cogging map | no effect | — | removed |
| s1 | dither 1 Nm | — | +3% vert, accel +12% | rejected |
| s2 | kp 500 kd 5 damper 70 Stribeck 0.8 | −46…−59% | −2% alone | shipped |
| s2 | Stribeck at old kp 250 | ripple +30% | — | was off until kp 500 |
| elbow | kp 300–350, damper 20 | −19…−34% | IMU vert 1.10 → 1.22–1.31 (worse) | not shipped |
| elbow | cogging map + damper | −56% on el_creep | no difference on slow_osc | removed |
| s3 | kp 300–400 | −28…−51% | IMU +8% | not shipped |
| s3 | Stribeck 0.8 (Sep 29 fits) | ripple +18%, IMU sway +39% | — | off |
| s3 | Stribeck 0.4 / 0.8 (Oct 7 fits) | right −23%, left none | right IMU −34% (2 rounds) | **open — needs slow_osc + IMU on both arms** |
| w1 | kp 400 kd 3.5 | −48% | IMU 0.16 → 0.21 | not shipped |
| w1 | Stribeck 0.4–0.8 | right −12…−15%, left none | unchanged | open |
| all | every creep winner together | — | 3–15 Hz +23%, accel +32% | rejected |

**Lesson:** per-joint creep wins (−30…−57%) became at most −7% sway at the
tool, and stiffer or more damped settings trade 1–3 Hz sway for 3–15 Hz
shake. Screen on creep; decide on slow_osc with the wrist IMU.

**Without a camera (Oct 8):** the same sway from the encoders (wrist flange
by forward kinematics, `enc.low_mm`), re-scored on all 740 saved slow_osc
runs: per variant it followed the IMU's change at r = 0.75 and in direction
on 12/12 variants where the IMU moved > 5%. It over-credited dither (−10…−14%
vs IMU 0…−4%), shoulder_2 alone (−14% vs −2%) and one deployed config
(−12% vs +1%, with 3–15 Hz +13%). At a 15% bar none of those pass; the
five that do were all IMU winners (−11…−15%), but the IMU's smaller wins
(−5…−10%) don't show. So without a camera only big improvements are
detectable, and an encoder `better` is a candidate, not proof.
All of this was with the stock gripper and camera on the wrist.

## Rejected — don't re-propose without new evidence

- **Feedback from the wrist camera IMU** (Python and in the realtime core):
  up to −40% vertical, but accel +35–39% — high-frequency oscillation the
  user called "not acceptable"; the camera's mount drifts (gyro vs FK R²
  0.996 → 0.918 overnight); and the fix must work without a camera. Removed.
- **Encoder-only / gyro "tip" damping:** collocated (same as more kd_host);
  1–3 Hz worse at every gain and band.
- **Disturbance observer in the core:** no better than session drift, more
  3–15 Hz (waterbed). Removed.
- **Cogging cancellation:** helped only an elbow-only creep; nothing on
  slow_osc (2.84 vs 2.95 mm, inside noise); per-motor maps made robots tune
  differently. Removed. (An uneven motor is a different fault: its error
  repeats at 196 and 392 cycles per turn, and a map of it does work. Last
  section.)
- **Command notch** (2.1 / 5.5 Hz): no effect on slow_osc.
- **Learned corrections** (`--learn`, `--learn-imu`): joint error −94%, IMU
  −28…−45% — but ~85% motion-specific; a model predicting them from the
  motion had leave-one-out R² ≈ 0. Research only.
- **Tracking-model inversion** (`--invert`): lag −40…−80%, sway only −5…−8%.
- **Gravity correction from a wrist-mass fit** (wrist_3 +0.11 kg): mean
  errors better, elbow worse; vertical 3.77 vs 3.01.
- **Friction-law changes:** wider `vs` changes nothing; negative `fv` fixes
  30°/s but extrapolates to zero friction at 60–112°/s (needs a runtime
  saturation). A position-indexed friction map: friction ripple doesn't
  repeat by angle (r ≈ 0.02–0.06). LuGre: no better than static.
- **Higher `fc`, stiction 0.3, dither:** noise or worse.
- **Backlash compensation / mechanical changes:** excluded by the user.

## Calibration findings (Oct 7, both arms)

- Friction fit within ~10% at 2–15°/s; low at 1°/s (runtime smooths through
  zero), high at 30°/s (can't fall with speed). The runtime cancels 53–62%
  of 1°/s friction on Stribeck joints, 11–21% where Stribeck is 0.
- Gravity: 7/14 CoM fits rejected by the 60 mm cap — the one-link,
  fixed-mass fit can't absorb a distributed ~5% load error. Harmless with
  `Fo` (≤ 0.3 Nm; left s1 0.74). Fix (built Dec 21, not yet run on a
  robot): `tune.factory`'s last step holds 18 sweep poses per arm, each
  reached from above and below, and fits all 7 links' mass and m·c at
  once (`tuning/arm_gravity.py`), saved only when it predicts held-out
  pose groups ≥ 10% better. In sim (wrist +0.12 kg, forearm +8% with its
  CoM off 13 mm) it cut random-pose torque error 0.36 → 0.05 Nm on s1 and
  predicted gripper error 3.6 → 0.4 mm. Not the rejected wrist-mass fit
  below: that fitted one mass from motion.
- Old vs new calibration on creeps: elbow new better (−10%), s3 new worse
  (+28%, fixed by Stribeck), others equal.

## Resting accuracy on Jelly v2 (Dec 19–21, uncalibrated robot)

- **Symptom:** the left arm stopped 0.3–0.75° short of jog targets at rest,
  mostly the elbow (fingertip ~6 mm low); right within 0.2°.
- **Cause:** never factory-calibrated (empty `factory_calibration.json`,
  no `calibration.json`): coded gravity model and the uncalibrated gains
  (elbow kp 130), so gravity error became sag.
- **Settle** (`jog/settle.py`): after a plan's move it closes each joint
  onto its target on the encoders (0.03°, 4 rounds, offset ≤ 1°). Tips
  ended 0.3 mm apart by encoder FK; tape agreed within ~2 mm.
- **Right shoulder_2 stick-slip in the settle:** −0.24° became +0.17°.
  Halving the correction after a sign change was simulated with static
  0.15–0.4° / kinetic 0.02–0.1° bands: no better, often worse (it winds
  the offset up while stuck). The landing spread is set by the static
  band, not the step: don't re-propose step halving; calibrated Stribeck
  is the lever.
- **Settle log** (`~/.almond/settle_samples.jsonl`): each corrected settle
  logs target and offset; `axol tune.gravity-refit` fits gravity from it.

## A robot in the field (Oct 6–8)

- A left shoulder_1 oscillated during `tune.factory`: the old tools homed on
  0xA4 one joint at a time; reproduced only with the rest of the arm stiff
  on firmware loops (~2 Hz, growing). Fixed by impedance-only calibration.
- Gravity tuned by hand in the panel settings is kept with
  `tune.factory --keep-gravity`.
- Lesson for later reports of "one arm oscillates in teleop": a phone video
  can't tell input jitter from control ringing — record the bus (Phase 1).

## RMD-X8-P20-150 shoulders (Nov 13–14, four arms of two robots)

- **Symptom:** stair-stepping of the hand while a shoulder moves at teleop
  or ROM-test speed; fine at creep speeds. Worst on shoulder_2, and worse
  after `tune.friction --save` had switched the joint to the calibrated set.
- **Cause:** the -150 gearbox has a position-locked ripple at about 36, 44
  and 53 cycles per joint revolution (3–9 Hz at 0.3–0.9 rad/s). It is a
  position error between motor and arm, so the arm sees it in proportion to
  the joint's control stiffness in that band. Stiffer springs and the wide
  host damper pass more of it on.
- **The joint's own encoder is the wrong metric here:** its 2–13 Hz ripple
  stays the same or improves on the stiff sets (shoulder_1: 55 mdeg on the
  calibrated gains, 92 on the defaults, 107 on the soft set) while the arm
  shakes two to four times more. What follows the shake: the swept joint's
  motor torque ripple, and the deflection of a held light joint (wrist_2
  under shoulder_2, the elbow and wrist_3 under shoulder_1). No camera or
  IMU was on these robots.
- **What won:** kp 250, kd 3.5, host damper 10 pose-tracked at Q 3 on both
  shoulders (numbers in `numbers.md` and beside `_X8_150_GAINS`). Torque
  ripple −64…−84% on shoulder_2 and −43…−76% on shoulder_1 against the
  X8-P20-120 sets, with lag and the post-stop ring unchanged against the
  uncalibrated set.
- **What did not:** kp 180 (no better than 250); a damper pinned on the
  ripple at 5.4 Hz (−20% encoder ripple, a sustained 2 Hz swing at rest;
  at twice the gain unstable at 1.7 Hz, e-stopped); a position-indexed
  torque feedforward fitted to the ripple (no effect: it is not a torque
  disturbance); wrist_2 kp 130 → 60; Stribeck on or off (no effect at this
  speed).
- **Not tested:** creep speeds and `slow_osc` on the soft set, and the
  Stribeck cancellation at kp 250 on this motor, which is why it is saved
  off for these joints.
- **Torque scaling:** holding torque was 0.95–1.00× the gravity model on
  six shoulder joints, so CURRENT_SAMPLE_RES 1 is right for the -150.
- **Friction** (slow profile, six fits): sliding 0.08–0.81 Nm at no load
  plus 0.031–0.052 Nm per Nm of gravity load, about 0.9–1.3 Nm at mid
  load; `fo` −0.75…+0.17 Nm with no pattern between arms. The fallback is
  the mean (`_X8_150_FRICTION`).
- **Friction tool:** the sweeps carry no gravity feedforward, and each move
  started at the measured position, so a loaded joint (5° behind its target
  at 21 Nm) dropped 5° and bounced at every turnaround. Moves now start at
  the last commanded position. Under the tool's plain PD a -150 shoulder
  still rings about 1° at 2 Hz in the 15°/s pass (the ripple sits on the
  spring's own mode there) and when a fast pass brakes.

## Current-loop gains that belong to another firmware (Nov 18, one robot)

- **Symptom:** in the ROM test with 2 kg gripped, left wrist_1 wobbled
  30–69 mdeg while holding (3–15 on the right arm) and looked jittery
  through its sweep. With empty grippers nothing was visible.
- **Cause:** that motor (RMD-X6-P20-60, firmware 2026052501, factory-dated
  2026-05-16) held `current_kp` 0.5 / `current_ki` 0.05, the set every X6
  on firmware 2026042402 carries. Its five X6 siblings on 2026052501 held
  0.4 / 1e-4. Writing 0.4 / 1e-4 brought the loaded hold to 5–17 mdeg and
  the operator saw no jitter. One run before, one after.
- **What it is not:** the friction calibration (feedforward off: torque
  chatter 0.090 against 0.071 Nm), kp or kd (kd halved 0.064, kp 120 0.065,
  inside the 0.064–0.100 run-to-run spread), the software version, the bus.
- **Empty-gripper tests do not show it.** Creeps and ROM-speed sweeps
  scored the same before and after the write (torque chatter 0.07–0.10 Nm
  on the left against 0.02 on the right, tracking equal). Only the loaded
  run separated them. Softer wrist_1 gains made the unloaded torque ripple
  worse (13–45 Hz: 9 cNm at 180 / 1.7, 14–16 at kp 120 or 90, 13.5 at
  kd 2.5).
- **Still there after the fix:** that motor's torque ripple at about 196
  cycles per joint revolution (once per electrical cycle), 0.10–0.17 Nm
  against a third of that on the right; 16–28 Hz at ROM speed.
- **Sets read on assembled arms (three robots):** X6 2025070202 and
  2026042402 0.5 / 0.05 (six motors each); X6 2026052501 0.4 / 1e-4
  (five); X8-P20-120 2026042402 and 2026042403 0.8 / 0.08 (four each);
  X8-P20-150 2026083101 1.03 / 0.02 (four). Bring-up writes a cold
  MyActuator joint's set when it differs (`_MA_STOCK_CURRENT_GAINS`).
- **Not tested:** whether the position and speed gains, which also differ
  by firmware, matter anywhere outside the 0xA4 loop. They are left as the
  motor holds them.

## RMD-X8-P20-120 on firmware 2026051001: uneven push (Dec 28–29, one legacy Axol)

**Status: open.** `tune.motor` fixes each joint moving alone. Both shoulder_1s
still fail the arm cycle when the arms move together. One robot, three bad
motors (both shoulder_1s, right shoulder_2; factory date 2026-05-16), against
its own -150 left shoulder_2 and jelly's -120s on firmware 2026042402. As of
Dec 29 it is not in a release, and the corrections saved on that robot do
nothing until it runs software with `tune.motor`.

### What is wrong with these motors

- **Symptom:** more jitter than normal in the arm cycle; the operator felt
  "steps when moving instead of it being smooth".
- **Fault 1, the push (the buzz).** The real torque differs from the reported
  torque once and twice per electrical cycle: 10 pole pairs × 19.61 gearing =
  **196.1 cycles per joint turn**, and 392. Measured peaks: 196.0 and 392.1.
  - The twice-per-cycle part grows with load, roughly 13–15% of it (about
    2.7 Nm on the right shoulder_1), and has nearly the same size and
    phase in both directions, at all speeds and in separate runs. It is a
    fixed property of the motor.
  - The motor's own torque reading is smooth, so it can't correct itself.
  - The arm has a mode near 27 Hz. The buzz lands on it at 50°/s (once per
    cycle) and at 25°/s (twice), so those are the worst speeds.
  - On the way up at 50°/s and the same gains, the once-per-cycle buzz was at
    least 15× jelly's and the twice-per-cycle one about 8×.
- **Fault 2, the reading (the steps).** The output position is wrong by a
  pattern fixed to the angle: up to 0.21° in front and 0.36° over the full
  range on the right shoulder_1, 0.42° and 0.50° on the left. Up and down
  sweeps fitted separately agree (r = 0.98). The controller chases it.
- **Different hardware under the same model name:** position sensor 131,072
  counts per turn (jelly's 16,384), current sample resistor 1 mΩ (jelly's 2),
  current read in steps twice as coarse with about 2.5× the noise.
- **Cause inside the motor: not proven.** Current sensors that don't read
  equally would explain the part that grows with load. The once-per-cycle
  part isn't explained. MyActuator has not been asked yet.
- These motors hold current-loop gains 0.8 / 0.08, like the older -120s. This
  firmware has no entry in `_MA_STOCK_CURRENT_GAINS`, because its right set
  isn't known.
- X6 wrist_1 of the November robot (section above) has the same 196-cycle
  signature and the same factory date. `tune.motor` covers X8-P20 shoulders only.

### What did not fix it

| Tried | Result |
|---|---|
| Current sample resistor 2 → 1 | a real fault (reported torque 0.54–0.56x of gravity → 0.89–1.12x), but the jitter stayed |
| Current-loop ki 0.08 → 0.02 (in RAM, the -150's value) | no change at any speed, by the numbers and by feel |
| -150 damping (host damper 40 / 35 → 10) | buzz −9% at the joint; slow wobble at the elbow −36% |
| the same with kd 3.5 → 5 | buzz −31% at the joint, −24% at wrist_3. 5 is the most the motor accepts |
| host damping aimed at 27 Hz | not run: with the loop delay it pushes the buzz along instead of braking it |
| the same, sign flipped | −25…−28% (predicted 50%), slow sway +28–30% |
| online canceller that learns while moving | buzz −67% at 50°/s on one joint, but no single tuning held at 25, 37 and 50°/s: two retunes took 50 up from 0.027–0.030° to 0.054° and 0.065° at the wrist. Dropped: it treated the symptom |
| standing slow damper beside the canceller | slow sway 0.73 → 0.37 mm at the hand, but the elbow and motor worked harder and the operator liked it less |
| blaming the gearbox | wrong. At the same move and gains jelly's shoulder_1 read 2.6°/s of speed ripple against 14°/s, and most of the 14 turned out to be the false reading |

Factory calibration alone is no fix either. It moves a -120 shoulder to the
stiff calibrated set (kp 450, host damper 110), which on -150s passed two to
four times more ripple into the arm. Not run on this batch.

### What works: `tune.motor`

A map of the reading error by angle, and a table of the missing push fed
forward in phase with the electrical cycle. Both are measured per motor and
off unless that motor needs it. With it go kd 5, host damper 10 at Q 3 and a
27 Hz notch on the host damper.

| Joint (full range, alone) | Vibration | Unevenness |
|---|---|---|
| right shoulder_1 | −68%, rerun −69% | 0.33 → 0.09 |
| left shoulder_1 | −69%, rerun −66% | 0.34 → 0.115 |
| right shoulder_2 | −72% | 0.19 → 0.03 |
| left shoulder_2 (-150) | healthy, nothing saved | 0.03 |

No safety stop in any run. What it took to get there:

- **One table for all speeds, by signed load, one per direction.** The first
  version was fitted per speed and in front of the body only. It read −53 to
  −72% on its own swings and still failed the arm cycle (0.22 and 0.23):
  behind the body gravity pulls the other way, and its 50°/s table was poor.
- **Measure how the arm answers a push while it is quiet.** The answer was
  about 5× stronger once the buzz was small. Swings with a small remaining
  buzz count most in the fit.
- **Refine on the robot.** The first fitted table takes most of it; two to
  five more swings take the rest.
- **Test pushes of 0.4–1.0 Nm** in three phases are enough to see the answer.

### The two arms together (the open problem)

| Arm cycle unevenness, limit 0.15 | left s1 | right s1 | right s2 | left s2 |
|---|---|---|---|---|
| no correction | 0.27 | 0.31 | 0.13 | 0.05 |
| first corrections (front only) | 0.22–0.23 | 0.23–0.24 | 0.05 | 0.03 |
| full-range corrections | 0.26 | 0.17 | 0.03 | 0.03 |
| the same, one arm at a time | **0.13** | **0.13** | — | — |
| the same, shoulder_1 sweep, both arms | 0.19 | 0.21 | — | — |
| after one more refinement each | 0.17 | 0.22 | 0.03 | 0.03 |

- With both arms moving, each shoulder_1 shakes more than it does alone. The
  excess is mostly the once-per-cycle part near 50°/s (24–28 Hz): two to four
  times what the same joint shows alone. Two runs of the same corrections
  differ by 0.04–0.07.
- **More one-arm fitting has run out.** At 50°/s two runs of the same motor
  disagree (0.034–0.043) by about as much as is left to remove (0.05–0.07).
- **Fitting both corrections together did not help** (both arms in mirror, 5
  test pushes, 2 tries, 3 interleaved rounds): left 0.185 → 0.184, right
  0.160 → 0.168. A simulated pair had gone from 0.31 to 0.02.
- **Why: what is left is not the same every time.** With identical settings
  the once-per-cycle shake at 50°/s changes from swing to swing by as much as
  its own size, while the twice-per-cycle part mostly repeats. A fixed table
  can't remove that, so more fitting is pointless until the change is
  understood.
- **The change is per swing, not per start.** Two swings within one start
  differed by 0.157 (left) in one start and 0.039 in another; different
  starts differ by 0.05-0.21. So a small adjustment after each start would
  not fix it. Within a swing the moves agree: five predict 48-83% of the
  change in the sixth.
- **It needs both shoulder_1s turning, with or without a correction.** Five
  identical 37 deg/s moves per start, once-per-cycle shake (left / right)
  and its change between repeats:

  | Arms moving | shake | change |
  |---|---|---|
  | one, corrected | 0.06 / 0.04 | 0.02 / 0.02 |
  | both, corrected | 0.12 / 0.11 | 0.12 / 0.11 |
  | both, not corrected | 0.18 / 0.18 | 0.15 / 0.16 |

  So the one-arm correction works and repeats; the rest comes from the pair.
- **It swells and fades on a slow cycle of about 0.13-0.14 Hz (7-7.5 s)**,
  the same in both arms, mostly in two stretches of the move. The phase
  differs from start to start. In the core only the shake and the loop's
  reaction to it follow it, not the loop timing or the feedback age.
- **At different speeds (37 and 25 deg/s) it stays.** Each motor's own
  once-per-cycle line at 37 deg/s is 0.11-0.12 / 0.11 against 0.05 / 0.03
  with the other arm still. The other motor's lines reach only 0.01-0.04, so
  it is not simply shake passing through the body.
- **The rate is the same in both arms, measured separately, in every start**
  and crept from 0.130 to 0.145 Hz over one session (0.130 again after an
  hour's rest).
- **Only while lifting.** Change between repeats 0.12-0.21 when the motor
  puts out 5-15 W, 0.02-0.03 when it lowers or carries little. With one arm
  moving, lifting makes no difference (0.01-0.02).
- **Not the supply voltage, as far as the motors can report it** (0x9A, 0.1 V
  steps, read every tick by a test-only core through the `AXOL_RT_ENC2`
  lane): 24.0-24.3 V at any load, no sag when both lift. A turning motor
  shows a 0.08-0.09 V line at its own frequency; 0.005-0.007 V of it reaches
  the other motor. Faster ripple than the reading can show is not excluded.
- **The cause is still open.** One slow 1.1-1.3 Nm vector per motor, through
  the response measured place by place, explains 45-60% of the change.
- **Adjusting two slowly changing numbers per motor does not work.** Replayed
  on seven two-arm recordings per arm it left the shake the same (about 5%
  less with the response measured place by place), and a 30% / 30 deg error
  in the response made most of them worse. Not flown.
- An uncorrected swing at 50 deg/s with both arms tripped the vibration guard
  (left shoulder_1, 0.30 deg RMS) 4 s in. Use 37 deg/s for such tests.
- **Checked and not the cause:** the arms out of step (within 1 ms, one swing
  3 ms); one constant extra push per motor (explains 19%, shuffled data 13%).
- **Tried, not kept: predicting the shake across the push delay,** on the
  theory that the 54 Hz push pumps the 27 Hz mode. 4 interleaved rounds: left
  0.197 → 0.171 (3 of 4 rounds), right 0.161 → 0.160. The swing-to-swing
  change stayed. Reading the table at the commanded angle instead looked
  worse in simulation and was not flown.
- **Also possible, not built:** let the table depend on angle as well as
  load. Fitted on one run it predicts the other run 19–25% better.
- **Not worth it so far:** a slow once-per-turn reading error of about 0.2° on
  each shoulder_1. It is real, but correcting it did not lower the predicted
  leftover.

### Lessons

- **Compare with a good robot early.** The same move at the same gains on
  jelly settled in one run what a day of theory had not.
- **The operator was right each time the numbers said otherwise:** the
  resistor, the gearbox, the retuned canceller, the current loop. When they
  say no better, look for what the metric misses.
- **Find the source before tuning a cure.** Slow sweeps and the 196-cycle
  arithmetic pointed at the motor; the canceller was tuned before that was done.
- **Sweep at constant speed** to see a pattern that repeats by angle. In the
  arm cycle's changing speed the buzz looked like a fixed 25–29 Hz mode, and
  was reported as one.
- **Simulation chose badly.** All 210 simulated cases improved with a
  canceller tuning that made the arm worse. Use it to reject ideas and to
  find sign errors, not to pick settings.
- **A joint fixed alone is not a robot fixed.** Finish with the arm cycle,
  both arms, full range.
- **For an A/B "without",** `without_motor_corrections()` in
  `robot/config.py` only drops the damping. The tables load separately
  (`load_motor_corrections`), so a true "without" needs both off.

### Not tested

A payload (the push fault grows with load, and the correction only knows the
load from the gravity model, so an undeclared item in the gripper is not
seen), a power cycle and a hot motor, a joint that already has slow-profile
friction (it keeps its stiffer gains), the motor step inside `tune.factory` on
a real arm, and jelly as the good robot that must save nothing.
