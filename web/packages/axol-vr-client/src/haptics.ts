/**
 * Controller haptics: turns the server's per-hand levels into vibration pulses.
 *
 * The teleop server pushes `{"type":"haptics","value":{"left":{near, force},
 * "right":{near, force}}}` (~30x/s while anything plays, then one all-zero
 * push). Both levels are 0 to 1:
 *
 * - `near`: how close that arm is to the IK's arm/body collision boundary.
 *   Played as short ticks that speed up as it rises, like a parking sensor.
 * - `force`: how hard that arm pushes on something (torque past nominal).
 *   Played as throbs that get stronger and closer together as it rises, until
 *   they merge into a solid rumble at full force. Wins over the ticks; the
 *   throbs are longer than the ticks, so the two feel different.
 *
 * The client adds one pattern of its own: a strong double buzz, repeated, while
 * a controller that is driving the robot is out of the headset cameras' view
 * (WebXR `emulatedPosition`). The server holds that arm (or, in absolute mode,
 * disengages) until tracking returns, so this one wins over everything.
 *
 * Pure so the pattern is testable; `useAxolHaptics` drives the controllers.
 */

/** One hand's levels, each 0 to 1. */
export type AxolHandHaptics = { near: number; force: number }

/** Both hands' levels, as the server pushes them. */
export type AxolHaptics = { left: AxolHandHaptics; right: AxolHandHaptics }

/** One pulse to play: strength 0 to 1 and length in ms. */
export type HapticPulse = { intensity: number; duration: number }

/**
 * Per-hand pattern state: when the next pulse is due (`performance.now()` ms),
 * and, for the tracking-lost double buzz, whether it is playing and which of
 * the pair is next.
 */
export type HapticClock = { nextAt: number; lost?: boolean; second?: boolean }

export const SILENT: AxolHandHaptics = { near: 0, force: 0 }

// Proximity ticks: interval from just inside the onset down to the boundary,
// and tick strength over the same range.
export const TICK_SLOW_MS = 350
export const TICK_FAST_MS = 70
const TICK_MS = 25
const TICK_MIN = 0.2
const TICK_MAX = 0.6
// Push throbs: interval and length from just past the push torque up to full
// force, and strength over the same range. At full force each throb is
// re-issued before the last one ends, so they merge into a solid rumble.
export const THROB_SLOW_MS = 300
export const THROB_FAST_MS = 40
const THROB_LONG_MS = 100
const THROB_SHORT_MS = 60
const THROB_MIN = 0.3
// Levels older than this are dropped (link lost mid-rumble).
export const HAPTICS_STALE_MS = 300
// Tracking lost: two full-strength buzzes LOST_PAIR_MS apart (start to start),
// the pair repeating every LOST_REPEAT_MS. Longer and stronger than any tick
// or throb, and the rhythm is unlike either.
export const LOST_PULSE_MS = 70
export const LOST_PAIR_MS = 150
export const LOST_REPEAT_MS = 600
const LOST_INTENSITY = 1
// Tracking must stay lost this long before the buzz starts, so a one-frame
// dropout doesn't buzz.
export const LOST_ONSET_MS = 100
// If teleop disengages while a controller is still lost (absolute mode does
// this on purpose), keep buzzing this long so the operator still feels why.
export const LOST_LATCH_MS = 1500

function level(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? Math.min(Math.max(value, 0), 1) : 0
}

function parseHand(raw: unknown): AxolHandHaptics {
  if (!raw || typeof raw !== "object") return SILENT
  const hand = raw as Record<string, unknown>
  return { near: level(hand.near), force: level(hand.force) }
}

/** Parse a `haptics` push value; null when it isn't one. */
export function parseHaptics(value: unknown): AxolHaptics | null {
  if (!value || typeof value !== "object") return null
  const v = value as Record<string, unknown>
  return { left: parseHand(v.left), right: parseHand(v.right) }
}

/**
 * The pulse to start now for one hand, or null to leave the controller alone.
 *
 * Call once per XR frame; `clock` carries the pattern between calls.
 */
export function nextHapticPulse(
  hand: AxolHandHaptics,
  clock: HapticClock,
  now: number,
  lost = false
): HapticPulse | null {
  if (lost) {
    if (!clock.lost) {
      // Start the double buzz at once, whatever was playing.
      clock.lost = true
      clock.second = false
      clock.nextAt = 0
    }
    if (now < clock.nextAt) return null
    clock.nextAt = now + (clock.second ? LOST_REPEAT_MS - LOST_PAIR_MS : LOST_PAIR_MS)
    clock.second = !clock.second
    return { intensity: LOST_INTENSITY, duration: LOST_PULSE_MS }
  }
  if (clock.lost) {
    // Tracking is back: let the server's levels play at once.
    clock.lost = false
    clock.nextAt = 0
  }
  if (hand.force > 0) {
    if (now < clock.nextAt) return null
    clock.nextAt = now + THROB_SLOW_MS + (THROB_FAST_MS - THROB_SLOW_MS) * hand.force
    return {
      intensity: THROB_MIN + (1 - THROB_MIN) * hand.force,
      duration: THROB_LONG_MS + (THROB_SHORT_MS - THROB_LONG_MS) * hand.force,
    }
  }
  if (hand.near > 0) {
    if (now < clock.nextAt) return null
    clock.nextAt = now + TICK_SLOW_MS + (TICK_FAST_MS - TICK_SLOW_MS) * hand.near
    return { intensity: TICK_MIN + (TICK_MAX - TICK_MIN) * hand.near, duration: TICK_MS }
  }
  // Silent: the next approach ticks at once.
  clock.nextAt = 0
  return null
}

/**
 * Per-hand tracking-loss state: when the current loss began, and the last time
 * teleop was seen engaged during it (both `performance.now()` ms).
 */
export type TrackingLoss = { since: number | null; engagedAt: number | null }

/**
 * Whether to play the tracking-lost buzz for one hand this frame.
 *
 * Buzzes once the controller has been out of view for `LOST_ONSET_MS` while
 * its arm is engaged, and for up to `LOST_LATCH_MS` after the arm disengages
 * during the loss. A controller lost while its arm is frozen stays quiet, so
 * resting the controllers out of view between episodes doesn't buzz. Call
 * once per XR frame; `loss` carries the state between calls.
 */
export function stepTrackingLoss(
  loss: TrackingLoss,
  tracked: boolean,
  engaged: boolean,
  now: number
): boolean {
  if (tracked) {
    loss.since = null
    loss.engagedAt = null
    return false
  }
  if (loss.since === null) loss.since = now
  if (engaged) loss.engagedAt = now
  if (loss.engagedAt === null) return false
  return now - loss.since >= LOST_ONSET_MS && now - loss.engagedAt <= LOST_LATCH_MS
}

// WebXR controllers expose `hapticActuators[].pulse` (Quest Browser); the
// standard Gamepad `vibrationActuator` is the fallback. Neither `pulse` nor
// `hapticActuators` is in TypeScript's DOM types.
type PulseActuator = { pulse?: (intensity: number, duration: number) => unknown }
type HapticGamepad = Gamepad & { hapticActuators?: readonly PulseActuator[] }

/** Play `pulse` on a controller's gamepad. Returns false when it has no actuator. */
export function playHapticPulse(gamepad: Gamepad | null | undefined, pulse: HapticPulse): boolean {
  if (!gamepad) return false
  const actuator = (gamepad as HapticGamepad).hapticActuators?.[0]
  if (typeof actuator?.pulse === "function") {
    void Promise.resolve(actuator.pulse(pulse.intensity, pulse.duration)).catch(() => {})
    return true
  }
  const vibration = gamepad.vibrationActuator
  if (vibration && typeof vibration.playEffect === "function") {
    void vibration
      .playEffect("dual-rumble", {
        duration: pulse.duration,
        strongMagnitude: pulse.intensity,
        weakMagnitude: pulse.intensity,
      })
      .catch(() => {})
    return true
  }
  return false
}
