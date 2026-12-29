/**
 * Where the head camera's screen sits in the headset.
 *
 * With a motorized head the screen turns around the operator with the camera,
 * so what the camera sees stays put while the picture moves over it. Angles
 * are radians: pan and yaw positive to the left, tilt and pitch positive up.
 */

export interface HeadAngles {
  pan: number
  tilt: number
}

/** Yaw and pitch of a point seen from the origin (-Z is ahead, Y is up). */
export function directionOf(x: number, y: number, z: number): { yaw: number; pitch: number } {
  return { yaw: Math.atan2(-x, -z), pitch: Math.atan2(y, Math.hypot(x, z)) }
}

/** `angle` brought into -pi to pi. */
export function wrapAngle(angle: number): number {
  return Math.atan2(Math.sin(angle), Math.cos(angle))
}

/** Seconds the screen takes to close most of the gap to a new head reading.
 * Readings arrive 20 times a second, so without this the screen would step. */
export const HEAD_SMOOTHING_S = 0.06

/** Move the shown angles toward the measured ones. No head means straight ahead. */
export function followHead(
  shown: HeadAngles,
  measured: HeadAngles | null | undefined,
  delta: number
): HeadAngles {
  const blend = 1 - Math.exp(-Math.max(0, delta) / HEAD_SMOOTHING_S)
  const to = measured ?? { pan: 0, tilt: 0 }
  return {
    pan: shown.pan + (to.pan - shown.pan) * blend,
    tilt: shown.tilt + (to.tilt - shown.tilt) * blend,
  }
}
