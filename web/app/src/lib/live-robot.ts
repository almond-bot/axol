/**
 * Joint values for the headset's live robot model (see
 * `components/live-robot.tsx`), from the teleop server's `joints` push.
 * Kept free of three.js so it tests without a renderer.
 */

/** Height (m) of the robot model at its default size, floor to top. */
export const LIVE_ROBOT_HEIGHT = 0.45

// Joints the model reads straight from the push (radians), per arm.
const ARM_JOINTS = ["s1_0", "s2_0", "s3_0", "e1_0", "e2_0", "w1_0", "w2_0"]

/** The parts of a joint push the model reads. */
export interface LiveRobotSample {
  q: Record<string, number>
  l_grip: number
  r_grip: number
  /** URDF joint values for the grippers' openings, from the server: the
   *  fingers, or the parcel gripper's plate. Empty from an older server. */
  grip_joints?: Record<string, number>
  lift: number | null
  /** The motorized head's angles in radians, null without one. */
  head?: { pan: number; tilt: number } | null
}

/** The finite numbers in a pushed name-to-value map (empty if it isn't one). */
export function gripJointValues(raw: unknown): Record<string, number> {
  const out: Record<string, number> = {}
  if (!raw || typeof raw !== "object") return out
  for (const [name, value] of Object.entries(raw)) {
    if (typeof value === "number" && Number.isFinite(value)) out[name] = value
  }
  return out
}

/** The joints a loaded URDF has, with their travel. */
export interface LiveRobotJoints {
  joints: Record<string, { limit?: { upper?: number | string } } | undefined>
}

/**
 * Target URDF joint values for a joint push.
 *
 * Arms come through as is. The grippers take the server's `grip_joints`
 * (fingers or the parcel gripper's plate, each at its real opening). From an
 * older server without them, each gripper's 0 (closed) – 1 (open) drives
 * its first finger joint from 0 to its upper limit. Jelly's lift height (1 = fully raised, null without a lift) drives
 * the `lift` joint, which counts down from fully raised (`lift_2` mimics it).
 * Joints the model doesn't have are skipped.
 */
export function liveRobotTargets(
  sample: LiveRobotSample,
  robot: LiveRobotJoints
): Record<string, number> {
  const out: Record<string, number> = {}
  const gripJoints = Object.entries(sample.grip_joints ?? {})
  for (const [name, value] of gripJoints) {
    if (robot.joints[name] && Number.isFinite(value)) out[name] = value
  }
  for (const side of ["left", "right"] as const) {
    for (const suffix of ARM_JOINTS) {
      const name = `${side}_${suffix}`
      const value = sample.q[name]
      if (robot.joints[name] && Number.isFinite(value)) out[name] = value
    }
    if (gripJoints.length) continue
    const finger = robot.joints[`${side}_finger_1_joint`]
    const grip = side === "left" ? sample.l_grip : sample.r_grip
    const travel = Number(finger?.limit?.upper ?? 0)
    if (finger && Number.isFinite(grip) && travel > 0) {
      out[`${side}_finger_1_joint`] = Math.max(0, Math.min(1, grip)) * travel
    }
  }
  const lift = robot.joints.lift
  const travel = Number(lift?.limit?.upper ?? 0)
  if (lift && travel > 0) {
    const raised = sample.lift == null ? 1 : Math.max(0, Math.min(1, sample.lift))
    out.lift = (1 - raised) * travel
  }
  if (sample.head) {
    const { pan, tilt } = sample.head
    if (robot.joints.head_pan_0 && Number.isFinite(pan)) out.head_pan_0 = pan
    if (robot.joints.head_tilt_0 && Number.isFinite(tilt)) out.head_tilt_0 = tilt
  }
  return out
}
