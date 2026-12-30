import { describe, expect, it } from "vitest"
import { gripJointValues, liveRobotTargets, type LiveRobotJoints } from "./live-robot"

const jelly: LiveRobotJoints = {
  joints: {
    left_s1_0: {},
    left_w2_0: {},
    right_e1_0: {},
    left_finger_1_joint: { limit: { upper: 0.0588 } },
    right_finger_1_joint: { limit: { upper: "0.0588" } },
    lift: { limit: { upper: 0.3335 } },
  },
}

const sample = { q: {}, l_grip: 1, r_grip: 1, lift: null }

describe("liveRobotTargets", () => {
  it("passes the arm joints the model has", () => {
    const out = liveRobotTargets(
      { ...sample, q: { left_s1_0: 0.3, right_e1_0: -1.2, left_e2_0: 0.5 } },
      jelly
    )
    expect(out.left_s1_0).toBe(0.3)
    expect(out.right_e1_0).toBe(-1.2)
    expect(out).not.toHaveProperty("left_e2_0")
  })

  it("opens the fingers across their travel", () => {
    const out = liveRobotTargets({ ...sample, l_grip: 0.5, r_grip: 2 }, jelly)
    expect(out.left_finger_1_joint).toBeCloseTo(0.0294)
    expect(out.right_finger_1_joint).toBeCloseTo(0.0588)
  })

  it("lowers the lift from fully raised", () => {
    expect(liveRobotTargets({ ...sample, lift: 1 }, jelly).lift).toBe(0)
    expect(liveRobotTargets({ ...sample, lift: 0.25 }, jelly).lift).toBeCloseTo(0.250125)
    expect(liveRobotTargets({ ...sample, lift: null }, jelly).lift).toBe(0)
  })

  it("turns the motorized head on a model that has one", () => {
    const head = { pan: 0.4, tilt: -0.2 }
    const robot = { joints: { head_pan_0: {}, head_tilt_0: {} } }
    expect(liveRobotTargets({ ...sample, head }, robot)).toEqual({
      head_pan_0: 0.4,
      head_tilt_0: -0.2,
    })
    expect(liveRobotTargets({ ...sample, head }, jelly)).not.toHaveProperty("head_pan_0")
    expect(liveRobotTargets({ ...sample, head: null }, robot)).toEqual({})
  })

  it("skips the fingers and lift on a model without them", () => {
    const out = liveRobotTargets({ ...sample, lift: 0.5 }, { joints: { left_s1_0: {} } })
    expect(out).toEqual({})
  })
})

describe("liveRobotTargets grippers", () => {
  const parcel = {
    joints: { left_plate_joint: {}, right_plate_joint: {}, left_s1_0: {} },
  }
  const sample = { q: {}, l_grip: 1, r_grip: 0, lift: null }

  it("takes the server's gripper joints, the parcel plate included", () => {
    const out = liveRobotTargets(
      { ...sample, grip_joints: { left_plate_joint: -3.14159, right_plate_joint: 0, other: 1 } },
      parcel
    )
    expect(out).toEqual({ left_plate_joint: -3.14159, right_plate_joint: 0 })
  })

  it("leaves the plate alone without them (an older server)", () => {
    expect(liveRobotTargets(sample, parcel)).toEqual({})
  })

  it("keeps only finite numbers from a push", () => {
    expect(gripJointValues({ a: 1, b: "2", c: Number.NaN })).toEqual({ a: 1 })
    expect(gripJointValues(null)).toEqual({})
  })
})
