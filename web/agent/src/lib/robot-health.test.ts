import { describe, expect, it } from "vitest"

import {
  angleText,
  armRows,
  healthSummary,
  jointLabel,
  motorProblem,
  motorTone,
  supplyVoltage,
} from "./robot-health"
import type { JellyStatus, MotorHealth, RobotStatus } from "./supervisor"

const motor = (patch: Partial<MotorHealth> = {}): MotorHealth => ({
  arm: "left",
  joint: "ELBOW",
  reachable: true,
  status: "OK",
  temperature: 40,
  voltage: 24,
  ...patch,
})

const robot = (motors: MotorHealth[], patch: Partial<RobotStatus> = {}): RobotStatus => ({
  state: "connected",
  connected: true,
  error: null,
  lastPing: 1,
  motors,
  motorCount: motors.length,
  reachableCount: motors.filter((m) => m.reachable).length,
  ...patch,
})

const link = { connected: true, error: null, lastPing: 1, channel: "can0" }

function jelly(patch: Partial<JellyStatus> = {}): JellyStatus {
  return {
    wheels: { ...link, state: "connected", motors: [], motorCount: 0, reachableCount: 0 },
    lift: { ...link, state: "connected", reachable: true, status: null },
    ...patch,
  }
}

describe("motorTone", () => {
  it("reads a motor from its ping, its status and its temperature", () => {
    expect(motorTone(motor())).toBe("ok")
    expect(motorTone(motor({ status: "DISABLED" }))).toBe("ok")
    expect(motorTone(motor({ temperature: 62 }))).toBe("warn")
    expect(motorTone(motor({ temperature: 80 }))).toBe("bad")
    expect(motorTone(motor({ status: "OVER_TEMPERATURE" }))).toBe("bad")
    expect(motorTone(motor({ reachable: false }))).toBe("bad")
  })

  it("trusts the status and temperature while a run owns the bus", () => {
    expect(motorTone(motor({ reachable: null }))).toBe("ok")
    expect(motorTone(motor({ reachable: null, status: "MOTOR_STALL" }))).toBe("bad")
    expect(motorTone({ reachable: null, status: null, temperature: null })).toBe("unknown")
  })
})

describe("motorProblem", () => {
  it("says what is wrong in words", () => {
    expect(motorProblem(motor())).toBeNull()
    expect(motorProblem(motor({ reachable: false }))).toBe("Motor not responding")
    expect(motorProblem(motor({ status: "ENCODER_ERROR" }))).toBe("Encoder fault")
    expect(motorProblem(motor({ temperature: 61.4 }))).toBe("Warm (61 °C)")
    expect(motorProblem(motor({ temperature: 78 }))).toBe("Hot (78 °C)")
  })
})

describe("healthSummary", () => {
  it("is fine with every motor fine, and reports the hottest", () => {
    const summary = healthSummary(
      robot([motor({ temperature: 38 }), motor({ arm: "right", temperature: 44 })])
    )
    expect(summary).toEqual({ tone: "ok", label: "Motors OK", hottest: 44, problems: [] })
  })

  it("names each faulted motor", () => {
    const summary = healthSummary(
      robot([
        motor({ joint: "SHOULDER_1", status: "OVER_TEMPERATURE", temperature: 82 }),
        motor({ arm: "right", joint: "WRIST_2", reachable: false }),
        motor({ arm: "right" }),
      ])
    )
    expect(summary.tone).toBe("bad")
    expect(summary.label).toBe("2 faults")
    expect(summary.problems).toEqual([
      "Left shoulder 1: Motor too hot",
      "Right wrist 2: Motor not responding",
    ])
  })

  it("reads a powered-off robot as one problem", () => {
    const summary = healthSummary(
      robot([motor({ reachable: false }), motor({ arm: "right", reachable: false })])
    )
    expect(summary.label).toBe("1 fault")
    expect(summary.problems).toEqual(["Axol isn't answering. Turn on its power."])
  })

  it("warns about a warm motor without calling it a fault", () => {
    const summary = healthSummary(robot([motor({ temperature: 65 })]))
    expect(summary.tone).toBe("warn")
    expect(summary.label).toBe("Motors warm")
    expect(summary.problems).toEqual(["Left elbow: Warm (65 °C)"])
  })

  it("has nothing to say before the arms connect", () => {
    expect(healthSummary(null).label).toBe("No motor data")
    expect(healthSummary(robot([], { state: "disconnected", connected: false })).tone).toBe(
      "unknown"
    )
  })

  it("puts a failed connection in the operator's words", () => {
    const summary = healthSummary(
      robot([], { state: "error", connected: false, error: "Error: timed out waiting for motors" })
    )
    expect(summary.tone).toBe("bad")
    expect(summary.problems).toEqual(["Axol isn't answering. Turn on its power."])
  })

  it("counts Jelly's wheels and lift", () => {
    const wheel = { name: "front_left", id: 1, reachable: true, status: "OK", voltage: 24 }
    const summary = healthSummary(
      robot([motor()]),
      jelly({
        wheels: {
          ...link,
          state: "connected",
          motors: [
            { ...wheel, temperature: 51 },
            { ...wheel, name: "back_right", id: 4, reachable: false, temperature: null },
          ],
          motorCount: 2,
          reachableCount: 1,
        },
        lift: {
          ...link,
          state: "connected",
          reachable: true,
          status: {
            homed: true,
            heightPercent: 20,
            moving: false,
            homing: false,
            stallFault: true,
            atLower: false,
            atUpper: false,
            driversEnabled: true,
            vmPresent: true,
            driverFaultMask: 0,
          },
        },
      })
    )
    expect(summary.hottest).toBe(51)
    expect(summary.problems).toEqual([
      "back right wheel: Motor not responding",
      "Lift: Lift stalled",
    ])
    expect(summary.label).toBe("2 faults")
  })

  it("ignores wheels nobody is reading", () => {
    const summary = healthSummary(
      robot([motor()]),
      jelly({
        wheels: {
          ...link,
          state: "busy",
          motors: [
            {
              name: "front_left",
              id: 1,
              reachable: null,
              status: null,
              temperature: null,
              voltage: null,
            },
          ],
          motorCount: 1,
          reachableCount: 0,
        },
      })
    )
    expect(summary.tone).toBe("ok")
  })
})

describe("healthSummary fault count", () => {
  it("doesn't count a warm motor as a fault", () => {
    const summary = healthSummary(
      robot([
        motor({ joint: "ELBOW", reachable: false, status: null, temperature: null }),
        motor({ arm: "right", joint: "ELBOW", temperature: 62 }),
      ])
    )
    expect(summary.label).toBe("1 fault")
    // Both are still listed, so the operator sees the warm motor too.
    expect(summary.problems).toHaveLength(2)
  })
})

describe("armRows", () => {
  it("puts the same joint of each arm on one row, in joint order", () => {
    const rows = armRows(
      robot([
        motor({ arm: "right", joint: "SHOULDER_1" }),
        motor({ joint: "SHOULDER_1", temperature: 31 }),
        motor({ joint: "WRIST_1" }),
      ])
    )
    expect(rows.map((row) => row.joint)).toEqual(["SHOULDER_1", "WRIST_1"])
    expect(rows[0].left?.temperature).toBe(31)
    expect(rows[0].right?.arm).toBe("right")
    // A one-arm robot leaves the other side empty.
    expect(rows[1].right).toBeNull()
    expect(armRows(null)).toEqual([])
    expect(jointLabel("SHOULDER_1")).toBe("Shoulder 1")
  })
})

describe("angleText", () => {
  it("shows a joint angle in whole degrees", () => {
    expect(angleText(Math.PI / 2)).toBe("90°")
    expect(angleText(-0.349)).toBe("-20°")
    expect(angleText(-0.001)).toBe("0°")
    expect(angleText(null)).toBe("–")
    expect(angleText(undefined)).toBe("–")
  })
})

describe("supplyVoltage", () => {
  it("is the middle reading, so a gripper that reads 0 V doesn't count", () => {
    const volts = [26.6, 26.3, 0, 26.4].map((voltage) => motor({ voltage }))
    expect(supplyVoltage(volts)).toBe(26.4)
    expect(supplyVoltage([motor({ voltage: null }), null])).toBeNull()
  })
})
