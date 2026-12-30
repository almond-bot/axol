import { describe, expect, it } from "vitest"

import { idleTeleop, motorsHint, startFreesIdleTeleop, teleopMotors } from "./keep-ready"
import type { MotorsState, OpStatus, SessionInfo } from "./supervisor"

const motors = (over: Partial<MotorsState> = {}): MotorsState => ({
  on: false,
  changing: null,
  error: null,
  switchable: true,
  ...over,
})

const op = (command: string, over: Partial<OpStatus> = {}): OpStatus => ({
  running: true,
  session: { id: "s1", command, status: "running" } as unknown as SessionInfo,
  policy: null,
  keepReady: { enabled: true, state: "ready", message: null },
  motors: motors(),
  ...over,
})

describe("teleopMotors", () => {
  it("shows the switch only for a running Teleop on a host that reports it", () => {
    expect(teleopMotors(op("teleop"))).toEqual(motors())
    // An older host sends no motors field: no switch.
    expect(teleopMotors(op("teleop", { motors: undefined, keepReady: undefined }))).toBeNull()
    expect(teleopMotors(op("teleop", { motors: null }))).toBeNull()
    // The simulator's motors are always on.
    expect(teleopMotors(op("teleop", { motors: motors({ switchable: false }) }))).toBeNull()
    expect(teleopMotors(op("collect-data"))).toBeNull()
    expect(teleopMotors(op("teleop", { running: false }))).toBeNull()
    expect(teleopMotors(null)).toBeNull()
  })
})

describe("idleTeleop", () => {
  it("is a Teleop whose arm motors are off and not switching", () => {
    expect(idleTeleop(op("teleop"))).toBe(true)
    expect(idleTeleop(op("teleop", { motors: motors({ on: true }) }))).toBe(false)
    expect(idleTeleop(op("teleop", { motors: motors({ changing: "on" }) }))).toBe(false)
    expect(idleTeleop(op("teleop", { motors: undefined }))).toBe(false)
    expect(idleTeleop(op("collect-data"))).toBe(false)
  })
})

describe("startFreesIdleTeleop", () => {
  it("skips the camera check only when the start stops an idle Teleop", () => {
    expect(startFreesIdleTeleop(op("teleop"), "collect-data")).toBe(true)
    expect(startFreesIdleTeleop(op("teleop"), "sensors")).toBe(true)
    // Starting Teleop itself answers with the running session.
    expect(startFreesIdleTeleop(op("teleop"), "teleop")).toBe(false)
    // A Teleop that moves the arms is never stopped for another start.
    expect(
      startFreesIdleTeleop(op("teleop", { motors: motors({ on: true }) }), "collect-data")
    ).toBe(false)
    expect(
      startFreesIdleTeleop({ running: false, session: null, policy: null }, "collect-data")
    ).toBe(false)
  })
})

describe("motorsHint", () => {
  it("says what the switch is doing", () => {
    expect(motorsHint(motors())).toBe("The arm motors are off. Turn on Motors to move the arms.")
    expect(motorsHint(motors({ on: true }))).toBeNull()
    expect(motorsHint(motors({ changing: "on" }))).toBe(
      "Turning on the motors. The arms move to rest."
    )
    expect(motorsHint(motors({ on: true, changing: "off" }))).toBe(
      "The arms move to rest, then the motors turn off."
    )
  })
})
