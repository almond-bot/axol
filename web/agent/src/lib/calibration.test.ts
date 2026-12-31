import { describe, expect, it } from "vitest"

import {
  armOptions,
  calibrationTools,
  channelArgs,
  hiddenChannelKeys,
  runOutcome,
} from "./calibration"
import type { CommandSpec, RobotStatus, SchemaField, SessionInfo } from "./supervisor"

const field = (key: string): SchemaField => ({
  kind: "field",
  key,
  type: "text",
  label: key,
  default: null,
  required: false,
  help: null,
})

const spec = (id: string, keys: string[] = []): CommandSpec => ({
  id,
  cli: id,
  label: id,
  description: "",
  category: "Calibrate",
  simCapable: false,
  requiresHardware: true,
  available: true,
  error: null,
  schema: keys.map(field),
  required: [],
})

const robot = (left: string | null, right: string | null): RobotStatus => ({
  state: "connected",
  connected: true,
  error: null,
  lastPing: 1,
  motors: [],
  motorCount: 0,
  reachableCount: 0,
  profile: "axol",
  channels: { left, right },
})

const ended = (patch: Partial<SessionInfo>): SessionInfo => ({
  id: "r1",
  command: "tune.factory",
  args: {},
  status: "exited",
  exitCode: 0,
  error: null,
  startedAt: 0,
  pid: 1,
  ...patch,
})

describe("calibrationTools", () => {
  const commands = [
    // Offered by the host, and left to the terminal.
    spec("calibration.push"),
    spec("calibration.pull"),
    spec("tune.friction"),
    spec("tune.gravity"),
    spec("lift.home"),
    spec("teleop"),
    spec("calibration.cameras"),
    spec("tune.factory"),
  ]

  it("lists the host's calibrations in the page's order, and nothing else", () => {
    expect(calibrationTools(commands, { onJelly: true }).map((e) => e.spec.id)).toEqual([
      "tune.factory",
      "calibration.cameras",
      "lift.home",
    ])
  })

  it("lists the lidar only when the host offers it", () => {
    const withLidar = [...commands, spec("tune.gravity-refit"), spec("calibration.lidar")]
    expect(calibrationTools(withLidar, { onJelly: true }).map((e) => e.spec.id)).toEqual([
      "tune.factory",
      "calibration.cameras",
      "calibration.lidar",
      "lift.home",
      "tune.gravity-refit",
    ])
  })

  it("lists the recalculation after the camera calibration", () => {
    const withAgain = [spec("calibration.cameras-recalculate"), ...commands]
    expect(calibrationTools(withAgain, { onJelly: false }).map((e) => e.spec.id)).toEqual([
      "tune.factory",
      "calibration.cameras",
      "calibration.cameras-recalculate",
    ])
  })

  it("leaves the lift out without Jelly", () => {
    expect(calibrationTools(commands, { onJelly: false }).map((e) => e.spec.id)).toEqual([
      "tune.factory",
      "calibration.cameras",
    ])
  })
})

describe("channelArgs", () => {
  const twoArm = spec("tune.factory", ["left_channel", "right_channel", "no_left", "no_right"])

  it("adds nothing on the hub's own interfaces", () => {
    expect(channelArgs(twoArm, robot("can_alm_axol_l", "can_alm_axol_r"), {})).toEqual({})
    expect(channelArgs(twoArm, null, {})).toEqual({})
  })

  it("names another interface, and skips an arm that has none", () => {
    expect(channelArgs(twoArm, robot("can0", null), {})).toEqual({
      left_channel: "can0",
      no_right: true,
    })
  })

  it("gives a one-arm run the picked arm's interface", () => {
    const oneArm = spec("motor.set-zero-pos", ["arm", "channel", "target"])
    expect(channelArgs(oneArm, robot("can_alm_axol_l", "can7"), { arm: "right" })).toEqual({
      target: "axol",
      channel: "can7",
    })
    expect(channelArgs(oneArm, robot("can_alm_axol_l", "can7"), { arm: "left" })).toEqual({
      target: "axol",
    })
  })
})

describe("dialog set-up", () => {
  it("hides the fields the page fills in", () => {
    expect(hiddenChannelKeys(robot("a", "b"))).toEqual([
      "left_channel",
      "right_channel",
      "channel",
      "target",
    ])
    expect(hiddenChannelKeys(robot("a", null))).toContain("no_right")
  })

  it("offers the arms the robot has", () => {
    expect(armOptions(robot("a", null))).toEqual([{ value: "left", label: "Left arm" }])
    expect(armOptions(null).map((o) => o.value)).toEqual(["left", "right"])
  })
})

describe("runOutcome", () => {
  it("reads how a run ended", () => {
    expect(runOutcome(ended({ status: "running", exitCode: null }), false)).toBeNull()
    expect(runOutcome(ended({}), false)).toBe("finished")
    expect(runOutcome(ended({ exitCode: 1 }), false)).toBe("failed")
    expect(runOutcome(ended({ exitCode: 1 }), true)).toBe("stopped")
    expect(runOutcome(ended({ exitCode: 130 }), false)).toBe("stopped")
    expect(runOutcome(ended({ status: "error", exitCode: null }), false)).toBe("failed")
  })
})
