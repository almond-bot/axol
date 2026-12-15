import { describe, expect, it } from "vitest"

import { runView, teleopSession } from "./run-view"
import type { KeepReadyStatus, SessionInfo } from "./supervisor"

const session = (patch: Partial<SessionInfo> = {}): SessionInfo => ({
  id: "s1",
  command: "teleop",
  args: {},
  status: "running",
  exitCode: null,
  error: null,
  startedAt: 0,
  pid: null,
  ...patch,
})

const keeper = (patch: Partial<KeepReadyStatus> = {}): KeepReadyStatus => ({
  enabled: true,
  paused: false,
  state: "ready",
  message: null,
  ...patch,
})

const view = (patch: Partial<Parameters<typeof runView>[0]> = {}) =>
  runView({
    online: true,
    session: null,
    solverReady: true,
    keepReady: null,
    lockout: false,
    ...patch,
  })

describe("runView", () => {
  it("is ready once Teleop runs and its IK solver has started", () => {
    expect(view({ session: session() })).toMatchObject({
      tone: "ready",
      label: "Ready",
      detail: null,
      canStop: true,
      canStart: false,
    })
    expect(view({ session: session({ args: { sim: true } }) }).label).toBe("Sim ready")
  })

  it("is starting until the IK solver is ready", () => {
    expect(view({ session: session({ status: "starting" }) }).label).toBe("Starting")
    expect(view({ session: session(), solverReady: false })).toMatchObject({
      tone: "busy",
      label: "Starting",
      canStop: true,
    })
    const step = (current: number, args = {}) =>
      view({
        session: session({
          args,
          progress: {
            steps: ["headset", "arms", "ik"],
            current,
            stepStartedAt: 0,
            ready: false,
          },
        }),
        solverReady: false,
      }).detail
    expect(step(0)).toBe("Teleop is starting.")
    expect(step(1)).toBe("Connecting to Axol.")
    expect(step(1, { sim: true })).toBe("Starting the simulator.")
    expect(step(2)).toBe("Starting the IK solver. This can take a minute.")
    expect(view({ session: session({ status: "stopping" }) })).toMatchObject({
      label: "Stopping",
      canStop: false,
    })
  })

  it("says what the robot computer is waiting for", () => {
    const waiting = view({
      keepReady: keeper({ state: "waiting", message: "Axol isn't answering. Turn on its power." }),
    })
    expect(waiting).toMatchObject({
      tone: "warn",
      label: "Waiting",
      detail: "Axol isn't answering. Turn on its power.",
      canStart: true,
    })
    expect(view({ keepReady: keeper({ state: "starting" }) })).toMatchObject({
      tone: "busy",
      label: "Starting",
      canStart: false,
    })
  })

  it("waits for Start after a stop, and on a host that leaves starting to the page", () => {
    for (const keepReady of [
      keeper({ state: "paused", paused: true }),
      keeper({ state: "off", enabled: false }),
      null,
    ]) {
      expect(view({ keepReady })).toMatchObject({
        tone: "idle",
        label: "Stopped",
        detail: "Press Start to drive Axol.",
        canStart: true,
        canStop: false,
      })
    }
  })

  it("shows why the last run ended", () => {
    const failed = view({ session: session({ status: "error", error: "motor power lost" }) })
    expect(failed.tone).toBe("bad")
    expect(failed.detail).toBe("Teleop stopped with an error: motor power lost")
    expect(failed.canStart).toBe(true)
  })

  it("offers to stop another command that holds the robot", () => {
    const other = view({ session: session({ command: "gravity-comp" }) })
    expect(other).toMatchObject({ tone: "warn", label: "In use", canStop: true, canStart: false })
    expect(other.detail).toContain("gravity-comp is running")
  })

  it("says which calibration has the robot", () => {
    expect(view({ calibrating: "Calibrate cameras" })).toMatchObject({
      tone: "busy",
      label: "Calibrating",
      detail: "Calibrate cameras is running. Teleop starts again when it ends.",
      canStart: false,
      canStop: false,
    })
    // While Teleop is still stopping for it, the page shows that.
    expect(
      view({ calibrating: "Calibrate cameras", session: session({ status: "stopping" }) }).label
    ).toBe("Stopping")
  })

  it("is locked until the motors read off, and offline without the host", () => {
    expect(view({ lockout: true })).toMatchObject({ tone: "bad", label: "Locked", canStart: false })
    expect(view({ online: false, session: session() })).toMatchObject({
      tone: "bad",
      label: "Offline",
      canStop: false,
    })
  })
})

describe("teleopSession", () => {
  it("is the live Teleop run only", () => {
    expect(teleopSession(session())?.id).toBe("s1")
    expect(teleopSession(session({ status: "exited" }))).toBeNull()
    expect(teleopSession(session({ command: "gravity-comp" }))).toBeNull()
    expect(teleopSession(null)).toBeNull()
  })
})
