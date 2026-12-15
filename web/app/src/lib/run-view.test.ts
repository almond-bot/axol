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
      motorsOn: true,
      canSwitchMotors: true,
    })
  })

  it("names a simulated run a developer started on the host", () => {
    expect(view({ session: session({ args: { sim: true } }) })).toMatchObject({
      label: "Sim ready",
      // The switch stops it like any other run.
      motorsOn: true,
      canSwitchMotors: true,
    })
  })

  it("is starting until the IK solver is ready", () => {
    expect(view({ session: session({ status: "starting" }) }).label).toBe("Starting")
    expect(view({ session: session(), solverReady: false })).toMatchObject({
      tone: "busy",
      label: "Starting",
      // The switch is on, and turning it off stops the start.
      motorsOn: true,
      canSwitchMotors: true,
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
  })

  it("has the switch off and held while Teleop stops", () => {
    expect(view({ session: session({ status: "stopping" }) })).toMatchObject({
      label: "Stopping",
      motorsOn: false,
      canSwitchMotors: false,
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
      motorsOn: false,
      // Turning Motors on tries again, and says why it can't.
      canSwitchMotors: true,
    })
    expect(view({ keepReady: keeper({ state: "connecting" }) })).toMatchObject({
      tone: "busy",
      label: "Connecting",
      detail: "Connecting to the robot.",
      motorsOn: false,
    })
  })

  it("has the motors off until the operator turns them on", () => {
    // Connected by the service, on a hand-run host, and on a host that says nothing.
    const cases = [
      { keepReady: keeper(), label: "Connected" },
      { keepReady: keeper({ state: "off", enabled: false }), label: "Stopped" },
      { keepReady: null, label: "Stopped" },
    ]
    for (const { keepReady, label } of cases) {
      expect(view({ keepReady })).toMatchObject({
        tone: "idle",
        // The switch shows the motors are off. The label doesn't say it again.
        label,
        detail: "Turn on Motors to drive Axol.",
        motorsOn: false,
        canSwitchMotors: true,
      })
    }
  })

  it("shows why the last run ended", () => {
    const failed = view({ session: session({ status: "error", error: "motor power lost" }) })
    expect(failed.tone).toBe("bad")
    expect(failed.label).toBe("Stopped")
    expect(failed.detail).toBe("Teleop stopped with an error: motor power lost")
    expect(failed.canSwitchMotors).toBe(true)
  })

  it("turns off another command that has the motors", () => {
    const other = view({ session: session({ command: "gravity-comp" }) })
    expect(other).toMatchObject({
      tone: "warn",
      label: "In use",
      detail: "gravity-comp is running on the robot. Turn off Motors to stop it.",
      motorsOn: true,
      canSwitchMotors: true,
    })
  })

  it("says which calibration has the robot", () => {
    expect(view({ calibrating: "Calibrate cameras" })).toMatchObject({
      tone: "busy",
      label: "Calibrating",
      detail: "Calibrate cameras is running.",
      canSwitchMotors: false,
    })
    // While Teleop is still stopping for it, the page shows that.
    expect(
      view({ calibrating: "Calibrate cameras", session: session({ status: "stopping" }) }).label
    ).toBe("Stopping")
  })

  it("is locked until the motors read off, and offline without the host", () => {
    expect(view({ lockout: true })).toMatchObject({
      tone: "bad",
      label: "Locked",
      canSwitchMotors: false,
    })
    expect(view({ online: false, session: session() })).toMatchObject({
      tone: "bad",
      label: "Offline",
      motorsOn: false,
      canSwitchMotors: false,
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
