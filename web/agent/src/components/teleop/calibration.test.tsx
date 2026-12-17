// @vitest-environment jsdom
import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { CalibrationUse, CommandSpec, SessionInfo } from "@/lib/supervisor"

const api = vi.hoisted(() => ({
  calls: [] as string[],
  startFails: 0,
  sessions: [] as unknown[],
  lines: [] as string[],
  status: null as unknown,
}))

const command = (id: string, label: string): CommandSpec => ({
  id,
  cli: id,
  label,
  description: `${label} description.`,
  category: "Calibrate",
  simCapable: false,
  requiresHardware: true,
  available: true,
  error: null,
  schema: [],
  required: [],
})

const run = (patch: Partial<SessionInfo> = {}): SessionInfo => ({
  id: "run1",
  command: "calibration.cameras",
  args: {},
  status: "running",
  exitCode: null,
  error: null,
  startedAt: 0,
  pid: 7,
  ...patch,
})

vi.mock("@/lib/supervisor", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/supervisor")>()),
  fetchCommands: async () => [
    command("calibration.cameras", "Calibrate cameras"),
    command("tune.factory", "Factory calibration (all joints)"),
    command("lift.home", "Home the lift"),
    command("teleop", "Teleop"),
  ],
  fetchSessions: async () => api.sessions,
  startCalibrationRun: async (id: string, args: unknown) => {
    if (api.startFails > 0) {
      api.startFails -= 1
      api.calls.push("start-refused")
      throw new Error("The arms are still in use.")
    }
    api.calls.push(`start:${id}:${JSON.stringify(args)}`)
    return run({ command: id })
  },
  stopSession: async (id: string) => {
    api.calls.push(`stop:${id}`)
    return run({ status: "stopping" })
  },
  sendSessionInput: async (id: string) => {
    api.calls.push(`input:${id}`)
    return { ok: true }
  },
  useSessionLogs: (id: string | null) =>
    id ? { lines: api.lines, status: api.status } : { lines: [], status: null },
}))

import { CalibrationTab, useCalibration } from "./calibration"

let container: HTMLDivElement
let root: Root
let teleopOnRobot = true
let cameraUse: CalibrationUse | null = null
const errors: string[] = []

function Harness() {
  const calibration = useCalibration({
    online: true,
    robot: null,
    onJelly: false,
    teleopOnRobot,
    disabled: false,
    stopTeleop: async () => {
      api.calls.push("stop-teleop")
    },
    startTeleop: async () => {
      api.calls.push("start-teleop")
    },
    onError: (message) => errors.push(message),
  })
  return (
    <>
      <div data-testid="running">{calibration.running ?? "none"}</div>
      <CalibrationTab calibration={calibration} disabled={false} cameraUse={cameraUse} />
      {calibration.overlays}
    </>
  )
}

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  vi.useFakeTimers()
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  api.calls = []
  api.startFails = 0
  api.sessions = []
  api.lines = []
  api.status = null
  teleopOnRobot = true
  cameraUse = null
  errors.length = 0
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  vi.useRealTimers()
})

const settle = (ms = 0) => act(async () => vi.advanceTimersByTimeAsync(ms))
const render = async () => {
  await act(async () => root.render(<Harness />))
  await settle()
}
const button = (name: string) =>
  [...document.querySelectorAll("button")].find((b) => b.textContent?.trim().startsWith(name))
const click = async (name: string) => {
  await act(async () => button(name)!.click())
  await settle()
}
const running = () => container.querySelector('[data-testid="running"]')?.textContent

describe("calibration on the Teleop page", () => {
  it("lists the robot's calibrations, without the lift when there is no Jelly", async () => {
    await render()
    expect(button("Calibrate cameras")).toBeDefined()
    expect(button("Factory calibration (all joints)")).toBeDefined()
    expect(button("Home the lift")).toBeUndefined()
    expect(button("Teleop")).toBeUndefined()
  })

  it("stops Teleop, runs the calibration, and starts Teleop again when it ends", async () => {
    await render()
    await click("Calibrate cameras")
    expect(document.body.textContent).toContain(
      "Teleop stops and the arms go to rest before this starts. Teleop starts again when it ends."
    )
    await click("Run")
    expect(api.calls).toEqual(["stop-teleop", "start:calibration.cameras:{}"])
    expect(running()).toBe("Calibrate cameras")

    // A hands-on step waits for the operator.
    api.lines = ["Looking for the board", "[prompt] Lift both arms above the table."]
    api.status = run()
    await render()
    expect(document.body.textContent).toContain("Lift both arms above the table.")
    await click("Continue")
    expect(api.calls.at(-1)).toBe("input:run1")
    // Its button is gone until the next step asks.
    expect(button("Continue")).toBeUndefined()

    api.lines = [...api.lines, "Saved the calibration."]
    api.status = run({ status: "exited", exitCode: 0 })
    await render()
    await settle(900)
    expect(running()).toBe("none")
    expect(document.body.textContent).toContain("Finished")
    expect(api.calls.at(-1)).toBe("start-teleop")
    await click("Close")
    expect(document.body.textContent).not.toContain("Finished")
  })

  it("waits for the host to take the arms back after Teleop stops", async () => {
    api.startFails = 2
    await render()
    await click("Factory calibration (all joints)")
    await click("Run")
    await settle(3200)
    expect(api.calls).toEqual([
      "stop-teleop",
      "start-refused",
      "start-refused",
      "start:tune.factory:{}",
    ])
    expect(errors).toEqual([])
  })

  it("says why a calibration did not start, and brings Teleop back", async () => {
    api.startFails = 99
    await render()
    await click("Calibrate cameras")
    await click("Run")
    await settle(10_000)
    expect(errors).toEqual(["The arms are still in use."])
    expect(api.calls.at(-1)).toBe("start-teleop")
    expect(running()).toBe("none")
  })

  it("leaves Teleop stopped when it was not running on the robot", async () => {
    teleopOnRobot = false
    await render()
    await click("Calibrate cameras")
    expect(document.body.textContent).not.toContain("Teleop stops and the arms go to rest")
    await click("Run")
    api.status = run({ status: "exited", exitCode: 1 })
    await render()
    await settle(900)
    expect(document.body.textContent).toContain("Failed")
    expect(api.calls).not.toContain("start-teleop")
  })

  it("stops a run, and reads its end as stopped", async () => {
    await render()
    await click("Calibrate cameras")
    await click("Run")
    await click("Stop")
    expect(api.calls.at(-1)).toBe("stop:run1")
    api.status = run({ status: "exited", exitCode: 1 })
    await render()
    await settle(900)
    expect(document.body.textContent).toContain("Stopped")
  })

  it("says on the cameras' row whether Teleop uses the calibration", async () => {
    cameraUse = { in_use: true, message: "In use by Teleop." }
    await render()
    expect(button("Calibrate cameras")!.textContent).toContain("In use by Teleop.")
    expect(button("Factory calibration (all joints)")!.textContent).not.toContain("Teleop.")

    cameraUse = {
      in_use: false,
      message: "Not in use by Teleop: the cameras are not calibrated.",
      problems: [],
    }
    await render()
    expect(button("Calibrate cameras")!.textContent).toContain(
      "Not in use by Teleop: the cameras are not calibrated."
    )

    // Why a part is left out is on the line's tooltip.
    cameraUse = {
      in_use: true,
      message: "In use by Teleop, except the right wrist camera, which is too far from CAD.",
      problems: ["Right wrist camera: it is 31 mm and 0.2 degrees from CAD."],
    }
    await render()
    const line = [...button("Calibrate cameras")!.querySelectorAll("span")].find((el) =>
      el.textContent?.startsWith("In use by Teleop, except")
    )
    expect(line?.getAttribute("title")).toBe(
      "Right wrist camera: it is 31 mm and 0.2 degrees from CAD."
    )
  })

  it("shows a calibration another browser started", async () => {
    api.sessions = [run({ id: "run9", command: "tune.factory" })]
    await render()
    expect(running()).toBe("Factory calibration (all joints)")
    await click("Stop")
    expect(api.calls).toEqual(["stop:run9"])
  })
})
