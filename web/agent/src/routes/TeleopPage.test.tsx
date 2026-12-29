// @vitest-environment jsdom
import { act, type ReactNode } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { OpStatus, SessionInfo, SettingsSnapshot } from "@/lib/supervisor"

const api = vi.hoisted(() => ({
  op: null as OpStatus | null,
  opFails: false,
  /** What servedByBackend() says: true until the page talks to another address. */
  served: true,
  calls: [] as string[],
  startArgs: [] as unknown[][],
  settings: null as SettingsSnapshot | null,
  infoFails: 0,
  /** What the host can do. */
  features: ["scene", "teleop-page"],
  /** A Stop asks what the arms do (they are away from rest). */
  needsChoice: true,
  /** The server base each status poll went to. */
  polled: [] as string[],
}))

const teleop = (patch: Partial<SessionInfo> = {}): SessionInfo => ({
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

vi.mock("@/lib/supervisor", async (importOriginal) => {
  const real = await importOriginal<typeof import("@/lib/supervisor")>()
  return {
    ...real,
    servedByBackend: () => api.served,
    fetchOpStatus: async () => {
      api.polled.push(real.apiUrl(""))
      if (api.opFails || !api.op) throw new Error("offline")
      return api.op
    },
    fetchInfo: async () => {
      if (api.infoFails > 0) {
        api.infoFails -= 1
        throw new Error("HTTP 502")
      }
      return {
        hostname: "axol",
        lanIp: "10.0.0.5",
        viewerPort: 8002,
        vrPort: 8000,
        version: "0.2.55",
        commit: "abc",
        features: api.features,
      }
    },
    fetchRobotStatus: async () => ({
      state: "busy",
      connected: true,
      error: null,
      lastPing: 1,
      motors: [
        {
          arm: "left",
          joint: "ELBOW",
          reachable: null,
          status: "OK",
          temperature: 41,
          voltage: 24,
        },
      ],
      motorCount: 1,
      reachableCount: 0,
    }),
    fetchJellyStatus: async () => {
      throw new Error("HTTP 404")
    },
    fetchBatteryStatus: async () => {
      throw new Error("HTTP 404")
    },
    fetchSafetyStatus: async () => {
      throw new Error("HTTP 404")
    },
    fetchSettings: async () => api.settings,
    fetchUpdateStatus: async () => ({
      enabled: true,
      channel: "release",
      version: "0.2.55",
      remoteVersion: "0.2.56",
      updateAvailable: true,
      idle: true,
      state: "idle",
      phase: null,
      error: null,
    }),
    startOperation: async (...args: unknown[]) => {
      api.calls.push(`start:${String(args[0])}`)
      api.startArgs.push(args)
      const started = teleop({ id: "s2", command: String(args[0]), status: "starting" })
      api.op = { running: true, session: started, policy: null }
      return started
    },
    stopOperationOrAsk: async () => {
      api.calls.push("stop:ask")
      if (api.needsChoice) return { needsChoice: true }
      api.op = { running: false, session: teleop({ status: "exited" }), policy: null }
      return api.op.session
    },
    setTeleopMotors: async (on: boolean) => {
      api.calls.push(`motors:${on}`)
      const motors = { on, changing: null, error: null, switchable: true }
      if (api.op) api.op = { ...api.op, motors }
      return motors
    },
    stopOperation: async (arms?: string) => {
      api.calls.push(`stop:${arms}`)
      api.op = { running: false, session: teleop({ status: "exited" }), policy: null }
      return api.op.session
    },
    saveSettings: async (patch: unknown) => {
      api.calls.push(`save:${JSON.stringify(patch)}`)
      return {
        values: { "axol.gripper": "parallel" },
        cameras: null,
        schema: [],
        advancedSchema: [],
      }
    },
    startUpdate: async (target?: unknown) => {
      api.calls.push(target ? `update:${JSON.stringify(target)}` : "update")
      return { started: true }
    },
    shutdownHost: async () => {
      api.calls.push("shutdown")
      return { ok: true }
    },
    restartHost: async () => {
      api.calls.push("restart-host")
      return { ok: true }
    },
  }
})

const workspace = vi.hoisted(() => ({ props: null as Record<string, unknown> | null }))
vi.mock("@/components/teleop/teleop-workspace", () => ({
  default: (props: Record<string, unknown>) => {
    workspace.props = props
    const settings = props.settings as (live: ReactNode) => ReactNode
    return (
      <div data-testid="workspace">
        {props.toolbarStart as ReactNode}
        {props.toolbarEnd as ReactNode}
        <div data-testid="settings">{settings(null)}</div>
      </div>
    )
  },
}))
vi.mock("@/components/ui/toast", () => {
  const toast = { success: vi.fn(), error: vi.fn(), warning: vi.fn(), info: vi.fn() }
  return { useToast: () => toast }
})

import TeleopPage from "./TeleopPage"

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  vi.useFakeTimers()
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  localStorage.clear()
  api.op = { running: true, session: teleop(), policy: null }
  api.opFails = false
  api.infoFails = 0
  api.features = ["scene", "teleop-page"]
  api.needsChoice = true
  api.served = true
  api.calls = []
  api.startArgs = []
  api.polled = []
  api.settings = {
    values: { "axol.gripper": "parcel_v2", "jelly.design": "v2" },
    cameras: { serials: { overhead: "101", left_arm: "", right_arm: "202" } },
    robotModel: "mobile",
    schema: [
      {
        key: "robot",
        label: "Robot",
        description: "",
        settings: [
          {
            key: "axol.gripper",
            label: "Gripper",
            type: "select",
            help: "",
            options: ["parallel", "parcel_v2"],
            default: "parallel",
            ui: {},
            targets: {},
          },
        ],
      },
    ],
    advancedSchema: [],
  }
  workspace.props = null
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  vi.useRealTimers()
})

/** Let pending promises and the next polls run. */
const settle = (ms = 0) => act(async () => vi.advanceTimersByTimeAsync(ms))

async function render() {
  await act(async () => root.render(<TeleopPage />))
  await settle()
  await settle()
}

const button = (name: string) =>
  [...document.querySelectorAll("button")].find((b) => b.textContent?.trim().startsWith(name))
const click = async (name: string) => {
  await act(async () => button(name)!.click())
  await settle()
}
const connectDialog = () =>
  document.querySelector('[role="dialog"][aria-labelledby="connect-title"]')
const dialogButton = (name: string) =>
  [...(connectDialog()?.querySelectorAll("button") ?? [])].find(
    (b) => b.textContent?.trim() === name
  )
const addressInput = () =>
  document.querySelector<HTMLInputElement>('input[aria-label="Robot computer address"]')!
const typeAddress = async (value: string) => {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!
  await act(async () => {
    setter.call(addressInput(), value)
    addressInput().dispatchEvent(new Event("input", { bubbles: true }))
  })
}
const toggle = (name: string) =>
  document.querySelector<HTMLButtonElement>(`[role="switch"][aria-label="${name}"]`)!

describe("TeleopPage", () => {
  it("hands the running Teleop and the robot's setup to the workspace", async () => {
    await render()
    const props = workspace.props!
    expect((props.session as SessionInfo).id).toBe("s1")
    expect(props.sim).toBe(false)
    expect(props.sceneAvailable).toBe(true)
    expect(props.hostRobot).toEqual({
      model: "mobile",
      gripper: "parcel",
      jelly: "v2",
      camera: "zed_x_one_s",
    })
    expect(props.cameraSlots).toEqual(["overhead", "right_arm"])
    expect(props.video).toEqual({ host: "10.0.0.5", vrPort: 8000 })
    // Motor health sits on the toolbar, read while the run owns the bus.
    expect(container.querySelector('[data-testid="health-label"]')?.textContent).toBe(
      "Motors OK41 °C"
    )
    // Running, with the solver not yet reported ready.
    expect(button("Starting")).toBeDefined()
    await act(async () => (props.onSolverReady as (ready: boolean) => void)(true))
    expect(button("Ready")).toBeDefined()
    expect(workspace.props!.idleHint).toBeNull()
  })

  it("says what the robot computer waits for while nothing runs", async () => {
    api.op = {
      running: false,
      session: null,
      policy: null,
      keepReady: {
        enabled: true,
        state: "waiting",
        message: "Axol isn't answering. Turn on its power.",
      },
    }
    await render()
    expect(workspace.props!.session).toBeNull()
    expect(workspace.props!.idleHint).toBe("Axol isn't answering. Turn on its power.")
    expect(button("Waiting")).toBeDefined()
  })

  it("has the motors off until the Motors switch turns them on", async () => {
    api.op = {
      running: false,
      session: null,
      policy: null,
      keepReady: { enabled: true, state: "ready", message: null },
    }
    await render()
    // The robot computer connected Axol. Nothing has started.
    expect(api.startArgs).toEqual([])
    expect(button("Connected")).toBeDefined()
    expect(workspace.props!.idleHint).toBe("Turn on Motors to drive Axol.")
    expect(toggle("Motors").getAttribute("aria-checked")).toBe("false")

    await act(async () => toggle("Motors").click())
    expect(api.startArgs).toEqual([["teleop", {}, undefined, true]])
  })

  it("turns the arm motors on and off inside the running Teleop", async () => {
    // The service's Teleop: running, with the arm motors off.
    api.op = {
      running: true,
      session: teleop({ args: { sim: false, "teleop.start_motors": false } }),
      policy: null,
      keepReady: { enabled: true, state: "ready", message: null },
      motors: { on: false, changing: null, error: null, switchable: true },
    }
    await render()
    await act(async () => (workspace.props!.onSolverReady as (r: boolean) => void)(true))
    expect(button("Motors off")).toBeDefined()
    expect(toggle("Motors").getAttribute("aria-checked")).toBe("false")

    await act(async () => toggle("Motors").click())
    await settle()
    // The switch neither starts nor stops a run.
    expect(api.calls).toEqual(["motors:true"])
    expect(api.startArgs).toEqual([])
    expect(toggle("Motors").getAttribute("aria-checked")).toBe("true")
    expect(button("Ready")).toBeDefined()

    await act(async () => toggle("Motors").click())
    await settle()
    expect(api.calls).toEqual(["motors:true", "motors:false"])
  })

  it("stops Teleop from the status menu", async () => {
    api.needsChoice = false
    api.op = {
      running: true,
      session: teleop({ args: { sim: false, "teleop.start_motors": false } }),
      policy: null,
      motors: { on: false, changing: null, error: null, switchable: true },
    }
    await render()
    await act(async () => (workspace.props!.onSolverReady as (r: boolean) => void)(true))
    await click("Motors off")
    expect(document.body.textContent).toContain(
      "Stop Teleop to use the robot or the cameras from a terminal."
    )
    await click("Stop Teleop")
    expect(api.calls).toEqual(["stop:ask"])
    expect(api.startArgs).toEqual([])
  })

  it("starts Teleop with the motors off from the status menu", async () => {
    api.op = {
      running: false,
      session: null,
      policy: null,
      keepReady: {
        enabled: true,
        state: "paused",
        message: "Teleop is stopped. Press Start Teleop to start it again.",
      },
    }
    await render()
    expect(workspace.props!.idleHint).toBe(
      "Teleop is stopped. Press Start Teleop to start it again."
    )
    await click("Stopped")
    await click("Start Teleop")
    expect(api.startArgs).toEqual([["teleop", { "teleop.start_motors": false }, undefined, true]])
  })

  it("starts Teleop with the motors off when the page opens on an idle robot", async () => {
    api.op = { running: false, session: null, policy: null }
    await render()
    await settle()
    expect(api.startArgs).toEqual([["teleop", { "teleop.start_motors": false }, undefined, true]])
  })

  it("never starts a host that can't keep the motors off", async () => {
    // Older software ignores the request and would turn the motors on.
    api.features = []
    api.op = { running: false, session: null, policy: null }
    await render()
    await settle()
    expect(api.startArgs).toEqual([])
  })

  it("starts nothing again after Teleop ends while the page is open", async () => {
    api.needsChoice = false
    api.op = {
      running: true,
      session: teleop({ args: { sim: false, "teleop.start_motors": false } }),
      policy: null,
      motors: { on: false, changing: null, error: null, switchable: true },
    }
    await render()
    await act(async () => (workspace.props!.onSolverReady as (r: boolean) => void)(true))
    await click("Motors off")
    await click("Stop Teleop")
    await settle()
    expect(api.calls).toEqual(["stop:ask"])
    expect(api.startArgs).toEqual([])
  })

  it("leaves another operation that runs when the page opens alone", async () => {
    api.op = {
      running: true,
      session: teleop({ command: "collect-data", args: {} }),
      policy: null,
    }
    await render()
    await settle()
    expect(api.startArgs).toEqual([])
  })

  it("offers no simulation: the page works with the real Axol only", async () => {
    api.op = {
      running: false,
      session: null,
      policy: null,
      keepReady: {
        enabled: true,
        state: "paused",
        message: "Teleop is stopped. Press Start Teleop to start it again.",
      },
    }
    await render()
    await click("Stopped")
    expect(document.querySelector('[aria-label="Simulation"]')).toBeNull()
    expect(document.body.textContent).not.toContain("Simulation")
    expect(workspace.props!.sim).toBe(false)
  })

  it("asks what the arms do before the motors turn off", async () => {
    await render()
    await act(async () => (workspace.props!.onSolverReady as (r: boolean) => void)(true))
    expect(toggle("Motors").getAttribute("aria-checked")).toBe("true")
    await act(async () => toggle("Motors").click())
    expect(api.calls).toEqual(["stop:ask"])
    expect(document.body.textContent).toContain("The arms are not at rest")
    // Every choice leaves the arms parked or in gravity compensation.
    expect(document.body.textContent).not.toContain("Hold position")
    await click("Go to rest")
    expect(api.calls).toEqual(["stop:ask", "stop:rest"])
  })

  it("goes to gravity comp by holding, then starting it once Teleop has ended", async () => {
    await render()
    await act(async () => (workspace.props!.onSolverReady as (r: boolean) => void)(true))
    await act(async () => toggle("Motors").click())
    await click("Gravity comp")
    await settle(600)
    expect(api.calls).toEqual(["stop:ask", "stop:hold", "start:gravity-comp"])
  })

  it("saves a setting and restarts Teleop with the arms holding", async () => {
    await render()
    const robotTab = [...document.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
      (b) => b.textContent === "Robot"
    )!
    await act(async () => robotTab.click())
    expect(button("Restart Teleop")).toBeUndefined()
    await act(async () => {
      const gripper = document.querySelector<HTMLSelectElement>('select[aria-label="Gripper"]')!
      gripper.value = "parallel"
      gripper.dispatchEvent(new Event("change", { bubbles: true }))
    })
    await settle()
    expect(api.calls).toEqual(['save:{"values":{"axol.gripper":"parallel"}}'])
    await click("Restart Teleop")
    await settle(600)
    expect(api.calls.slice(1)).toEqual(["stop:hold", "start:teleop"])
    // The new run has the new settings: nothing left to restart for.
    await settle(1100)
    expect(button("Restart Teleop")).toBeUndefined()
  })

  it("parks the arms before an update and before shutting down", async () => {
    await render()
    const systemTab = [...document.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
      (b) => b.textContent === "System"
    )!
    await act(async () => systemTab.click())
    await click("Update")
    await settle(600)
    expect(api.calls).toEqual(["stop:rest", "update"])

    api.calls = []
    api.op = { running: true, session: teleop(), policy: null }
    await settle(1100)
    await click("Shut down")
    await click("Press again to shut down")
    await settle(600)
    expect(api.calls).toEqual(["stop:rest", "shutdown"])
  })

  it("parks the arms before it switches the channel", async () => {
    await render()
    const systemTab = [...document.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
      (b) => b.textContent === "System"
    )!
    await act(async () => systemTab.click())
    await click("Change channel")
    await click("Switch to main")
    await settle(600)
    expect(api.calls).toEqual(["stop:rest", 'update:{"channel":"main"}'])
  })

  it("asks for the robot computer's address when its own address has none", async () => {
    // The hosted page: nothing at the page's own address answers.
    api.opFails = true
    await render()
    await settle(1100)
    expect(document.body.textContent).toContain("Connect to Axol")
    // No address was tried yet, so there is nothing to report as unreachable.
    expect(document.body.textContent).not.toContain("Can't reach")

    const input = document.querySelector<HTMLInputElement>(
      'input[aria-label="Robot computer address"]'
    )!
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!
    await act(async () => {
      setter.call(input, "axol.local")
      input.dispatchEvent(new Event("input", { bubbles: true }))
    })
    api.opFails = false
    api.served = false
    await click("Connect")
    await settle(1100)
    expect(localStorage.getItem("axolServerHost")).toBe("axol.local")
    expect(document.body.textContent).not.toContain("Connect to Axol")

    // It asks again when that robot computer stops answering.
    api.opFails = true
    await settle(3100)
    expect(document.body.textContent).toContain("Can't reach axol.local.")
  })

  it("offers no other robot computer on the page the robot computer serves", async () => {
    await render()
    await click("Starting")
    expect(container.querySelector('[data-testid="run-detail"]')).not.toBeNull()
    expect(button("Change robot computer")).toBeUndefined()
    expect(container.querySelector('[data-testid="run-host"]')).toBeNull()
  })

  it("switches to another robot computer from the status menu", async () => {
    localStorage.setItem("axolServerHost", "100.64.0.5")
    api.served = false
    await render()
    expect(api.polled.at(-1)).toBe("https://100.64.0.5:8001")
    await click("Starting")
    expect(container.querySelector('[data-testid="run-host"]')?.textContent).toBe(
      "Robot computer: 100.64.0.5"
    )

    // Cancel changes nothing.
    await click("Change robot computer")
    expect(connectDialog()).not.toBeNull()
    expect(addressInput().value).toBe("100.64.0.5")
    // Online, the dialog reports nothing as unreachable.
    expect(document.body.textContent).not.toContain("Can't reach")
    await typeAddress("192.168.2.4:8001")
    await act(async () => dialogButton("Cancel")!.click())
    await settle(1100)
    expect(connectDialog()).toBeNull()
    expect(localStorage.getItem("axolServerHost")).toBe("100.64.0.5")
    expect(api.polled.at(-1)).toBe("https://100.64.0.5:8001")

    // An empty address can't be connected to.
    await click("Starting")
    await click("Change robot computer")
    expect(addressInput().value).toBe("100.64.0.5")
    await typeAddress("  ")
    expect(dialogButton("Connect")!.disabled).toBe(true)

    await typeAddress("192.168.2.4:8001")
    await act(async () => dialogButton("Connect")!.click())
    await settle(1100)
    expect(connectDialog()).toBeNull()
    expect(localStorage.getItem("axolServerHost")).toBe("192.168.2.4:8001")
    expect(api.polled.at(-1)).toBe("https://192.168.2.4:8001")
    expect(workspace.props!.video).toEqual({ host: "192.168.2.4:8001", vrPort: 8000 })
    await click("Starting")
    expect(container.querySelector('[data-testid="run-host"]')?.textContent).toBe(
      "Robot computer: 192.168.2.4:8001"
    )
  })

  it("offers the certificate for a robot computer that doesn't answer", async () => {
    localStorage.setItem("axolServerHost", "100.64.0.5")
    api.served = false
    await render()
    await click("Starting")
    await click("Change robot computer")
    await typeAddress("192.168.2.4")
    api.opFails = true
    await act(async () => dialogButton("Connect")!.click())
    await settle(1100)
    // The offline dialog takes over, for the address just entered.
    expect(document.body.textContent).toContain("Can't reach 192.168.2.4.")
    expect(dialogButton("Cancel")).toBeUndefined()
    const open = vi.spyOn(window, "open").mockReturnValue(null)
    await act(async () => dialogButton("Authorize certificate")!.click())
    expect(open).toHaveBeenCalledWith("https://192.168.2.4:8001/__accept", "_blank", "noopener")
    open.mockRestore()
  })

  it("asks the host who it is again when the first try fails", async () => {
    api.infoFails = 1
    await render()
    // No answer yet: the page offers no scene.
    expect(workspace.props!.sceneAvailable).toBe(false)
    await settle(3100)
    expect(workspace.props!.sceneAvailable).toBe(true)
    expect(workspace.props!.video).toEqual({ host: "10.0.0.5", vrPort: 8000 })
  })

  it("goes offline after missed polls and comes back", async () => {
    await render()
    api.opFails = true
    await settle(3100)
    expect(button("Offline")).toBeDefined()
    expect(workspace.props!.idleHint).toContain("Can't reach the robot computer")
    // Served by the robot computer, it never asks for an address.
    expect(document.body.textContent).not.toContain("Connect to Axol")
    api.opFails = false
    await settle(1100)
    expect(button("Offline")).toBeUndefined()
  })
})
