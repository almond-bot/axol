import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import * as api from "./supervisor"
import * as telemetry from "./telemetry"

const session = {
  id: "s1",
  command: "teleop",
  args: {},
  status: "running",
  exitCode: null,
  error: null,
  startedAt: 1,
  pid: 2,
}

function response(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

describe("supervisor API client", () => {
  const requests: Array<{ url: string; init?: RequestInit }> = []

  beforeEach(() => {
    requests.length = 0
    api.setServerBase("robot.local")
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input)
        requests.push({ url, init })
        if (url.endsWith("/api/info")) return response({ hostname: "axol" })
        if (url.includes("/api/update/status")) return response({ enabled: true })
        if (url.endsWith("/api/update/start")) return response({ started: true })
        if (url.endsWith("/api/host/shutdown") || url.endsWith("/api/host/restart")) {
          return response({ ok: true })
        }
        if (url.endsWith("/api/robot/status")) return response({ state: "connected" })
        if (url.endsWith("/api/robot/connect") || url.endsWith("/api/robot/disconnect")) {
          return response({ state: "connected" })
        }
        if (url.endsWith("/api/can/interfaces")) return response({ interfaces: [] })
        if (url.endsWith("/api/cameras/detect")) return response({ devices: [], error: null })
        if (url.endsWith("/api/cameras/restart-daemon")) return response({ ok: true, error: null })
        if (url.endsWith("/api/usb/status") || url.endsWith("/api/usb/connect")) {
          return response({ ready: true })
        }
        if (url.endsWith("/api/usb/proximity")) return response({ ok: true })
        if (url.endsWith("/api/op/status")) return response({ running: false, policy: null })
        if (url.endsWith("/api/op/start") || url.endsWith("/api/op/stop")) return response(session)
        if (url.endsWith("/api/op/episode")) return response({ ok: true })
        if (url.endsWith("/api/datasets")) return response({ datasets: [{ repoId: "org/data" }] })
        if (url.endsWith("/api/commands")) return response([])
        if (url.endsWith("/api/sessions")) return response([session])
        if (url.endsWith("/api/run") || url.includes("/api/sessions/s1/stop")) {
          return response(session)
        }
        if (url.includes("/api/sessions/s1/input")) return response({ ok: true })
        if (url.endsWith("/api/settings")) {
          return response({ values: {}, cameras: null, advanced: {} })
        }
        return response({})
      })
    )
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    api.setServerBase("")
  })

  it("calls read-only status endpoints and normalizes their payloads", async () => {
    expect(await api.fetchInfo()).toEqual({ hostname: "axol" })
    expect(await api.fetchUpdateStatus(true)).toEqual({ enabled: true })
    expect(await api.fetchRobotStatus()).toEqual({ state: "connected" })
    expect(await api.fetchCanInterfaces()).toEqual({ interfaces: [] })
    expect(await api.detectCameras()).toEqual({ devices: [], error: null })
    expect(await api.fetchUsbStatus()).toEqual({ ready: true })
    expect(await api.fetchOpStatus()).toEqual({ running: false, policy: null })
    expect(await api.fetchDatasets()).toEqual([{ repoId: "org/data" }])
    expect(await api.fetchCommands()).toEqual([])
    expect(await api.fetchSessions()).toEqual([session])
    expect(await api.fetchSettings()).toEqual({ values: {}, cameras: null, advanced: {} })
    expect(requests.every((item) => item.url.startsWith("https://robot.local:8001"))).toBe(true)
  })

  it("sends the complete mutation contract", async () => {
    await api.startUpdate()
    await api.shutdownHost()
    await api.restartHost()
    await api.robotConnect({ left: "can0", right: null })
    await api.robotDisconnect()
    await api.restartCameraDaemon()
    await api.usbConnect()
    await api.setQuestProximityDisabled(true)
    await api.startOperation("teleop", { sim: true })
    await api.stopOperation()
    await api.sendEpisodeCommand("save")
    await api.runCommand("motor.info", { arm: "left" })
    await api.stopSession("s1")
    await api.sendSessionInput("s1", "continue")
    const saved = await api.saveSettings({ values: { "robot.has_gripper": false } })

    expect(saved.schema).toEqual([])
    expect(saved.advancedSchema).toEqual([])
    expect(
      requests.every((item) => item.init?.method === "POST" || item.init?.method === "PUT")
    ).toBe(true)
    expect(requests.find((item) => item.url.endsWith("/api/robot/connect"))?.init?.body).toContain(
      '"channelsSet":true'
    )
    expect(requests.find((item) => item.url.endsWith("/api/op/start"))?.init?.body).toContain(
      '"cameras":null'
    )
  })

  it("switches Teleop's arm motors and asks the host to prepare a start", async () => {
    const motors = { on: true, changing: null, error: null, switchable: true }
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        requests.push({ url: String(input), init })
        return String(input).endsWith("/api/teleop/motors")
          ? response({ motors })
          : response(session)
      })
    )
    expect(await api.setTeleopMotors(true)).toEqual(motors)
    await api.startOperation("collect-data", {}, undefined, true)
    await api.startOperation("collect-data", {})
    expect(requests[0].url.endsWith("/api/teleop/motors")).toBe(true)
    expect(requests[0].init?.method).toBe("POST")
    expect(requests[0].init?.body).toBe('{"on":true}')
    expect(JSON.parse(String(requests[1].init?.body)).prepare).toBe(true)
    // A plain start leaves the field out, for a host that predates it.
    expect(String(requests[2].init?.body)).not.toContain("prepare")

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => response({ error: "Teleop is starting. Try again in a moment." }, 409))
    )
    await expect(api.setTeleopMotors(true)).rejects.toThrow("Teleop is starting")
  })

  it("sends the teleop stop choice for the arms", async () => {
    await api.stopOperation()
    await api.stopOperation("hold")
    await api.stopOperationOrAsk()
    const bodies = requests.map((item) => item.init?.body)
    expect(bodies).toEqual([undefined, '{"arms":"hold"}', '{"arms":"ask"}'])

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => response({ needsChoice: true }))
    )
    expect(await api.stopOperationOrAsk()).toEqual({ needsChoice: true })
  })

  it("surfaces server and invalid-host responses as useful errors", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => response({ error: "robot busy" }, 409))
    )
    await expect(api.fetchInfo()).rejects.toThrow("robot busy")

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("not json"))
    )
    await expect(api.fetchInfo()).rejects.toThrow("this address is not a Host Computer")
  })

  it("turns connection probe timeouts into a concise offline error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => Promise.reject(new DOMException("late", "TimeoutError")))
    )
    await expect(api.fetchCommands()).rejects.toThrow("no response from the Host Computer after 2s")
  })

  it("builds URLs and fault labels", () => {
    expect(api.apiUrl("/api/info")).toBe("https://robot.local:8001/api/info")
    expect(api.wsBaseUrl()).toBe("wss://robot.local:8001")
    expect(api.urdfUrl().endsWith("/api/urdf/axol.urdf")).toBe(true)
    expect(api.urdfUrl("mobile").endsWith("/api/urdf/axol_jelly.urdf")).toBe(true)
    expect(api.urdfUrl("mobile", "parcel").endsWith("/api/urdf/axol_jelly_parcel.urdf")).toBe(true)
    expect(api.urdfUrl("classic", "parcel").endsWith("/api/urdf/axol.urdf")).toBe(true)
    expect(api.urdfUrl("ox_cart").endsWith("/api/urdf/axol_ox_cart.urdf")).toBe(true)
    // A calibrated model has its own id, so the page fetches it again.
    expect(
      api
        .urdfUrl("mobile", "parallel", "v2", "zed_x_nano", "9b17")
        .endsWith("/api/urdf/axol_jelly_v2_nano.urdf?v=9b17")
    ).toBe(true)
    expect(api.urdfUrl("owl", "parcel").endsWith("/api/urdf/axol_owl.urdf")).toBe(true)
    // Jelly v2 has a model per gripper.
    expect(api.urdfUrl("mobile", "parallel", "v2").endsWith("/api/urdf/axol_jelly_v2.urdf")).toBe(
      true
    )
    expect(
      api.urdfUrl("mobile", "parcel", "v2").endsWith("/api/urdf/axol_jelly_v2_parcel.urdf")
    ).toBe(true)
    expect(api.urdfUrl("owl", "parcel", "v2").endsWith("/api/urdf/axol_owl.urdf")).toBe(true)
    // The parallel gripper has a model per wrist camera (not the classic Axol,
    // nor the parcel gripper).
    expect(
      api
        .urdfUrl("mobile", "parallel", "v2", "zed_x_nano")
        .endsWith("/api/urdf/axol_jelly_v2_nano.urdf")
    ).toBe(true)
    expect(
      api
        .urdfUrl("standalone", "parallel", "v1", "zed_x_nano")
        .endsWith("/api/urdf/axol_standalone_nano.urdf")
    ).toBe(true)
    expect(
      api.urdfUrl("classic", "parallel", "v1", "zed_x_nano").endsWith("/api/urdf/axol.urdf")
    ).toBe(true)
    expect(
      api
        .urdfUrl("mobile", "parcel", "v2", "zed_x_nano")
        .endsWith("/api/urdf/axol_jelly_v2_parcel.urdf")
    ).toBe(true)
    expect(api.parseWristCamera("zed_x_nano")).toBe("zed_x_nano")
    expect(api.parseWristCamera(undefined)).toBe("zed_x_one_s")
    // Hosts that predate the names call Jelly v2 parcel.
    expect(api.parseJellyDesign("parcel")).toBe("v2")
    expect(api.parseJellyDesign("v2")).toBe("v2")
    expect(api.parseJellyDesign(undefined)).toBe("v1")
    expect(api.parseJellyDesign("standard")).toBe("v1")
    expect(api.parseJellyDesign("bogus")).toBe("v1")
    expect(api.parseGripper("parcel")).toBe("parcel")
    expect(api.parseGripper("parcel_v1")).toBe("parcel")
    expect(api.parseGripper("parcel_v2")).toBe("parcel")
    expect(api.parseGripper("parallel")).toBe("parallel")
    expect(api.parseGripper(undefined)).toBe("parallel")
    expect(api.parseAxolModel("standalone")).toBe("standalone")
    expect(api.parseAxolModel("hover")).toBe(null)
    // The picker's value: legacy until a mount is saved; Jelly is never picked.
    expect(api.parseAxolMount(undefined)).toBe("classic")
    expect(api.parseAxolMount("owl")).toBe("owl")
    expect(api.parseAxolMount("mobile")).toBe("classic")
    expect(
      api.motorFaultLabel({
        arm: "left",
        joint: "SHOULDER_1",
        problem: "over temperature",
        temperature: 77.6,
      })
    ).toBe("L shoulder 1: over temperature (78°C)")
  })
})

describe("telemetry API client", () => {
  beforeEach(() => {
    api.setServerBase("")
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input)
        if (url.includes("/history")) return response({ frames: [] })
        if (url.includes("/motors/")) return response({ arm: "left", joint: "ELBOW" })
        if (url.endsWith("/api/diagnostics/run")) return response({ run: null, session })
        if (url.endsWith("/api/diagnostics/runs")) return response({ runs: [], removed: 2 })
        if (url.includes("/api/diagnostics/runs/")) {
          return response({ meta: { id: "run1" }, frames: [], log: [] })
        }
        return response({ state: "connected", sampleHz: 10, slow: {}, slowT: null, latest: null })
      })
    )
  })

  afterEach(() => vi.unstubAllGlobals())

  it("covers telemetry, motor, and diagnostic run endpoints", async () => {
    expect((await telemetry.fetchTelemetry()).sampleHz).toBe(10)
    expect(await telemetry.fetchTelemetryHistory(60, 20)).toEqual({ frames: [] })
    expect(await telemetry.fetchMotorDetails("left", "ELBOW")).toMatchObject({ joint: "ELBOW" })
    expect(await telemetry.startDiagnosticsRun("rom-test", { arm: "left" })).toMatchObject({
      run: null,
    })
    expect(await telemetry.fetchDiagnosticsRuns()).toEqual({ runs: [], removed: 2 })
    expect(await telemetry.clearDiagnosticsRuns()).toEqual({ runs: [], removed: 2 })
    expect((await telemetry.fetchDiagnosticsRun("run1")).meta.id).toBe("run1")
  })

  it("surfaces telemetry HTTP failures", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => response({}, 503))
    )
    await expect(telemetry.fetchTelemetry()).rejects.toThrow("HTTP 503")
  })
})
