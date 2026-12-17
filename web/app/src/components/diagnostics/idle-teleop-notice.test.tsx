import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { setServerBase } from "@/lib/supervisor"
import { IdleTeleopNotice } from "./idle-teleop-notice"

// Lets React's act() flush updates outside a test renderer.
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root
let container: HTMLDivElement
let opStatus: Record<string, unknown>
const requests: Array<{ url: string; method: string }> = []

const teleop = (on: boolean) => ({
  running: true,
  session: { id: "s1", command: "teleop", status: "running" },
  policy: null,
  keepReady: { enabled: true, state: "ready", message: null },
  motors: { on, changing: null, error: null, switchable: true },
})

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })

async function flush() {
  await act(async () => {
    for (let i = 0; i < 5; i++) await Promise.resolve()
  })
}

beforeEach(() => {
  requests.length = 0
  setServerBase("robot.local")
  opStatus = teleop(false)
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      requests.push({ url, method: init?.method ?? "GET" })
      if (url.endsWith("/api/op/stop")) {
        opStatus = { running: false, session: null, policy: null }
        return json({ id: "s1", command: "teleop", status: "stopping" })
      }
      return json(opStatus)
    })
  )
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  vi.unstubAllGlobals()
  setServerBase("")
})

describe("IdleTeleopNotice", () => {
  it("says an idle Teleop holds the robot, and stops it", async () => {
    act(() => root.render(<IdleTeleopNotice enabled />))
    await flush()
    const notice = container.querySelector('[data-testid="idle-teleop-notice"]')
    expect(notice?.textContent).toContain("Teleop is running with the arm motors off")
    const stop = [...container.querySelectorAll("button")].find((b) =>
      b.textContent?.includes("Stop Teleop")
    )!
    await act(async () => stop.click())
    await flush()
    expect(requests.some((r) => r.url.endsWith("/api/op/stop") && r.method === "POST")).toBe(true)
    expect(container.querySelector('[data-testid="idle-teleop-notice"]')).toBeNull()
  })

  it("stays hidden while the motors are on, on an older host and offline", async () => {
    opStatus = teleop(true)
    act(() => root.render(<IdleTeleopNotice enabled />))
    await flush()
    expect(container.textContent).toBe("")

    opStatus = { running: true, session: { id: "s1", command: "teleop" }, policy: null }
    act(() => root.render(<IdleTeleopNotice enabled={false} />))
    act(() => root.render(<IdleTeleopNotice enabled />))
    await flush()
    expect(container.textContent).toBe("")

    act(() => root.render(<IdleTeleopNotice enabled={false} />))
    expect(container.textContent).toBe("")
  })
})
