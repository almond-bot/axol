import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { ArmIdentificationState } from "@/lib/supervisor"
import { offersArmIdentification } from "@/lib/arm-identification"
import { ArmIdentifyDialog, IdentifyArmsRow } from "./arm-identify-dialog"

// Lets React's act() flush updates outside a test renderer.
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root
let container: HTMLDivElement
let state: ArmIdentificationState
let startStatus: number
let refusal: { error: string; retryable?: boolean }
let calls: string[]

beforeEach(() => {
  vi.useFakeTimers()
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  state = { phase: "waiting", arm: "left", armsAnswering: 2, progress: 0 }
  startStatus = 200
  refusal = { error: "Busy." }
  calls = []
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const method = init?.method ?? "GET"
      calls.push(`${method} ${url.slice(url.indexOf("/api"))}`)
      const status = method === "POST" ? startStatus : 200
      return new Response(JSON.stringify(status === 200 ? state : refusal), { status })
    })
  )
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const render = async (onClose = vi.fn()) => {
  await act(async () => root.render(<ArmIdentifyDialog open onClose={onClose} />))
  return onClose
}
const tick = (ms = 450) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)))
const click = (label: string) =>
  act(async () => {
    const button = [...container.querySelectorAll("button")].find((b) => b.textContent === label)
    if (!button) throw new Error(`no button "${label}" in: ${container.textContent}`)
    button.click()
  })

describe("IdentifyArmsRow", () => {
  const settled = (status: string) => ({ status, candidateCount: 0, generation: 1 }) as never

  it("is offered for separate adapters, and only once", () => {
    expect(offersArmIdentification(true, settled("ready"))).toBe(true)
    // A hub robot, or a host that has not answered yet.
    expect(offersArmIdentification(false, settled("ready"))).toBe(false)
    expect(offersArmIdentification(true, null)).toBe(false)
    // The notice carries the button then.
    expect(offersArmIdentification(true, settled("identify_arms"))).toBe(false)
  })

  it("opens the dialog", async () => {
    const onIdentify = vi.fn()
    await act(async () => root.render(<IdentifyArmsRow onIdentify={onIdentify} />))
    await click("Identify arms")
    expect(onIdentify).toHaveBeenCalledTimes(1)
  })
})

describe("ArmIdentifyDialog", () => {
  it("asks for the left arm and reports when it is saved", async () => {
    const onClose = await render()
    expect(calls[0]).toBe("POST /api/can/identify-arms?arm=left")
    expect(container.textContent).toContain("Move the left arm")

    state = { ...state, bothMoved: true }
    await tick()
    expect(container.textContent).toContain("Both arms moved")

    state = { phase: "done", arm: "left", armsAnswering: 2 }
    await tick()
    expect(container.textContent).toContain("Left and right arms saved")
    const settled = calls.length
    await tick(3000)
    expect(calls).toHaveLength(settled)
    await click("Close")
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(calls.some((c) => c.startsWith("DELETE"))).toBe(false)
  })

  it("lets the operator move the right arm instead", async () => {
    await render()
    await click("Move the right arm instead")
    expect(calls.at(-1)).toBe("POST /api/can/identify-arms?arm=right")
    expect(container.textContent).toContain("Move the right arm")
  })

  it("stops the host waiting when it is closed", async () => {
    const onClose = await render()
    await click("Not now")
    expect(calls.at(-1)).toBe("DELETE /api/can/identify-arms")
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it("says first that an arm is missing, without asking to move one", async () => {
    state = { ...state, armsAnswering: 1, sideNeeded: true }
    await render()
    expect(container.textContent).toContain("One arm is missing")
    expect(container.textContent).toContain("Its CAN adapter is plugged into the Host Computer")
    expect(container.textContent).toContain("E-stop is released")
    expect(container.textContent).not.toMatch(/Move (the left|it)/)

    await click("Check again")
    expect(calls.slice(-2)).toEqual([
      "DELETE /api/can/identify-arms",
      "POST /api/can/identify-arms?arm=left",
    ])
  })

  it("sets up the connected arm once its side is chosen", async () => {
    state = { ...state, armsAnswering: 1, sideNeeded: true }
    await render()
    state = { ...state, arm: "right", sideNeeded: false }
    await click("Set up right arm")
    expect(calls.at(-1)).toBe("POST /api/can/identify-arms?arm=right&confirm=true")
    expect(container.textContent).toContain("Move the right arm")
    expect(container.textContent).not.toMatch(/left arm/)
  })

  it("shows at once that an operation has to stop first", async () => {
    startStatus = 409
    refusal = { error: "Stop the running operation or test first.", retryable: false }
    await render()
    expect(container.textContent).toContain("Stop the running operation or test first.")
    await tick(3000)
    expect(calls).toHaveLength(1)
  })

  it("waits out a busy host, and offers another try after an error", async () => {
    startStatus = 409
    await render()
    expect(container.textContent).toContain("Checking the arms")
    startStatus = 200
    state = { phase: "error", message: "No arm is answering." }
    await tick()
    await tick()
    expect(container.textContent).toContain("No arm is answering.")
    state = { phase: "waiting", arm: "left", armsAnswering: 2 }
    await click("Try again")
    expect(container.textContent).toContain("Leave the right arm still")
  })
})
