import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { AgentState } from "@/lib/agent"

const fake = vi.hoisted(() => ({
  onState: null as null | ((state: AgentState) => void),
  sent: [] as unknown[],
  saveKey: vi.fn(async (key: string) => ({
    configured: true,
    source: "saved",
    hint: key.slice(-4),
  })),
  forgetKey: vi.fn(async () => ({ configured: false, source: null, hint: null })),
}))

vi.mock("@/lib/agent", async (importOriginal) => {
  const real = await importOriginal<typeof import("@/lib/agent")>()
  class AgentSocket {
    constructor(onState: (state: AgentState) => void) {
      fake.onState = onState
    }
    send(message: unknown) {
      fake.sent.push(message)
      return true
    }
    close() {}
  }
  return { ...real, AgentSocket, saveAgentKey: fake.saveKey, forgetAgentKey: fake.forgetKey }
})

import { AgentPanel } from "./agent-chat"

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  fake.sent = []
  fake.saveKey.mockClear()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

const KEY = { configured: true, source: "saved" as const, hint: "…1234" }

async function render(state: Partial<AgentState>) {
  await act(async () => root.render(<AgentPanel onClose={() => undefined} />))
  await act(async () =>
    fake.onState?.({ items: [], busy: false, key: KEY, connected: true, ...state })
  )
}

const button = (name: string) =>
  [...container.querySelectorAll("button")].find(
    (b) => b.getAttribute("aria-label") === name || b.textContent?.trim() === name
  ) as HTMLButtonElement | undefined

function type(el: HTMLTextAreaElement | HTMLInputElement, value: string) {
  const proto = Object.getPrototypeOf(el)
  Object.getOwnPropertyDescriptor(proto, "value")?.set?.call(el, value)
  el.dispatchEvent(new Event("input", { bubbles: true }))
}

describe("AgentPanel", () => {
  it("asks for an API key first and never shows it", async () => {
    await render({ key: { configured: false, source: null, hint: null } })
    const input = container.querySelector("input[type=password]") as HTMLInputElement
    expect(input).toBeTruthy()
    expect(container.textContent).toContain("Add an Anthropic API key to start.")
    await act(async () => type(input, "sk-ant-api03-abcd"))
    await act(async () => button("Save key")?.click())
    expect(fake.saveKey).toHaveBeenCalledWith("sk-ant-api03-abcd")
    expect(input.value).toBe("")
  })

  it("sends a task with Enter, shows each step and offers Stop while working", async () => {
    await render({})
    const box = container.querySelector("textarea") as HTMLTextAreaElement
    await act(async () => type(box, "Pick up the glasses"))
    await act(async () =>
      box.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }))
    )
    expect(fake.sent).toEqual([{ type: "send", text: "Pick up the glasses" }])

    await act(async () =>
      fake.onState?.({
        items: [
          { id: 1, at: 0, kind: "user", text: "Pick up the glasses" },
          {
            id: 2,
            at: 0,
            kind: "tool",
            name: "mcp__axol__pick",
            label: "Picking with the left gripper",
            status: "running",
            image: "data:image/jpeg;base64,AAAA",
          },
          {
            id: 3,
            at: 0,
            kind: "tool",
            name: "mcp__axol__navigate",
            label: "Driving to table",
            status: "failed",
            result: "No waypoint called table.",
          },
        ],
        busy: true,
        key: KEY,
        connected: true,
      })
    )
    const steps = container.querySelectorAll('[data-testid="agent-tool"]')
    expect(steps).toHaveLength(2)
    expect(steps[0].querySelector("img")?.getAttribute("src")).toContain("data:image/jpeg")
    expect(steps[1].textContent).toContain("No waypoint called table.")
    await act(async () => button("Stop")?.click())
    expect(fake.sent.at(-1)).toEqual({ type: "stop" })
    await act(async () => button("New chat")?.click())
    expect(fake.sent.at(-1)).toEqual({ type: "reset" })
  })
})
