import { act, useState } from "react"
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
  saveSettings: vi.fn(async (change: object) => ({
    model: "claude-opus-5-5",
    effort: "high",
    ...change,
  })),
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
  return {
    ...real,
    AgentSocket,
    saveAgentKey: fake.saveKey,
    forgetAgentKey: fake.forgetKey,
    saveAgentSettings: fake.saveSettings,
  }
})

import { keepInside } from "@/lib/chat-place"
import { AgentBubble, AgentPanel } from "./agent-chat"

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
    fake.onState?.({
      items: [],
      busy: false,
      key: KEY,
      settings: null,
      choices: null,
      connected: true,
      ...state,
    })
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
        settings: null,
        choices: null,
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

  it("changes the model and effort from the header", async () => {
    await render({
      settings: { model: "claude-opus-5-5", effort: "high" },
      choices: {
        models: [
          { id: "claude-opus-5-5", label: "Opus 5.5" },
          { id: "claude-haiku-5-5", label: "Haiku 5.5" },
        ],
        efforts: ["low", "high", "xhigh"],
      },
    })
    await act(async () => button("Model and effort")?.click())
    const model = container.querySelector('select[aria-label="Model"]') as HTMLSelectElement
    const effort = container.querySelector('select[aria-label="Effort"]') as HTMLSelectElement
    expect(model.value).toBe("claude-opus-5-5")
    expect([...effort.options].map((o) => o.textContent)).toEqual(["Low", "High", "Extra high"])
    await act(async () => {
      model.value = "claude-haiku-5-5"
      model.dispatchEvent(new Event("change", { bubbles: true }))
    })
    expect(fake.saveSettings).toHaveBeenCalledWith({ model: "claude-haiku-5-5" })
    await act(async () => {
      effort.value = "xhigh"
      effort.dispatchEvent(new Event("change", { bubbles: true }))
    })
    expect(fake.saveSettings).toHaveBeenLastCalledWith({ effort: "xhigh" })
    expect(container.textContent).toContain("Applies from your next message.")
  })

  it("hides the settings until the robot sends them", async () => {
    await render({})
    expect(button("Model and effort")).toBeUndefined()
  })
})

describe("AgentBubble", () => {
  function Bubble() {
    const [open, setOpen] = useState(false)
    return <AgentBubble open={open} onOpenChange={setOpen} />
  }

  const panel = () => container.querySelector('[aria-label="Agent"][class*="flex-col"]')

  it("opens the chat above the round button and closes it again", async () => {
    await act(async () => root.render(<Bubble />))
    await act(async () =>
      fake.onState?.({
        items: [],
        busy: false,
        key: KEY,
        settings: null,
        choices: null,
        connected: true,
      })
    )
    const round = button("Agent") as HTMLButtonElement
    expect(round.getAttribute("aria-pressed")).toBe("false")
    expect(container.querySelector("textarea")).toBeNull()
    await act(async () => round.click())
    expect(round.getAttribute("aria-pressed")).toBe("true")
    expect(container.querySelector("textarea")).toBeTruthy()
    expect(panel()).toBeTruthy()
    await act(async () => button("Close agent")?.click())
    expect(container.querySelector("textarea")).toBeNull()
  })

  it("shows on the closed button that the agent is working", async () => {
    await act(async () => root.render(<Bubble />))
    const state = {
      items: [],
      busy: true,
      key: KEY,
      settings: null,
      choices: null,
      connected: true,
    }
    await act(async () => fake.onState?.(state))
    expect(container.querySelector('[data-testid="agent-working"]')).toBeTruthy()
    expect(button("Agent")?.title).toContain("working")
    // Open, the chat itself shows the steps.
    await act(async () => button("Agent")?.click())
    expect(container.querySelector('[data-testid="agent-working"]')).toBeNull()
    await act(async () => button("Agent")?.click())
    await act(async () => fake.onState?.({ ...state, busy: false }))
    expect(container.querySelector('[data-testid="agent-working"]')).toBeNull()
  })
  it("moves by its header, stays in view and goes back on a double click", async () => {
    await act(async () => root.render(<Bubble />))
    await act(async () =>
      fake.onState?.({
        items: [],
        busy: false,
        key: KEY,
        settings: null,
        choices: null,
        connected: true,
      })
    )
    await act(async () => button("Agent")?.click())
    const win = () => container.querySelector('[data-testid="agent-window"]') as HTMLElement
    const header = container.querySelector('[data-testid="agent-header"]') as HTMLElement
    // The page is 1000 x 800; the chat starts 380 x 500 at (600, 200).
    const rect = vi
      .spyOn(HTMLElement.prototype, "getBoundingClientRect")
      .mockImplementation(function (this: HTMLElement) {
        const r =
          this === container
            ? { left: 0, top: 0, width: 1000, height: 800 }
            : { left: 600, top: 200, width: 380, height: 500 }
        return {
          ...r,
          x: r.left,
          y: r.top,
          right: r.left + r.width,
          bottom: r.top + r.height,
          toJSON: () => r,
        } as DOMRect
      })
    const press = (target: Element, type: string, x: number, y: number) =>
      target.dispatchEvent(
        new MouseEvent(type, { bubbles: true, button: 0, clientX: x, clientY: y })
      )
    try {
      expect(win().style.left).toBe("")
      // Grab the header 50 px in, drag 400 px left and 100 px up.
      await act(async () => press(header, "pointerdown", 650, 220))
      await act(async () => press(window as unknown as Element, "pointermove", 250, 120))
      expect(win().style.left).toBe("200px")
      expect(win().style.top).toBe("100px")
      expect(win().style.width).toBe("380px")
      // Past the edge: it stops 12 px inside.
      await act(async () => press(window as unknown as Element, "pointermove", -500, 2000))
      expect(win().style.left).toBe("12px")
      expect(win().style.top).toBe(`${800 - 500 - 12}px`)
      await act(async () => press(window as unknown as Element, "pointerup", 0, 0))
      // Let go: moving the mouse no longer moves it.
      await act(async () => press(window as unknown as Element, "pointermove", 400, 400))
      expect(win().style.left).toBe("12px")
      // A press on a header button starts no drag.
      await act(async () => press(button("New chat") as Element, "pointerdown", 650, 220))
      await act(async () => press(window as unknown as Element, "pointermove", 400, 400))
      expect(win().style.left).toBe("12px")
      await act(async () => press(window as unknown as Element, "pointerup", 0, 0))
      // Closed and opened again, it stays where it was left.
      await act(async () => button("Close agent")?.click())
      await act(async () => button("Agent")?.click())
      expect(win().style.left).toBe("12px")
      // A double click on the header puts it back.
      await act(async () =>
        (container.querySelector('[data-testid="agent-header"]') as HTMLElement).dispatchEvent(
          new MouseEvent("dblclick", { bubbles: true })
        )
      )
      expect(win().style.left).toBe("")
    } finally {
      rect.mockRestore()
    }
  })

  it("keeps a dragged chat inside a container that shrinks", () => {
    expect(keepInside({ x: 900, y: 700, w: 380, h: 500 }, 1000, 800)).toEqual({
      x: 608,
      y: 288,
      w: 380,
      h: 500,
    })
    expect(keepInside({ x: 50, y: 50, w: 380, h: 500 }, 300, 400)).toEqual({
      x: 12,
      y: 12,
      w: 276,
      h: 376,
    })
  })
})
