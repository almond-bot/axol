import { act, useState } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { AgentState } from "@/lib/agent"

const fake = vi.hoisted(() => ({
  onState: null as null | ((state: AgentState) => void),
  sent: [] as unknown[],
  saveKey: vi.fn(async (key: string, provider?: string) => ({
    configured: true,
    source: "saved",
    hint: key.slice(-4),
    provider,
  })),
  forgetKey: vi.fn(async (provider?: string) => ({
    configured: false,
    source: null,
    hint: null,
    provider,
  })),
  saveSettings: vi.fn(async (change: object) => ({
    model: "claude-opus-5-5",
    effort: "high",
    ...change,
  })),
  memory: {
    notes: [
      {
        id: 1,
        topic: "black box",
        text: "Line up first.",
        author: "agent",
        created: "2026-12-15T02:00:00Z",
      },
    ],
    skills: [
      {
        slug: "box-pick",
        name: "Box pick",
        description: "Picking the black box.",
        status: "draft",
        approved: null,
        draft: "1. Line up on one wall.",
        draftDescription: "Picking the black box.",
        created: null,
        updated: null,
        author: "agent",
        routine: null,
        draftRoutine: {
          inputs: { object: "what to pick up" },
          steps: [
            {
              tool: "pick",
              args: { camera: "overhead", object: "{object}" },
              expect: { holding: [true, "unsure"] },
            },
            { tool: "go_to_pose", args: { name: "over the table" } },
          ],
        },
        runs: 3,
        worked: 2,
        lastFailure: "step 1: holding is false",
      },
    ],
    poses: [{ name: "Over the table", saved: "2026-12-15T02:00:00Z", author: "agent" }],
  } as import("@/lib/agent").AgentMemory,
  scripts: [
    {
      name: "take_box",
      description: "Take a labelled box out of the shelf.",
      inputs: { label: "the text on the box", pull_cm: "how far to pull" },
      defaults: { pull_cm: 6 },
      status: "draft",
      sha: "a1",
      saved: 1,
      approved_at: null,
      runs: 0,
      finished: 0,
      last: null,
      problems: [],
    },
    {
      name: "tray_out",
      description: "Pull the tray out.",
      inputs: { label: "the text on the tray", pull_cm: "how far to pull" },
      defaults: { pull_cm: 6 },
      status: "approved",
      sha: "b2",
      saved: 1,
      approved_at: 2,
      runs: 2,
      finished: 1,
      last: { at: 3, finished: false, why: "drag couldn't reach it." },
      problems: [],
    },
  ] as import("@/lib/agent").AgentScript[],
  loadScript: vi.fn(async (name: string) => ({
    name,
    sha: "a1",
    code: "def run(robot, label, pull_cm):\n    robot.say(label)\n",
  })),
  approveScript: vi.fn(async (name: string) => ({ name })),
  deleteScript: vi.fn(async (name: string) => ({ deleted: name })),
  runScript: vi.fn(async (name: string) => ({ started: name })),
  loadMemory: vi.fn(),
  addNote: vi.fn(async (topic: string, text: string) => ({ id: 2, topic, text })),
  deleteNote: vi.fn(async (id: number) => ({ deleted: id })),
  approveSkill: vi.fn(async (slug: string) => ({ slug })),
  deleteSkill: vi.fn(async (slug: string) => ({ deleted: slug })),
  deletePose: vi.fn(async (name: string) => ({ deleted: name })),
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
    loadAgentMemory: fake.loadMemory,
    addAgentNote: fake.addNote,
    deleteAgentNote: fake.deleteNote,
    approveAgentSkill: fake.approveSkill,
    deleteAgentSkill: fake.deleteSkill,
    deleteAgentPose: fake.deletePose,
    loadAgentScript: fake.loadScript,
    approveAgentScript: fake.approveScript,
    deleteAgentScript: fake.deleteScript,
    runAgentScript: fake.runScript,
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
  fake.forgetKey.mockClear()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

const KEY = { configured: true, source: "saved" as const, hint: "…1234" }
const SETTINGS = { model: "claude-opus-5-5", effort: "high" as const }
const CHOICES = {
  models: [
    { id: "claude-opus-5-5", label: "Opus 5.5" },
    { id: "claude-haiku-5-5", label: "Haiku 5.5" },
  ],
  efforts: ["low" as const, "high" as const, "xhigh" as const],
}

async function render(state: Partial<AgentState>) {
  await act(async () => root.render(<AgentPanel onClose={() => undefined} />))
  await act(async () =>
    fake.onState?.({
      items: [],
      busy: false,
      key: KEY,
      keys: null,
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
  const keyBox = (company: string) =>
    container.querySelector(`input[aria-label="${company} API key"]`) as HTMLInputElement | null

  it("asks for an Anthropic or OpenAI key first and never shows it", async () => {
    const none = { configured: false, source: null, hint: null }
    await render({
      key: { ...none, provider: "anthropic" },
      keys: {
        anthropic: { ...none, provider: "anthropic" },
        openai: { ...none, provider: "openai" },
      },
      settings: SETTINGS,
      choices: CHOICES,
    })
    expect(container.textContent).toContain("Add an Anthropic or OpenAI API key to start.")
    expect(container.textContent).toContain("Create one at console.anthropic.com.")
    expect(container.textContent).toContain("Create one at platform.openai.com.")
    expect(container.querySelector("textarea[aria-label='Message']")).toBeNull()
    const anthropic = keyBox("Anthropic")!
    const openai = keyBox("OpenAI")!
    expect(anthropic.type).toBe("password")
    expect(openai.type).toBe("password")
    expect(button("Save Anthropic key")?.disabled).toBe(true)
    await act(async () => type(anthropic, "sk-ant-api03-abcd"))
    await act(async () => button("Save Anthropic key")?.click())
    expect(fake.saveKey).toHaveBeenLastCalledWith("sk-ant-api03-abcd", "anthropic")
    expect(anthropic.value).toBe("")
    await act(async () => type(openai, "sk-proj-wxyz"))
    await act(async () => button("Save OpenAI key")?.click())
    expect(fake.saveKey).toHaveBeenLastCalledWith("sk-proj-wxyz", "openai")
    expect(openai.value).toBe("")
    // The settings don't ask for the keys a second time on the same screen.
    await act(async () => button("Settings")?.click())
    expect(container.querySelectorAll("input[type=password]")).toHaveLength(2)
  })

  it("asks for both keys when an OpenAI model has none", async () => {
    await render({ key: { configured: false, source: null, hint: null, provider: "openai" } })
    expect(container.textContent).toContain("Powered by OpenAI")
    expect(keyBox("Anthropic")).toBeTruthy()
    expect(keyBox("OpenAI")).toBeTruthy()
  })

  it("keeps both keys in the settings, each with its own save and remove", async () => {
    await render({
      settings: SETTINGS,
      choices: CHOICES,
      keys: {
        anthropic: { ...KEY, provider: "anthropic" },
        openai: { configured: false, source: null, hint: null, provider: "openai" },
      },
    })
    expect(keyBox("Anthropic")).toBeNull()
    await act(async () => button("Settings")?.click())
    const row = (provider: string) =>
      container.querySelector(`[data-testid="agent-key-${provider}"]`) as HTMLElement
    expect(row("anthropic").textContent).toContain("Saved. Ends in 1234.")
    expect(row("openai").textContent).toContain("Create one at platform.openai.com.")
    expect(button("Remove OpenAI key")).toBeUndefined()
    await act(async () => type(keyBox("OpenAI")!, "sk-proj-wxyz"))
    await act(async () => button("Save OpenAI key")?.click())
    expect(fake.saveKey).toHaveBeenCalledWith("sk-proj-wxyz", "openai")
    await act(async () => button("Remove Anthropic key")?.click())
    expect(fake.forgetKey).toHaveBeenCalledWith("anthropic")
    // What the robot refuses shows under that key's box.
    fake.saveKey.mockRejectedValueOnce(
      new Error("That is an OpenAI API key. Paste it in the OpenAI API key box.")
    )
    await act(async () => type(keyBox("Anthropic")!, "sk-proj-wxyz"))
    await act(async () => button("Save Anthropic key")?.click())
    expect(row("anthropic").textContent).toContain("That is an OpenAI API key.")
    expect(keyBox("Anthropic")!.value).toBe("sk-proj-wxyz")
  })

  it("shows a key set on the robot without offering to remove it", async () => {
    await render({
      settings: SETTINGS,
      choices: CHOICES,
      key: { configured: true, source: "environment", hint: "…9999", provider: "openai" },
      keys: {
        anthropic: { configured: false, source: null, hint: null, provider: "anthropic" },
        openai: { configured: true, source: "environment", hint: "…9999", provider: "openai" },
      },
    })
    await act(async () => button("Settings")?.click())
    expect(container.textContent).toContain("Set on the robot. Ends in 9999.")
    expect(button("Remove OpenAI key")).toBeUndefined()
  })

  it("sends a task with Enter, shows each step and offers Stop while working", async () => {
    await render({})
    const box = container.querySelector("textarea") as HTMLTextAreaElement
    await act(async () => type(box, "Pick up the glasses"))
    await act(async () =>
      box.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }))
    )
    // Opening the chat said so first: the robot loads its vision model then.
    expect(fake.sent).toEqual([{ type: "open" }, { type: "send", text: "Pick up the glasses" }])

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
    await render({ settings: SETTINGS, choices: CHOICES })
    await act(async () => button("Settings")?.click())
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

  it("shows the agent's notes and skills, and the operator changes them", async () => {
    fake.loadMemory.mockReset()
    fake.loadMemory.mockImplementation(async () => fake.memory)
    await render({})
    await act(async () => button("Memory")?.click())
    expect(fake.loadMemory).toHaveBeenCalledTimes(1)
    expect(container.querySelector("textarea[aria-label='Message']")).toBeNull()
    const skill = container.querySelector('[data-testid="agent-skill"]') as HTMLElement
    expect(skill.textContent).toContain("Box pick")
    expect(skill.textContent).toContain("Draft")
    expect(skill.textContent).toContain("1. Line up on one wall.")
    const note = container.querySelector('[data-testid="agent-note"]') as HTMLElement
    expect(note.textContent).toContain("black box")
    expect(note.textContent).toContain("Line up first.")

    await act(async () => button("Approve skill")?.click())
    expect(fake.approveSkill).toHaveBeenCalledWith("box-pick")
    expect(fake.loadMemory).toHaveBeenCalledTimes(2)
    // Deleting a skill asks once more.
    await act(async () => button("Delete skill")?.click())
    expect(fake.deleteSkill).not.toHaveBeenCalled()
    await act(async () => button("Confirm delete")?.click())
    expect(fake.deleteSkill).toHaveBeenCalledWith("box-pick")

    await act(async () => button("Delete note")?.click())
    expect(fake.deleteNote).toHaveBeenCalledWith(1)

    // A skill's routine, what a run needs, and how its runs went.
    expect(skill.textContent).toContain("Needs: object (what to pick up)")
    expect(skill.textContent).toContain("1. pick: camera overhead, object {object}")
    expect(skill.textContent).toContain("2. go_to_pose: name over the table")
    const runs = container.querySelector('[data-testid="agent-skill-runs"]') as HTMLElement
    expect(runs.textContent).toBe(
      "Ran 3 times, finished 2. Last run stopped at step 1: holding is false"
    )
    // The poses the agent keeps, which the operator deletes.
    const pose = container.querySelector('[data-testid="agent-pose"]') as HTMLElement
    expect(pose.textContent).toContain("Over the table")
    await act(async () => button("Delete pose")?.click())
    expect(fake.deletePose).toHaveBeenCalledWith("Over the table")

    const topic = container.querySelector("input[aria-label='Note topic']") as HTMLInputElement
    const text = container.querySelector("textarea[aria-label='Note text']") as HTMLTextAreaElement
    expect(button("Add note")?.disabled).toBe(true)
    await act(async () => type(topic, "glasses"))
    await act(async () => type(text, "Close across the folded arms."))
    await act(async () => button("Add note")?.click())
    expect(fake.addNote).toHaveBeenCalledWith("glasses", "Close across the folded arms.")
    expect(topic.value).toBe("")

    await act(async () => button("Back to chat")?.click())
    expect(container.querySelector("textarea[aria-label='Message']")).toBeTruthy()
  })

  it("shows scripts, approves one only after its code is shown, and runs an approved one", async () => {
    fake.loadMemory.mockReset()
    fake.loadMemory.mockImplementation(async () => ({ ...fake.memory, scripts: fake.scripts }))
    await render({})
    await act(async () => button("Memory")?.click())
    const cards = container.querySelectorAll('[data-testid="agent-script"]')
    expect(cards).toHaveLength(2)
    const draft = cards[0] as HTMLElement
    expect(draft.textContent).toContain("take_box")
    expect(draft.textContent).toContain("Draft")
    // Approve waits until the operator has the code in front of them.
    expect(button("Approve script")?.disabled).toBe(true)
    await act(async () => button("Show code")?.click())
    expect(fake.loadScript).toHaveBeenCalledWith("take_box")
    expect(draft.querySelector('[data-testid="agent-script-code"]')?.textContent).toContain(
      "robot.say(label)"
    )
    await act(async () => button("Approve script")?.click())
    expect(fake.approveScript).toHaveBeenCalledWith("take_box", "a1")

    // An approved script runs with its inputs, the default filled in.
    const approved = cards[1] as HTMLElement
    expect(approved.textContent).toContain("Ran 2 times, finished 1.")
    expect(approved.textContent).toContain("The last run stopped: drag couldn't reach it.")
    expect(button("Run script")?.disabled).toBe(true)
    const label = approved.querySelector("input[aria-label='label']") as HTMLInputElement
    const pull = approved.querySelector("input[aria-label='pull_cm']") as HTMLInputElement
    expect(pull.value).toBe("6")
    await act(async () => type(label, "Cafe Jelly Estop"))
    await act(async () => button("Run script")?.click())
    expect(fake.runScript).toHaveBeenCalledWith("tray_out", {
      label: "Cafe Jelly Estop",
      pull_cm: 6,
    })
    await act(async () => button("Delete script")?.click())
    expect(fake.deleteScript).not.toHaveBeenCalled()
  })

  it("says when the memory can't be read", async () => {
    fake.loadMemory.mockReset()
    fake.loadMemory.mockRejectedValue(new Error("Request failed (500)"))
    await render({})
    await act(async () => button("Memory")?.click())
    expect(container.textContent).toContain("Request failed (500)")
  })

  it("hides the settings until the robot sends them", async () => {
    await render({})
    expect(button("Settings")).toBeUndefined()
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
