import { afterEach, describe, expect, it, vi } from "vitest"

vi.mock("@/lib/supervisor", () => ({
  apiUrl: (path: string) => path,
  wsBaseUrl: () => "ws://robot",
}))

import {
  AGENT_RETRY_MS,
  AgentSocket,
  IDLE_AGENT,
  addAgentNote,
  agentKeyOf,
  applyAgentMessage,
  approveAgentSkill,
  deleteAgentNote,
  deleteAgentPose,
  deleteAgentSkill,
  forgetAgentKey,
  loadAgentMemory,
  routineStepText,
  saveAgentKey,
  type AgentItem,
} from "./agent"

const user = (id: number, text: string): AgentItem => ({ id, at: 0, kind: "user", text })
const tool = (id: number, status: "running" | "done"): AgentItem => ({
  id,
  at: 0,
  kind: "tool",
  name: "mcp__axol__look",
  label: "Looking through the overhead camera",
  status,
})

describe("applyAgentMessage", () => {
  it("replaces the list, adds new items and updates changed ones in place", () => {
    let s = applyAgentMessage(IDLE_AGENT, { type: "items", items: [user(1, "hi")] })
    s = applyAgentMessage(s, { type: "item", item: tool(2, "running") })
    s = applyAgentMessage(s, { type: "item", item: tool(2, "done") })
    expect(s.items.map((i) => i.id)).toEqual([1, 2])
    expect(s.items[1]).toMatchObject({ status: "done" })
    s = applyAgentMessage(s, {
      type: "status",
      busy: true,
      key: { configured: true, source: "saved", hint: "…1234" },
    })
    expect(s.busy).toBe(true)
    expect(s.key?.hint).toBe("…1234")
    expect(applyAgentMessage(s, { type: "items", items: [] }).items).toEqual([])
  })

  it("keeps each provider's key from the status", () => {
    const none = { configured: false, source: null, hint: null }
    const saved = { configured: true, source: "saved" as const, hint: "…1234" }
    const s = applyAgentMessage(IDLE_AGENT, {
      type: "status",
      busy: false,
      key: { ...none, provider: "anthropic" },
      keys: {
        anthropic: { ...none, provider: "anthropic" },
        openai: { ...saved, provider: "openai" },
      },
    })
    expect(agentKeyOf(s, "anthropic")?.configured).toBe(false)
    expect(agentKeyOf(s, "openai")?.hint).toBe("…1234")
    // A status with the chosen model's key only: that key, and no word on the other.
    const old = applyAgentMessage(s, { type: "status", busy: false, key: saved })
    expect(old.keys).toBeNull()
    expect(agentKeyOf(old, "anthropic")).toEqual(saved)
    expect(agentKeyOf(old, "openai")).toBeNull()
  })

  it("keeps the model and effort from the status", () => {
    const key = { configured: true, source: "saved" as const, hint: "…1234" }
    const choices = {
      models: [{ id: "claude-opus-5-5", label: "Opus 5.5" }],
      efforts: ["low" as const, "high" as const],
    }
    let s = applyAgentMessage(IDLE_AGENT, {
      type: "status",
      busy: false,
      key,
      settings: { model: "claude-opus-5-5", effort: "high" },
      choices,
    })
    expect(s.settings).toEqual({ model: "claude-opus-5-5", effort: "high" })
    // A status without them (an older robot) leaves them as they were.
    s = applyAgentMessage(s, { type: "status", busy: true, key })
    expect(s.settings?.effort).toBe("high")
    expect(s.choices).toEqual(choices)
  })
})

class FakeWs {
  static OPEN = 1
  readyState = 0
  sent: string[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  readonly url: string
  constructor(url: string) {
    this.url = url
  }
  send(data: string) {
    this.sent.push(data)
  }
  close() {
    this.readyState = 3
    this.onclose?.()
  }
  openNow() {
    this.readyState = 1
    this.onopen?.()
  }
}

describe("AgentSocket", () => {
  afterEach(() => vi.useRealTimers())

  it("streams state, sends requests while open and reconnects after a drop", () => {
    vi.useFakeTimers()
    vi.stubGlobal("WebSocket", FakeWs)
    const sockets: FakeWs[] = []
    const states: boolean[] = []
    const s = new AgentSocket(
      (state) => states.push(state.connected),
      (url) => {
        const ws = new FakeWs(url)
        sockets.push(ws)
        return ws as unknown as WebSocket
      }
    )
    expect(sockets[0].url).toBe("ws://robot/api/agent/ws")
    expect(s.send({ type: "stop" })).toBe(false)
    sockets[0].openNow()
    sockets[0].onmessage?.({ data: JSON.stringify({ type: "items", items: [user(1, "hi")] }) })
    sockets[0].onmessage?.({ data: "not json" })
    expect(s.send({ type: "send", text: "go" })).toBe(true)
    expect(JSON.parse(sockets[0].sent[0])).toEqual({ type: "send", text: "go" })
    sockets[0].close()
    expect(states.at(-1)).toBe(false)
    vi.advanceTimersByTime(AGENT_RETRY_MS)
    expect(sockets).toHaveLength(2)
    s.close()
    vi.advanceTimersByTime(AGENT_RETRY_MS * 2)
    expect(sockets).toHaveLength(2)
    vi.unstubAllGlobals()
  })
})

describe("the agent's API keys", () => {
  afterEach(() => vi.unstubAllGlobals())

  it("saves and removes one provider's key, and says what the robot refused", async () => {
    const calls: [string, RequestInit | undefined][] = []
    let reply = new Response(JSON.stringify({ configured: true }), { status: 200 })
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        calls.push([url, init])
        return reply.clone()
      })
    )
    await saveAgentKey("sk-proj-wxyz", "openai")
    await saveAgentKey("sk-ant-api03-abcd")
    await forgetAgentKey("anthropic")
    await forgetAgentKey()
    expect(calls.map(([url, init]) => [init?.method, url, init?.body])).toEqual([
      ["PUT", "/api/agent/key", JSON.stringify({ key: "sk-proj-wxyz", provider: "openai" })],
      ["PUT", "/api/agent/key", JSON.stringify({ key: "sk-ant-api03-abcd" })],
      ["DELETE", "/api/agent/key?provider=anthropic", undefined],
      ["DELETE", "/api/agent/key", undefined],
    ])
    reply = new Response(JSON.stringify({ error: "That is an OpenAI API key." }), { status: 422 })
    await expect(saveAgentKey("sk-proj-wxyz", "anthropic")).rejects.toThrow(
      "That is an OpenAI API key."
    )
  })
})

describe("the agent's memory", () => {
  afterEach(() => vi.unstubAllGlobals())

  it("reads, adds, approves and deletes through the robot's API", async () => {
    const calls: [string, RequestInit | undefined][] = []
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        calls.push([url, init])
        return new Response(JSON.stringify({ notes: [], skills: [] }), { status: 200 })
      })
    )
    expect(await loadAgentMemory()).toEqual({ notes: [], skills: [] })
    await addAgentNote("glasses", "Fold them.")
    await deleteAgentNote(3)
    await approveAgentSkill("box pick")
    await deleteAgentSkill("box-pick")
    await deleteAgentPose("over the table")
    expect(calls.map(([url, init]) => [init?.method ?? "GET", url])).toEqual([
      ["GET", "/api/agent/memory"],
      ["PUT", "/api/agent/notes"],
      ["DELETE", "/api/agent/notes/3"],
      ["POST", "/api/agent/skills/box%20pick/approve"],
      ["DELETE", "/api/agent/skills/box-pick"],
      ["DELETE", "/api/agent/poses/over%20the%20table"],
    ])
    // A routine's step reads as its tool and what it is given.
    expect(
      routineStepText({ tool: "pick", args: { camera: "overhead", object: "{object}" } })
    ).toBe("pick: camera overhead, object {object}")
    expect(routineStepText({ tool: "set_lift", args: { percent: 40 } })).toBe(
      "set_lift: percent 40"
    )
    expect(routineStepText({ tool: "go_to_rest", args: {} })).toBe("go_to_rest")
    expect(JSON.parse(String(calls[1][1]?.body))).toEqual({ topic: "glasses", text: "Fold them." })
  })

  it("passes on the robot's reason when a change is refused", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async () =>
          new Response(JSON.stringify({ error: "Give the note a topic." }), { status: 422 })
      )
    )
    await expect(addAgentNote("", "x")).rejects.toThrow("Give the note a topic.")
  })
})
