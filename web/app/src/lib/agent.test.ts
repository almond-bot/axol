import { afterEach, describe, expect, it, vi } from "vitest"

vi.mock("@/lib/supervisor", () => ({
  apiUrl: (path: string) => path,
  wsBaseUrl: () => "ws://robot",
}))

import { AGENT_RETRY_MS, AgentSocket, IDLE_AGENT, applyAgentMessage, type AgentItem } from "./agent"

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
