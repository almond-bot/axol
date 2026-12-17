/**
 * The robot agent's chat (almond_axol/agent on the robot): Claude takes a
 * task in plain words and does it with the robot's tools, looking through
 * the cameras, moving the arms and driving to waypoints.
 *
 * One conversation lives on the robot and every open chat window shows it.
 * `/api/agent/ws` sends the conversation as items (`items` once, then each
 * new or changed `item`) and a `status` (busy, which API keys are saved,
 * and the model and effort with the choices for them); the page sends
 * `send`, `stop` and `reset`. A new model or effort is saved with
 * `PUT /api/agent/settings` and applies from the next message.
 *
 * The agent's memory (its notes, skills and poses) is read with
 * `GET /api/agent/memory`; the operator adds and deletes notes and approves
 * or deletes skills (`/api/agent/notes`, `/api/agent/skills/{slug}`).
 */
import { apiUrl, wsBaseUrl } from "@/lib/supervisor"

/** Who runs a model: Claude (Anthropic) or OpenAI. Each has its own key. */
export type AgentProvider = "anthropic" | "openai"

/** How each provider reads on the page, and where its keys come from. */
export const PROVIDERS: Record<
  AgentProvider,
  { name: string; company: string; prefix: string; console: string }
> = {
  anthropic: {
    name: "Claude",
    company: "Anthropic",
    prefix: "sk-ant-",
    console: "console.anthropic.com",
  },
  openai: { name: "OpenAI", company: "OpenAI", prefix: "sk-", console: "platform.openai.com" },
}

/** Every provider, in the order the page lists their keys. */
export const AGENT_PROVIDERS: AgentProvider[] = ["anthropic", "openai"]

export interface AgentKeyStatus {
  configured: boolean
  /** Whose key it is. */
  provider?: AgentProvider
  source: "saved" | "environment" | null
  /** The key's last four characters, for telling keys apart. */
  hint: string | null
}

export type AgentEffort = "low" | "medium" | "high" | "xhigh" | "max"

export interface AgentSettings {
  model: string
  effort: AgentEffort
}

export interface AgentChoices {
  models: { id: string; label: string; provider?: AgentProvider }[]
  efforts: AgentEffort[]
}

/** How each effort reads on the page. */
export const EFFORT_LABELS: Record<AgentEffort, string> = {
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra high",
  max: "Max",
}

interface ItemBase {
  id: number
  at: number
}

export type AgentItem =
  | (ItemBase & { kind: "user" | "assistant" | "error" | "note"; text: string })
  | (ItemBase & {
      kind: "tool"
      name: string
      label: string
      status: "running" | "done" | "failed" | "stopped"
      result?: string | null
      /** What the tool looked at, with any point it chose marked (a data URL). */
      image?: string
    })

export interface AgentState {
  items: AgentItem[]
  busy: boolean
  /** The key of the provider that runs the chosen model. */
  key: AgentKeyStatus | null
  /** Each provider's key, or null until the robot says. */
  keys?: Partial<Record<AgentProvider, AgentKeyStatus>> | null
  settings: AgentSettings | null
  choices: AgentChoices | null
  connected: boolean
}

export const IDLE_AGENT: AgentState = {
  items: [],
  busy: false,
  key: null,
  keys: null,
  settings: null,
  choices: null,
  connected: false,
}

export type AgentMessage =
  | { type: "items"; items: AgentItem[] }
  | { type: "item"; item: AgentItem }
  | {
      type: "status"
      busy: boolean
      key: AgentKeyStatus
      keys?: Partial<Record<AgentProvider, AgentKeyStatus>>
      settings?: AgentSettings
      choices?: AgentChoices
    }

/** The state after one message from the robot. */
export function applyAgentMessage(state: AgentState, msg: AgentMessage): AgentState {
  if (msg.type === "items") return { ...state, items: msg.items }
  if (msg.type === "status")
    return {
      ...state,
      busy: msg.busy,
      key: msg.key,
      keys: msg.keys ?? null,
      settings: msg.settings ?? state.settings,
      choices: msg.choices ?? state.choices,
    }
  if (msg.type === "item") {
    const i = state.items.findIndex((item) => item.id === msg.item.id)
    if (i < 0) return { ...state, items: [...state.items, msg.item] }
    const items = state.items.slice()
    items[i] = msg.item
    return { ...state, items }
  }
  return state
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), init)
  const body = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(body.error ?? `Request failed (${res.status})`)
  return body as T
}

/** Save `provider`'s API key (no provider: the robot tells whose it is). */
export const saveAgentKey = (key: string, provider?: AgentProvider) =>
  request<AgentKeyStatus>("/api/agent/key", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(provider ? { key, provider } : { key }),
  })

/** Save a new model or effort; it applies from the next message. */
export const saveAgentSettings = (change: Partial<AgentSettings>) =>
  request<AgentSettings>("/api/agent/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(change),
  })

/** Remove `provider`'s saved key (no provider: the chosen model's). */
export const forgetAgentKey = (provider?: AgentProvider) =>
  request<AgentKeyStatus>(`/api/agent/key${provider ? `?provider=${provider}` : ""}`, {
    method: "DELETE",
  })

/** `provider`'s key, from the status of every key or of the chosen model's. */
export function agentKeyOf(state: AgentState, provider: AgentProvider): AgentKeyStatus | null {
  const known = state.keys?.[provider]
  if (known) return known
  return (state.key?.provider ?? "anthropic") === provider ? state.key : null
}

/** A lesson the agent keeps between tasks, under a topic (an object, a place or a task). */
export interface AgentNote {
  id: number
  topic: string
  text: string
  author: "agent" | "operator"
  created: string
}

/**
 * A procedure the agent wrote down after a task that worked. `draft` waits
 * for the operator: a new skill, or a new version of an approved one
 * (`revised`).
 */
export interface AgentSkill {
  slug: string
  name: string
  description: string
  status: "draft" | "approved" | "revised"
  approved: string | null
  draft: string | null
  draftDescription: string | null
  created: string | null
  updated: string | null
  author: string | null
  /** The approved routine, when the skill has one. */
  routine?: AgentRoutine | null
  /** The routine of the draft that waits for the operator. */
  draftRoutine?: AgentRoutine | null
  /** How many times the routine ran, and how many of those ran to the end. */
  runs?: number
  worked?: number
  /** Where the last run stopped ("step 2: ..."), or null when it finished. */
  lastFailure?: string | null
}

/**
 * A skill's steps as tool calls, which the agent runs in order as one
 * command. `inputs` are what a run is given, by name, with what each means.
 */
export interface AgentRoutine {
  inputs: Record<string, string>
  steps: AgentRoutineStep[]
}

export interface AgentRoutineStep {
  tool: string
  args: Record<string, unknown>
  /** What the step's result must be for the run to go on. */
  expect?: Record<string, unknown>
  note?: string
}

/** An arm pose the agent keeps by name, to go back to. */
export interface AgentPose {
  name: string
  saved: string | null
  author: "agent" | "operator"
}

/**
 * A Python script the agent wrote, which the robot runs with no model in the
 * loop. It runs only once the operator approved it as it is now: `changed`
 * means it was edited after approval and needs approving again.
 */
export interface AgentScript {
  name: string
  description: string
  inputs: Record<string, string>
  defaults: Record<string, unknown>
  status: "draft" | "approved" | "changed"
  /** SHA-256 of the code: approval is for exactly these contents. */
  sha: string
  saved: number | null
  approved_at: number | null
  runs: number
  finished: number
  last: { at: number; finished: boolean; why?: string | null; calls?: number } | null
  /** What keeps it from running, from the robot's check (empty: nothing). */
  problems: string[]
  /** The code, when one script is loaded. */
  code?: string
}

export interface AgentMemory {
  notes: AgentNote[]
  skills: AgentSkill[]
  poses?: AgentPose[]
  scripts?: AgentScript[]
}

export const loadAgentMemory = () => request<AgentMemory>("/api/agent/memory")

export const addAgentNote = (topic: string, text: string) =>
  request<AgentNote>("/api/agent/notes", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic, text }),
  })

export const deleteAgentNote = (id: number) =>
  request<{ deleted: number }>(`/api/agent/notes/${id}`, { method: "DELETE" })

export const approveAgentSkill = (slug: string) =>
  request<AgentSkill>(`/api/agent/skills/${encodeURIComponent(slug)}/approve`, { method: "POST" })

export const deleteAgentSkill = (slug: string) =>
  request<{ deleted: string }>(`/api/agent/skills/${encodeURIComponent(slug)}`, {
    method: "DELETE",
  })

export const loadAgentScript = (name: string) =>
  request<AgentScript>(`/api/agent/scripts/${encodeURIComponent(name)}`)

/** Approve `name` as the operator read it (`sha`): it fails if it changed. */
export const approveAgentScript = (name: string, sha: string) =>
  request<AgentScript>(`/api/agent/scripts/${encodeURIComponent(name)}/approve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sha }),
  })

export const deleteAgentScript = (name: string) =>
  request<{ deleted: string }>(`/api/agent/scripts/${encodeURIComponent(name)}`, {
    method: "DELETE",
  })

/** Start an approved script; its steps show in the chat, and Stop ends it. */
export const runAgentScript = (name: string, inputs: Record<string, unknown>) =>
  request<{ started: string }>(`/api/agent/scripts/${encodeURIComponent(name)}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ inputs }),
  })

/** An input's value as typed: a number when it reads as one, else the text. */
export function scriptInputValue(text: string): unknown {
  const trimmed = text.trim()
  if (trimmed !== "" && Number.isFinite(Number(trimmed))) return Number(trimmed)
  if (trimmed === "true" || trimmed === "false") return trimmed === "true"
  return text
}

export const deleteAgentPose = (name: string) =>
  request<{ deleted: string }>(`/api/agent/poses/${encodeURIComponent(name)}`, {
    method: "DELETE",
  })

/** One step of a routine as a line: the tool and what it is given. */
export function routineStepText(step: AgentRoutineStep): string {
  const args = Object.entries(step.args ?? {})
    .map(([key, value]) => `${key} ${typeof value === "string" ? value : JSON.stringify(value)}`)
    .join(", ")
  return args ? `${step.tool}: ${args}` : step.tool
}

/** How long to wait before connecting again after the socket drops (ms). */
export const AGENT_RETRY_MS = 1500

/** The chat's socket: reconnects until closed, and reports each new state. */
export class AgentSocket {
  private ws: WebSocket | null = null
  private closed = false
  private timer: ReturnType<typeof setTimeout> | null = null
  private state: AgentState = IDLE_AGENT
  private readonly onState: (state: AgentState) => void
  private readonly open: (url: string) => WebSocket

  constructor(
    onState: (state: AgentState) => void,
    open: (url: string) => WebSocket = (url) => new WebSocket(url)
  ) {
    this.onState = onState
    this.open = open
    this.connect()
  }

  private set(state: AgentState) {
    this.state = state
    this.onState(state)
  }

  private connect() {
    if (this.closed) return
    const ws = this.open(`${wsBaseUrl()}/api/agent/ws`)
    this.ws = ws
    ws.onopen = () => this.set({ ...this.state, connected: true })
    ws.onmessage = (event) => {
      try {
        this.set(applyAgentMessage(this.state, JSON.parse(String(event.data))))
      } catch {
        // A message the page doesn't know: skip it.
      }
    }
    ws.onclose = () => {
      if (this.ws !== ws) return
      this.ws = null
      this.set({ ...this.state, connected: false })
      if (!this.closed) this.timer = setTimeout(() => this.connect(), AGENT_RETRY_MS)
    }
  }

  /** Send a request; false when the robot isn't connected. */
  send(
    message:
      | { type: "send"; text: string }
      | { type: "stop" }
      | { type: "reset" }
      | { type: "open" }
  ): boolean {
    const ws = this.ws
    if (!ws || ws.readyState !== WebSocket.OPEN) return false
    ws.send(JSON.stringify(message))
    return true
  }

  close() {
    this.closed = true
    if (this.timer) clearTimeout(this.timer)
    const ws = this.ws
    this.ws = null
    ws?.close()
  }
}
