/**
 * The Agent page's client for `axol serve`'s /api/agent routes, and the
 * reducer that keeps a chat's items in step with its WebSocket.
 */

import { ApiRequestError, apiUrl, wsBaseUrl, type AxolModel } from "@/lib/supervisor"

export type AgentMode = "sim" | "robot"
export type ChatStatus = "idle" | "running" | "waiting" | "stopping"

export interface ChatState {
  id: string
  title: string
  mode: AgentMode
  model: string
  effort: string
  approvals: "ask" | "auto"
  status: ChatStatus
  error: string | null
  waitingFor: string | null
  usage: { input: number; output: number; cacheRead: number; cacheWrite: number }
  allowedTools: string[]
  created: number
  updated: number
}

export interface ChatSummary {
  id: string
  title: string
  mode: AgentMode
  status: ChatStatus
  created: number
  updated: number
  turns: number
}

export type ToolStatus =
  | "pending"
  | "approval"
  | "running"
  | "done"
  | "error"
  | "declined"
  | "skipped"

export type ChatItem =
  | { id: string; kind: "user"; text: string; at: number }
  | { id: string; kind: "text"; text: string; at: number; stopped?: boolean }
  | { id: string; kind: "thinking"; text: string; at: number; stopped?: boolean }
  | { id: string; kind: "notice"; level: "info" | "warn" | "error"; text: string; at: number }
  | {
      id: string
      kind: "tool"
      name: string
      group: string
      effect: string
      input: Record<string, unknown> | null
      inputText?: string
      status: ToolStatus
      output?: string
      progress?: string
      images?: string[]
      data?: unknown
      duration?: number
      at: number
    }

export type ToolItem = Extract<ChatItem, { kind: "tool" }>

export interface SimConfig {
  model: AxolModel
  gripper: "parallel" | "parcel"
  jelly: "standard" | "parcel"
  world: string
}

export interface AgentStatus {
  config: { model: string; effort: string; sim: SimConfig }
  models: string[]
  efforts: string[]
  key: { saved: boolean; environment: boolean; source: string | null; hint: string | null }
  sim: {
    running: boolean
    starting: boolean
    error: string | null
    config: SimConfig
    info?: { cameras: string[]; base: boolean; lift: boolean; lidar: boolean; world: string } | null
  }
  robot: {
    /** The agent has the real robot on: the arms hold and the cameras are open. */
    on: boolean
    state: "off" | "starting" | "on" | "stopping"
    message?: string
    /** What keeps the robot from turning on (a running operation, a lockout). */
    busy?: string
    /** Why the robot last failed to turn on, or turned off by itself. */
    error?: string
    arms?: boolean
    base?: boolean
    lift?: boolean
    cameras?: { open: boolean; error: string | null; depth: boolean }
  }
  running: string | null
  pluginErrors: { source: string; error: string }[]
}

export interface ToolInfo {
  name: string
  description: string
  group: string
  effect: string
  modes: AgentMode[]
  source: string
  external: boolean
}

export interface SkillInfo {
  name: string
  summary: string
  /** A starter skill that ships with Axol (saving one makes your own copy). */
  builtin?: boolean
  runs?: Partial<Record<AgentMode, number>>
  worked?: Partial<Record<AgentMode, number>>
  lastRun?: { mode: AgentMode; ok: boolean; at: number; summary: string }
  updated?: number
}

export interface WorldInfo {
  name: string
  source: string
  description: string
}

export interface ConnectorInfo {
  id: string
  kind: "bambu" | "http" | "mcp"
  name: string
  enabled: boolean
  settings: Record<string, unknown>
  status?: { ok: boolean; message: string; at: number } | null
}

export interface Parcel {
  id: string
  tracking: string
  carrier: string | null
  trackingUrl: string | null
  description: string
  status: string
  location: string
  updated: number
}

export interface MemoryFile {
  path: string
  size: number
  modified: number
}

// -- requests ---------------------------------------------------------------------

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), {
    ...init,
    headers: init?.body ? { "Content-Type": "application/json", ...init.headers } : init?.headers,
  })
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    const message = (body as { error?: string } | null)?.error ?? `HTTP ${res.status}`
    throw new ApiRequestError(message, res.status)
  }
  if (body === null) throw new Error("This address is not a Host Computer. Check the address.")
  return body as T
}

const send = <T>(method: string, path: string, body?: unknown) =>
  call<T>(path, { method, body: body === undefined ? undefined : JSON.stringify(body) })

export const agentApi = {
  status: () => call<AgentStatus>("/api/agent/status"),
  setConfig: (values: Partial<{ model: string; effort: string; sim: Partial<SimConfig> }>) =>
    send<AgentStatus["config"]>("PUT", "/api/agent/config", values),
  setKey: (key: string | null) => send<AgentStatus["key"]>("PUT", "/api/agent/key", { key }),
  testKey: () => send<{ ok: boolean; message: string }>("POST", "/api/agent/key/test"),
  stopAll: () => send<{ stopped: boolean }>("POST", "/api/agent/stop"),
  turnOffRobot: () => send<AgentStatus["robot"]>("POST", "/api/agent/robot/off"),
  tools: () =>
    call<{ tools: ToolInfo[]; pluginErrors: AgentStatus["pluginErrors"] }>("/api/agent/tools"),

  chats: () => call<ChatSummary[]>("/api/agent/sessions"),
  newChat: (mode: AgentMode) => send<ChatState>("POST", "/api/agent/sessions", { mode }),
  chat: (id: string) => call<{ state: ChatState; items: ChatItem[] }>(`/api/agent/sessions/${id}`),
  patchChat: (
    id: string,
    values: Partial<Pick<ChatState, "mode" | "model" | "effort" | "approvals" | "title">>
  ) => send<ChatState>("PATCH", `/api/agent/sessions/${id}`, values),
  deleteChat: (id: string) => send<{ deleted: boolean }>("DELETE", `/api/agent/sessions/${id}`),
  sendMessage: (id: string, text: string) =>
    send<ChatState>("POST", `/api/agent/sessions/${id}/messages`, { text }),
  stopChat: (id: string) => send<ChatState>("POST", `/api/agent/sessions/${id}/stop`),
  answer: (id: string, toolId: string, approved: boolean, note = "", always = false) =>
    send<ChatState>("POST", `/api/agent/sessions/${id}/approval`, {
      toolId,
      approved,
      note,
      always,
    }),

  startSim: () => send<AgentStatus["sim"]>("POST", "/api/agent/sim/start"),
  loadWorld: (name: string) => send<unknown>("POST", "/api/agent/sim/world", { name }),
  simRest: () => send<unknown>("POST", "/api/agent/sim/rest"),

  skills: () => call<SkillInfo[]>("/api/agent/skills"),
  skill: (name: string) => call<{ name: string; code: string }>(`/api/agent/skills/${name}`),
  saveSkill: (name: string, code: string) =>
    send<unknown>("PUT", `/api/agent/skills/${name}`, { code }),
  deleteSkill: (name: string) => send<unknown>("DELETE", `/api/agent/skills/${name}`),

  worlds: () => call<WorldInfo[]>("/api/agent/worlds"),
  deleteWorld: (name: string) => send<unknown>("DELETE", `/api/agent/worlds/${name}`),
  worldFromMap: (map: string) =>
    send<{ world: string; blocks: number }>("POST", "/api/agent/worlds/from-map", { map }),
  maps: () => call<{ maps: string[] }>("/api/agent/maps"),

  memory: () => call<MemoryFile[]>("/api/agent/memory"),
  memoryFile: (path: string) =>
    call<{ path: string; text: string }>(`/api/agent/memory/file?path=${encodeURIComponent(path)}`),
  deleteMemory: (path: string) =>
    send<unknown>("DELETE", `/api/agent/memory/file?path=${encodeURIComponent(path)}`),

  connectors: () =>
    call<{
      connectors: ConnectorInfo[]
      parcels: { providerUrl: string; providerHeaders: Record<string, string> }
    }>("/api/agent/connectors"),
  saveConnector: (c: Omit<ConnectorInfo, "status">) =>
    send<unknown>("PUT", `/api/agent/connectors/${c.id}`, c),
  deleteConnector: (id: string) => send<unknown>("DELETE", `/api/agent/connectors/${id}`),
  testConnector: (id: string) =>
    send<{ ok: boolean; message: string }>("POST", `/api/agent/connectors/${id}/test`),
  saveParcelSettings: (values: { providerUrl: string; providerHeaders: Record<string, string> }) =>
    send<unknown>("PUT", "/api/agent/parcels/settings", values),
  parcels: () => call<Parcel[]>("/api/agent/parcels"),
  deleteParcel: (id: string) => send<unknown>("DELETE", `/api/agent/parcels/${id}`),
}

export const imageUrl = (name: string) => apiUrl(`/api/agent/images/${name}`)
export const simCameraUrl = (camera: string, tick: number) =>
  apiUrl(`/api/agent/sim/camera/${camera}?t=${tick}`)
export const chatSocketUrl = (id: string) => `${wsBaseUrl()}/api/agent/sessions/${id}/ws`
export const simSocketUrl = () => `${wsBaseUrl()}/api/agent/sim/ws`

// -- the chat's live state ---------------------------------------------------------

export interface ChatView {
  state: ChatState | null
  items: ChatItem[]
}

export type ChatEvent =
  | { op: "snapshot"; state: ChatState; items: ChatItem[] }
  | { op: "item"; item: ChatItem }
  | { op: "delta"; id: string; field: string; text: string }
  | { op: "state"; state: ChatState }
  | { op: "error"; error: string }

/** Apply one WebSocket event to a chat view. */
export function chatReducer(view: ChatView, event: ChatEvent): ChatView {
  switch (event.op) {
    case "snapshot":
      return { state: event.state, items: event.items }
    case "state":
      return { ...view, state: event.state }
    case "item": {
      const i = view.items.findIndex((it) => it.id === event.item.id)
      if (i < 0) return { ...view, items: [...view.items, event.item] }
      const items = view.items.slice()
      items[i] = event.item
      return { ...view, items }
    }
    case "delta": {
      const i = view.items.findIndex((it) => it.id === event.id)
      if (i < 0) return view
      const items = view.items.slice()
      const item = items[i] as Record<string, unknown>
      items[i] = {
        ...item,
        [event.field]: `${(item[event.field] as string) ?? ""}${event.text}`,
      } as ChatItem
      return { ...view, items }
    }
    default:
      return view
  }
}

/** Display names for the models the agent can use. */
export const MODEL_LABELS: Record<string, string> = {
  "claude-opus-5-5": "Claude Opus 5.5",
  "claude-sonnet-5-5": "Claude Sonnet 5.5",
  "claude-haiku-5-5": "Claude Haiku 5.5",
}

// -- what the page says about tools ------------------------------------------------------

const TOOL_LABELS: Record<string, string> = {
  robot_info: "Read robot info",
  robot_state: "Read robot state",
  robot_enable: "Turn on robot",
  robot_disable: "Turn off robot",
  scene_obstacles: "Find obstacles",
  wait: "Wait",
  stop: "Stop motion",
  arm_move_to: "Move arm",
  arm_move_by: "Nudge arm",
  arm_move_joints: "Move arm joints",
  arms_rest: "Arms to rest",
  gripper_set: "Set gripper",
  arm_check_reach: "Check reach",
  base_drive: "Drive base",
  base_move: "Move base",
  base_go_to: "Drive to pose",
  lift_set: "Set lift",
  camera_capture: "Take picture",
  camera_point: "Locate pixels",
  camera_find_color: "Find color",
  lidar_scan: "Lidar scan",
  sim_world: "Read sim world",
  sim_object_pose: "Check object pose",
  sim_add_object: "Add object",
  sim_move_object: "Move object",
  sim_remove_object: "Remove object",
  sim_load_world: "Load world",
  sim_save_world: "Save world",
  sim_set_robot_pose: "Place robot",
  worlds_list: "List worlds",
  maps_list: "List maps",
  sim_world_from_map: "Build world from map",
  settings_find: "Find settings",
  settings_set: "Change settings",
  python_run: "Run Python",
  skill_list: "List skills",
  skill_read: "Read skill",
  skill_save: "Save skill",
  skill_run: "Run skill",
  skill_delete: "Delete skill",
  parcel_list: "Read parcel log",
  parcel_add: "Log parcel",
  parcel_update: "Update parcel",
  parcel_track: "Track parcel",
  printer_list: "List printers",
  printer_status: "Printer status",
  printer_control: "Control printer",
  web_get: "Read web service",
  web_send: "Send to web service",
  memory: "Memory",
}

export function toolLabel(name: string): string {
  if (TOOL_LABELS[name]) return TOOL_LABELS[name]
  const words = name.replace(/_/g, " ").trim()
  return words.charAt(0).toUpperCase() + words.slice(1)
}

const fmt = (v: unknown) =>
  typeof v === "number" ? (Math.round(v * 1000) / 1000).toString() : String(v)
const vec = (v: unknown) => (Array.isArray(v) ? `(${v.map(fmt).join(", ")})` : "")

/** The first line of a docstring or comment in some code, else its size. */
export function codeSummary(code: string): string {
  const lines = code.split("\n")
  for (const raw of lines) {
    const line = raw
      .trim()
      .replace(/^("""|'''|#)\s*/, "")
      .replace(/("""|''')$/, "")
      .trim()
    if (line) {
      if (/^(import|from|def|class)\b/.test(raw.trim()) || /[=(]/.test(line)) break
      return line
    }
  }
  const n = lines.filter((l) => l.trim()).length
  return `${n} ${n === 1 ? "line" : "lines"}`
}

/** A one-line summary of a tool call's input. */
export function toolSummary(name: string, input: Record<string, unknown> | null): string {
  if (!input) return ""
  const i = input
  switch (name) {
    case "arm_move_to": {
      const orient = i.orientation === "top_down" ? ", pointing down" : ""
      return `${i.arm} arm to ${vec(i.position)}${orient}`
    }
    case "arm_move_by": {
      const parts = (["dx", "dy", "dz"] as const)
        .filter((k) => typeof i[k] === "number" && i[k] !== 0)
        .map((k) => `${k} ${fmt(i[k])} m`)
      return `${i.arm} arm ${parts.join(", ") || "in place"}`
    }
    case "arm_move_joints":
    case "arm_check_reach":
      return `${i.arm} arm ${vec(i.position) || ""}`.trim()
    case "gripper_set": {
      const o = Number(i.opening)
      const word = o <= 0.02 ? "close" : o >= 0.98 ? "open" : `${Math.round(o * 100)}% open`
      return `${i.arm} gripper, ${word}`
    }
    case "base_drive":
      return `${fmt(i.vx ?? 0)} m/s forward for ${fmt(i.seconds)} s`
    case "base_move": {
      const bits = []
      if (i.forward) bits.push(`${fmt(i.forward)} m forward`)
      if (i.left) bits.push(`${fmt(i.left)} m left`)
      if (i.turn_deg) bits.push(`turn ${fmt(i.turn_deg)}°`)
      return bits.join(", ")
    }
    case "base_go_to":
      return `to (${fmt(i.x)}, ${fmt(i.y)})`
    case "lift_set":
      return `${Math.round(Number(i.raised) * 100)}% raised`
    case "camera_capture":
    case "camera_point":
      return `${String(i.camera ?? "overhead").replace("_", " ")} camera`
    case "camera_find_color":
      return `${i.color ?? vec(i.rgb)} on the ${String(i.camera ?? "overhead").replace("_", " ")} camera`
    case "sim_add_object":
    case "sim_move_object":
    case "sim_remove_object":
    case "sim_object_pose":
      return String(i.name ?? "")
    case "sim_load_world":
    case "sim_save_world":
      return String(i.name ?? "")
    case "skill_save":
    case "skill_read":
    case "skill_delete":
      return String(i.name ?? "")
    case "settings_find":
      return String(i.query ?? "")
    case "settings_set":
      return Object.keys((i.values as Record<string, unknown>) ?? {}).join(", ")
    case "memory":
      return `${i.command ?? ""} ${i.path ?? i.old_path ?? ""}`.trim()
    case "printer_status":
    case "printer_control":
      return `${i.printer}${i.action ? `, ${String(i.action).replace("_", " ")}` : ""}`
    case "parcel_add":
    case "parcel_track":
    case "parcel_update":
      return String(i.tracking ?? i.parcel ?? "")
    case "web_get":
    case "web_send":
      return `${i.method ?? "GET"} ${i.service}${i.path ?? ""}`
    case "wait":
      return `${fmt(i.seconds)} s`
    case "python_run":
      return codeSummary(String(i.code ?? ""))
    case "skill_run": {
      const args = Object.entries((i.args as Record<string, unknown>) ?? {})
        .map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)
        .join(", ")
      return args ? `${i.name}(${args})` : String(i.name ?? "")
    }
    default:
      return ""
  }
}

/** Tool groups, in the order the Tools tab lists them. */
export const TOOL_GROUPS: Record<string, string> = {
  system: "Robot",
  arms: "Arms and grippers",
  base: "Base and lift",
  perception: "Cameras and lidar",
  sim: "Simulation",
  settings: "Settings",
  code: "Code",
  skills: "Skills",
  parcels: "Parcels",
  connectors: "Connected services",
  plugins: "Plugins",
}
