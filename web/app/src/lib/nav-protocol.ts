/**
 * Navigation messages on the lidar socket (`/api/lidar/ws` on the panel,
 * `/lidar/ws` on the headset), section 3.5 of the Teleop plan. The server
 * side is `almond_axol/serve/nav_api.py`, which mirrors these types.
 *
 * One addition to the frozen contract: `nav-preview` takes an optional
 * `from` target, so a route can preview each leg from the stop before it.
 *
 * Kept free of React and three.js so it tests on its own.
 */

/** A place to go: a saved waypoint, or a point (metres, radians, map frame). */
export type NavTarget = { waypoint: string } | { x: number; y: number; yaw?: number }

/** Client to server. */
export type NavCommand =
  | { type: "nav-goto"; targets: NavTarget[]; loop?: boolean }
  // Older forms, still accepted.
  | { type: "nav-goto"; x: number; y: number }
  | { type: "nav-goto"; waypoint: string }
  | { type: "nav-preview"; seq: number; target: NavTarget; from?: NavTarget }
  | { type: "nav-save-waypoint"; name: string; x?: number; y?: number; yaw?: number }
  | {
      type: "nav-update-waypoint"
      name: string
      newName?: string
      x?: number
      y?: number
      yaw?: number
    }
  | { type: "nav-delete-waypoint"; name: string }
  | { type: "nav-set-pose"; x: number; y: number; yaw: number }
  | { type: "nav-clear-obstacles" }
  | { type: "nav-undo-map-change" }
  | { type: "nav-stop" }
  | { type: "nav-retry" }

/** A named place on a saved map, in metres and radians in the map frame. */
export interface NavWaypoint {
  name: string
  x: number
  y: number
  yaw: number
}

/** One stop of the route being driven: a waypoint (`name`) or a picked point (null). */
export interface NavRouteStop {
  name: string | null
  x: number
  y: number
}

/** How sure the robot is of where it is on the map. */
export interface NavLocalization {
  state: "ok" | "searching" | "lost"
  /** How well the scan matches the map, 0 to 1, when known. */
  match: number | null
}

/** The newest automatic change to the saved map. */
export interface NavMapChange {
  /** Unix seconds. */
  time: number
  /** `update` (changes saved) or `restore` (an earlier version put back). */
  kind: "update" | "restore"
  /** Map cells (5 cm squares) added and removed, for an update. */
  added?: number
  removed?: number
  /** Undo map change can put back the version from before it. */
  canUndo: boolean
}

/** Keeping the saved map up to date (the Keep maps up to date setting). */
export interface NavMapUpkeep {
  /** The latest scan was used. */
  recording: boolean
  /** Confirmed changes waiting to be saved. */
  pending: { added: number; removed: number }
  last: NavMapChange | null
  /** Saving or undoing a change now. */
  busy: boolean
  error: string | null
}

/**
 * Driving to goals on a saved map: the status's `map.nav` (server:
 * `NavApi.status`).
 */
export interface NavStatus {
  /** `idle`, `driving`, `blocked`, `arrived`, `failed`, `stopped`, `localizing` or `not localized`. */
  state: string
  /** What the robot is doing, for the operator. */
  message: string
  goal: string | null
  /** Metres left to the current stop while driving. */
  remaining: number
  /** The planned path, x and y per point, in the map frame. */
  path: number[]
  waypoints: NavWaypoint[]
  /** Obstacles that aren't on the map, which the robot plans around. */
  obstacles: number
  /** Why the robot can't drive to a goal now, or null when it can. */
  driveBlocker: string | null
  /** The last request's problem, or null. */
  error: string | null
  /** The whole route being driven (empty when not driving). */
  queue: NavRouteStop[]
  /** The route starts over after its last stop. */
  loop: boolean
  /** Index in `queue` of the stop it is going to. */
  stop: number
  /** Seconds to the current stop, or null. */
  eta: number | null
  /** Where it is blocked (map frame), while it waits. */
  blockedAt: [number, number] | null
  /** Seconds it has waited, while blocked. */
  waited: number | null
  localization: NavLocalization
  /** Keeping the map up to date, or null (off, or an older robot). */
  mapUpkeep?: NavMapUpkeep | null
}

/** The reply to a `nav-preview`, sent only to the viewer that asked. */
export interface NavPreviewReply {
  type: "nav-preview"
  seq: number | string | null
  ok: boolean
  /** x and y per point, flat, map frame. */
  path: number[]
  /** Metres. */
  length: number
  /** Seconds, or null when there is no path. */
  eta: number | null
  message: string | null
}

/** A request that couldn't run, sent only to the viewer that asked. */
export interface NavErrorReply {
  type: "nav-error"
  request: string | null
  message: string
}

export type NavReply = NavPreviewReply | NavErrorReply

/** A drive in progress, which Stop ends. */
export function navActive(nav: NavStatus | null): boolean {
  return nav !== null && (nav.state === "driving" || nav.state === "blocked")
}

function finite(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v)
}

function flatPath(raw: unknown): number[] {
  const path: number[] = []
  if (Array.isArray(raw)) {
    for (const p of raw) {
      if (Array.isArray(p) && p.length === 2 && finite(p[0]) && finite(p[1])) path.push(p[0], p[1])
    }
  }
  return path
}

const LOCALIZATION_STATES = new Set<NavLocalization["state"]>(["ok", "searching", "lost"])

/**
 * Localization from the status. An older host sends none: work it out from
 * the drive's state.
 */
function parseLocalization(raw: unknown, state: string): NavLocalization {
  if (raw && typeof raw === "object") {
    const l = raw as Record<string, unknown>
    if (LOCALIZATION_STATES.has(l.state as NavLocalization["state"]))
      return {
        state: l.state as NavLocalization["state"],
        match: finite(l.match) ? l.match : null,
      }
  }
  if (state === "localizing") return { state: "searching", match: null }
  if (state === "not localized") return { state: "lost", match: null }
  return { state: "ok", match: null }
}

export function parseNavStatus(raw: unknown): NavStatus | null {
  if (!raw || typeof raw !== "object") return null
  const n = raw as Record<string, unknown>
  const text = (v: unknown) => (typeof v === "string" && v ? v : null)
  const waypoints: NavWaypoint[] = []
  if (Array.isArray(n.waypoints)) {
    for (const w of n.waypoints) {
      if (!w || typeof w !== "object") continue
      const { name, x, y, yaw } = w as Record<string, unknown>
      if (typeof name === "string" && finite(x) && finite(y))
        waypoints.push({ name, x, y, yaw: finite(yaw) ? yaw : 0 })
    }
  }
  const queue: NavRouteStop[] = []
  if (Array.isArray(n.queue)) {
    for (const s of n.queue) {
      if (!s || typeof s !== "object") continue
      const { name, x, y } = s as Record<string, unknown>
      if (finite(x) && finite(y)) queue.push({ name: typeof name === "string" ? name : null, x, y })
    }
  }
  const blocked = n.blockedAt
  const state = typeof n.state === "string" ? n.state : "localizing"
  return {
    state,
    message: typeof n.message === "string" ? n.message : "",
    goal: text(n.goal),
    remaining: finite(n.remaining) ? n.remaining : 0,
    path: flatPath(n.path),
    waypoints,
    obstacles: finite(n.obstacles) ? n.obstacles : 0,
    driveBlocker: text(n.driveBlocker),
    error: text(n.error),
    queue,
    loop: n.loop === true,
    stop: finite(n.stop) && n.stop >= 0 ? Math.floor(n.stop) : 0,
    eta: finite(n.eta) ? n.eta : null,
    blockedAt:
      Array.isArray(blocked) && blocked.length === 2 && finite(blocked[0]) && finite(blocked[1])
        ? [blocked[0], blocked[1]]
        : null,
    waited: finite(n.waited) ? n.waited : null,
    localization: parseLocalization(n.localization, state),
  }
}

/** A `nav-preview` or `nav-error` reply, or null for any other message. */
export function parseNavReply(raw: unknown): NavReply | null {
  if (!raw || typeof raw !== "object") return null
  const m = raw as Record<string, unknown>
  if (m.type === "nav-preview") {
    const seq = finite(m.seq) || typeof m.seq === "string" ? m.seq : null
    return {
      type: "nav-preview",
      seq,
      ok: m.ok === true,
      path: flatPath(m.path),
      length: finite(m.length) ? m.length : 0,
      eta: finite(m.eta) ? m.eta : null,
      message: typeof m.message === "string" && m.message ? m.message : null,
    }
  }
  if (m.type === "nav-error") {
    return {
      type: "nav-error",
      request: typeof m.request === "string" ? m.request : null,
      message: typeof m.message === "string" ? m.message : "That didn't work.",
    }
  }
  return null
}

/**
 * Replies for this viewer, as they arrive. The lidar stream pushes them;
 * navigation controls subscribe.
 */
export class NavReplies {
  private listeners = new Set<(reply: NavReply) => void>()

  subscribe(fn: (reply: NavReply) => void): () => void {
    this.listeners.add(fn)
    return () => {
      this.listeners.delete(fn)
    }
  }

  push(reply: NavReply) {
    for (const fn of this.listeners) fn(reply)
  }
}
