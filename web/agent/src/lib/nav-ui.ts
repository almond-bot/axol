/**
 * Plain helpers behind the navigation controls (`components/nav/*`): words
 * for each state, default names, undo, and route edits. Kept free of React
 * so they test on their own.
 */
import { type NavCommand, type NavStatus, type NavWaypoint } from "@/lib/nav-protocol"

/** A status with nothing going on, for controls shown before a map has one. */
export const IDLE_NAV: NavStatus = {
  state: "localizing",
  message: "",
  goal: null,
  remaining: 0,
  path: [],
  waypoints: [],
  obstacles: 0,
  driveBlocker: null,
  error: null,
  queue: [],
  loop: false,
  stop: 0,
  eta: null,
  blockedAt: null,
  waited: null,
  localization: { state: "searching", match: null },
}

/** What a click or drag on the map does. */
export type NavTool = "select" | "go-here" | "add-waypoint"

/** A spot being placed on the map: press to place it, drag to set the heading. */
export interface NavDraft {
  x: number
  y: number
  /** Null until dragged. */
  yaw: number | null
}

/** The next free default name: "Waypoint 1", "Waypoint 2", ... */
export function nextWaypointName(names: readonly string[]): string {
  const taken = new Set(names)
  for (let i = 1; ; i++) {
    const name = `Waypoint ${i}`
    if (!taken.has(name)) return name
  }
}

/** Metres, for the operator. */
export function formatDistance(m: number): string {
  if (!Number.isFinite(m) || m <= 0) return "0 m"
  if (m < 10) return `${m.toFixed(1)} m`
  return `${Math.round(m)} m`
}

/** About how long, for the operator. */
export function formatDuration(s: number | null): string | null {
  if (s === null || !Number.isFinite(s) || s < 0) return null
  if (s < 5) return "a few seconds"
  if (s < 60) return `about ${Math.round(s / 5) * 5} s`
  const min = Math.round(s / 60)
  return `about ${min} min`
}

/** A path's length and time, as one line ("6.3 m, about 30 s"). */
export function pathSummary(length: number, eta: number | null): string {
  const time = formatDuration(eta)
  return time ? `${formatDistance(length)}, ${time}` : formatDistance(length)
}

/** The heading (rad) from a press to where the drag is now. Null for a short drag. */
export function dragHeading(from: { x: number; y: number }, to: { x: number; y: number }) {
  const dx = to.x - from.x
  const dy = to.y - from.y
  return Math.hypot(dx, dy) < 0.08 ? null : Math.atan2(dy, dx)
}

export type Tone = "ok" | "wait" | "bad"

/**
 * Where the robot is on the map, in plain words. `looking`: it isn't found, and
 * the robot keeps looking by itself.
 */
export function localizationView(nav: NavStatus): {
  text: string
  tone: Tone
  looking: boolean
  detail: string | null
} {
  const { state, match } = nav.localization
  // While the robot moves to find itself, how far it got; after, why it stopped.
  const detail =
    nav.finding || nav.message.startsWith("Couldn't find the robot") ? nav.message || null : null
  if (state === "lost")
    return { text: "Lost the robot on the map. Still looking…", tone: "bad", looking: true, detail }
  if (state === "searching")
    return { text: "Finding the robot on the map…", tone: "wait", looking: true, detail }
  const quality = match === null ? "" : `, ${Math.round(match * 100)}% match`
  return { text: `On the map${quality}`, tone: "ok", looking: false, detail: null }
}

/** The name of a route stop, for the operator. */
export function stopName(stop: { name: string | null } | undefined): string {
  return stop?.name ?? "the picked spot"
}

/** The progress card's lines while going somewhere, or null when idle. */
export function progressView(nav: NavStatus): {
  title: string
  detail: string | null
  stops: string | null
  tone: Tone
} | null {
  const route = nav.queue
  const where = route.length ? stopName(route[nav.stop]) : (nav.goal ?? "the goal")
  const stops =
    route.length > 1
      ? `Stop ${nav.stop + 1} of ${route.length}${nav.loop ? ", repeats" : ""}`
      : nav.loop
        ? "Repeats"
        : null
  if (nav.state === "driving") {
    const time = formatDuration(nav.eta)
    const left = nav.remaining > 0 ? `${formatDistance(nav.remaining)} left` : null
    return {
      title: `Going to ${where}`,
      detail: [left, time ? `${time}` : null].filter(Boolean).join(", ") || null,
      stops,
      tone: "ok",
    }
  }
  if (nav.state === "blocked") {
    const waited = nav.waited === null ? "" : ` for ${Math.round(nav.waited)} s`
    return {
      title: `Waiting${waited}: something is in the way`,
      detail: "Marked in red on the map. Move it, or press Retry to look for another way.",
      stops,
      tone: "wait",
    }
  }
  if (nav.state === "failed") return { title: nav.message, detail: null, stops: null, tone: "bad" }
  if (nav.state === "arrived") return { title: nav.message, detail: null, stops: null, tone: "ok" }
  return null
}

/** An edit that Undo can reverse. */
export type NavEdit =
  | { kind: "add"; name: string }
  | { kind: "delete"; waypoint: NavWaypoint }
  | { kind: "move"; name: string; before: { x: number; y: number; yaw: number } }
  | { kind: "rename"; from: string; to: string }

/** What the Undo button says. */
export function editLabel(edit: NavEdit): string {
  switch (edit.kind) {
    case "add":
      return `Added ${edit.name}`
    case "delete":
      return `Deleted ${edit.waypoint.name}`
    case "move":
      return `Moved ${edit.name}`
    case "rename":
      return `Renamed ${edit.from} to ${edit.to}`
  }
}

/** The request that reverses an edit. */
export function undoCommand(edit: NavEdit): NavCommand {
  switch (edit.kind) {
    case "add":
      return { type: "nav-delete-waypoint", name: edit.name }
    case "delete": {
      const { name, x, y, yaw } = edit.waypoint
      return { type: "nav-save-waypoint", name, x, y, yaw }
    }
    case "move":
      return { type: "nav-update-waypoint", name: edit.name, ...edit.before }
    case "rename":
      return { type: "nav-update-waypoint", name: edit.to, newName: edit.from }
  }
}

/** A copy of `list` with the item at `from` moved to `to`. */
export function moveItem<T>(list: readonly T[], from: number, to: number): T[] {
  const out = [...list]
  if (from < 0 || from >= out.length || to < 0 || to >= out.length || from === to) return out
  const [item] = out.splice(from, 1)
  out.splice(to, 0, item)
  return out
}

/** A route's names after a waypoint was renamed or deleted (null name). */
export function renameInRoute(route: readonly string[], from: string, to: string | null): string[] {
  return to === null ? route.filter((n) => n !== from) : route.map((n) => (n === from ? to : n))
}

/**
 * The Navigate tab's hint while no saved map is open: how to finish the map
 * being made or updated, or how to make one.
 */
export function navSetupHint(status: {
  source: string | null
  updating: boolean
  points: number
}): string {
  if (status.source !== null && status.updating)
    return "To finish updating it, drive slowly past what changed, then press Save map."
  if (status.source === null && status.points > 0)
    return "To save the map you're making, drive slowly through every area, then press Save map."
  return "No saved map yet? Press Reset map where the map should start, drive slowly around the space, then press Save map."
}

/** What the tour panel shows while a saved map is updated (Update map). */
export interface TourView {
  title: string
  detail: string | null
  tone: Tone
  /** Show a spinner: finding the robot, or planning. */
  busy: boolean
  /** The button to offer: Stop tour, Start tour, or none. */
  action: "stop" | "start" | null
  /** Offer Return to start too: the tour ended away from where it started. */
  canReturn: boolean
  /** A caution to show while the tour runs, or null. */
  warning: string | null
  /** Share of the viewpoints dealt with (0 to 1), while driving or done. */
  progress: number | null
}

const BY_HAND = "Drive Jelly by hand past what changed, then press Save map."

const NO_ROUTE =
  "This map has no saved route, so the tour can drive anywhere on it. Watch for cables on the floor."

/**
 * The tour of a map being updated, in plain words. `nav` is the drive's
 * status: its `tour`, and its message while something is in the way.
 */
export function tourView(nav: NavStatus): TourView {
  return { canReturn: false, warning: null, ...tourState(nav) }
}

/** A tour view that leaves out Return to start and the warning when they don't apply. */
type TourBase = Omit<TourView, "canReturn" | "warning"> &
  Partial<Pick<TourView, "canReturn" | "warning">>

function tourState(nav: NavStatus): TourBase {
  const tour = nav.tour ?? null
  if (!tour)
    return {
      title: "Press Start tour to let the robot drive the route the map was made on.",
      detail: "Or drive Jelly by hand past what changed, then press Save map.",
      tone: "ok",
      busy: false,
      action: "start",
      progress: null,
    }
  const handled = tour.done + tour.skipped
  const warning = tour.onRoute === false ? NO_ROUTE : null
  const canReturn = tour.canReturn === true
  switch (tour.state) {
    case "waiting":
      return {
        title: "Finding the robot on the map. The tour starts once it is found.",
        detail: null,
        tone: "wait",
        busy: true,
        action: "stop",
        progress: null,
      }
    case "planning":
      return {
        title: "Planning a tour that covers the map.",
        detail: null,
        tone: "wait",
        busy: true,
        action: "stop",
        progress: null,
        warning,
      }
    case "driving": {
      const at = Math.min(tour.next === null ? handled + 1 : tour.next + 1, tour.total)
      const counts =
        tour.skipped > 0 ? `${tour.done} visited, ${tour.skipped} skipped` : `${tour.done} visited`
      const blocked = nav.state === "blocked"
      return {
        title: `Touring the map: viewpoint ${at} of ${tour.total}`,
        detail: blocked ? nav.message : counts,
        tone: blocked ? "wait" : "ok",
        busy: false,
        action: "stop",
        progress: tour.total > 0 ? handled / tour.total : null,
        warning,
      }
    }
    case "returning": {
      const blocked = nav.state === "blocked"
      return {
        title: "Returning to start",
        detail: blocked ? nav.message : null,
        tone: blocked ? "wait" : "ok",
        busy: !blocked,
        action: "stop",
        progress: null,
        warning,
      }
    }
    case "done": {
      const finished = tour.total === 0 || handled >= tour.total
      if (!finished)
        return {
          title: "Back at the start.",
          detail: BY_HAND,
          tone: "ok",
          busy: false,
          action: "start",
          progress: null,
        }
      return {
        title:
          tour.total > 0
            ? `Tour done. Visited ${tour.done} of ${tour.total} viewpoints.`
            : "Tour done. The robot sees the whole map from where it is.",
        detail: "Press Save map to keep the changes.",
        tone: "ok",
        busy: false,
        action: null,
        canReturn,
        progress: tour.total > 0 ? 1 : null,
      }
    }
    case "stopped":
      return {
        title: tour.message || "Tour stopped.",
        detail: BY_HAND,
        tone: "wait",
        busy: false,
        action: "start",
        canReturn,
        progress: null,
      }
    case "unavailable":
      return {
        title: `The tour didn't start. ${tour.message}`.trim(),
        detail: BY_HAND,
        tone: "bad",
        busy: false,
        action: "start",
        progress: null,
      }
  }
}
