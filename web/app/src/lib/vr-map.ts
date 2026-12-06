/**
 * The headset's tabletop map (`components/vr/map-panel.tsx`): where a map
 * spot lands on the table, what a trigger pull on the table picks, the
 * requests it sends (plan 3.5) and the arm freeze while the map is open.
 * Kept free of the renderer so it tests on its own.
 *
 * Flow: pull the trigger on a waypoint pin or a floor spot to select it. The
 * headset asks for a preview (`nav-preview`: the path, its length and time,
 * or why the robot can't get there). **Go** sends `nav-goto`. **Stop** (or X)
 * sends `nav-stop`. While the map is open the headset stops streaming
 * controller poses (`frozenRef`), so pointing never moves the arms. After
 * closing it, both grips engage the arms again.
 */
import { useCallback, useEffect, useRef, useState, type RefObject } from "react"
import type {
  NavCommand,
  NavPreviewReply,
  NavReplies,
  NavTarget,
  NavWaypoint,
} from "@/lib/nav-protocol"
import { nextWaypointName } from "@/lib/nav-ui"

/** Map metres per table metre at open (1:20). */
export const MAP_SCALE = 20
export const MIN_MAP_SCALE = 5
export const MAX_MAP_SCALE = 80
/** Radius of the table disc (m, in the headset). */
export const TABLE_RADIUS = 0.32
/** A trigger pull this close to a pin (table metres) picks the pin. */
export const PIN_PICK_RADIUS = 0.02

/**
 * How the map sits on the table: map point (cx, cy) at the table centre,
 * map heading `up` pointing away from the operator, `scale` map metres per
 * table metre.
 */
export interface MapView {
  cx: number
  cy: number
  up: number
  scale: number
}

/**
 * Table-local position (x right, z toward the operator, metres) of a map
 * point (metres, Z up).
 */
export function mapToTable(view: MapView, x: number, y: number): [number, number] {
  const dx = x - view.cx
  const dy = y - view.cy
  // Rotate so the map heading `up` lands on table -Z (away from the operator).
  const c = Math.cos(view.up)
  const s = Math.sin(view.up)
  const fwd = dx * c + dy * s // along `up`
  const left = -dx * s + dy * c // 90 deg left of `up`
  return [-left / view.scale, -fwd / view.scale]
}

/** Map point of a table-local position (inverse of {@link mapToTable}). */
export function tableToMap(view: MapView, tx: number, tz: number): [number, number] {
  const left = -tx * view.scale
  const fwd = -tz * view.scale
  const c = Math.cos(view.up)
  const s = Math.sin(view.up)
  return [view.cx + fwd * c - left * s, view.cy + fwd * s + left * c]
}

/** Table-local rotation (about +Y) of a map heading. */
export function headingOnTable(view: MapView, yaw: number): number {
  return yaw - view.up
}

export type MapPick =
  | { kind: "waypoint"; name: string; x: number; y: number }
  | { kind: "spot"; x: number; y: number }

/**
 * What a trigger pull at map point (x, y) picks: the nearest waypoint within
 * `radius` map metres, else the spot itself.
 */
export function resolvePick(
  x: number,
  y: number,
  waypoints: readonly NavWaypoint[],
  radius: number
): MapPick {
  let best: NavWaypoint | null = null
  let bestD = radius
  for (const w of waypoints) {
    const d = Math.hypot(w.x - x, w.y - y)
    if (d <= bestD) {
      best = w
      bestD = d
    }
  }
  return best ? { kind: "waypoint", name: best.name, x: best.x, y: best.y } : { kind: "spot", x, y }
}

export function pickTarget(pick: MapPick): NavTarget {
  return pick.kind === "waypoint" ? { waypoint: pick.name } : { x: pick.x, y: pick.y }
}

export function gotoMessage(pick: MapPick): NavCommand {
  return { type: "nav-goto", targets: [pickTarget(pick)], loop: false }
}

/**
 * A button held for a short press or a long press: "short" on release
 * before `longMs`, "long" once it has been held `longMs` (then nothing on
 * release).
 */
export interface HoldState {
  downAt: number | null
  fired: boolean
}

export const LONG_PRESS_MS = 600

export function stepHold(
  state: HoldState,
  pressed: boolean,
  now: number,
  longMs = LONG_PRESS_MS
): "short" | "long" | null {
  if (pressed) {
    if (state.downAt === null) {
      state.downAt = now
      state.fired = false
      return null
    }
    if (!state.fired && now - state.downAt >= longMs) {
      state.fired = true
      return "long"
    }
    return null
  }
  if (state.downAt === null) return null
  const fired = state.fired
  state.downAt = null
  state.fired = false
  return fired ? null : "short"
}

/** Seconds the "press both grips" hint stays up after the map closes. */
export const REENGAGE_HINT_MS = 5000

/**
 * The pose stream stays paused at least this long (ms) once the map opens.
 * It is longer than the host's stale-stream disengage (0.5 s), so closing
 * the map always leaves the arms disengaged.
 */
export const MIN_FREEZE_MS = 800

export interface VrMap {
  open: boolean
  /** Mirrors `open` for frame loops and input handlers. */
  openRef: RefObject<boolean>
  /**
   * True while the map is open, and at least {@link MIN_FREEZE_MS} after it
   * opened: the headset streams no poses.
   */
  frozenRef: RefObject<boolean>
  selection: MapPick | null
  /** The preview for `selection`, once the server replies. */
  preview: NavPreviewReply | null
  /** Why the last request failed (`nav-error`), until the next request. */
  error: string | null
  /** Show "press both grips" until this time (ms, `Date.now()`), or null. */
  reengageHintUntil: number | null
  setOpen: (open: boolean) => void
  toggle: () => void
  pick: (pick: MapPick) => void
  clearSelection: () => void
  go: () => void
  stop: () => void
  retry: () => void
  savePosition: (waypoints: readonly { name: string }[]) => void
  deleteWaypoint: (name: string) => void
}

/**
 * The map panel's state. `sendRaw` carries `nav-*` requests on the lidar
 * socket, and `replies` delivers the `nav-preview` and `nav-error` replies
 * meant for this headset. The freeze ref flips in the same call as
 * `setOpen`, so the next XR frame already sends no pose.
 */
export function useVrMap(
  sendRaw: (msg: NavCommand) => void,
  replies: NavReplies,
  available: boolean
): VrMap {
  const [open, setOpenState] = useState(false)
  const [selection, setSelection] = useState<MapPick | null>(null)
  const [reengageHintUntil, setHint] = useState<number | null>(null)
  const [preview, setPreview] = useState<NavPreviewReply | null>(null)
  const [error, setError] = useState<string | null>(null)
  const openRef = useRef(false)
  const frozenRef = useRef(false)
  const openedAtRef = useRef(0)
  const releaseRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const seqRef = useRef(0)
  // The preview seq the selection waits for; replies to older picks are dropped.
  const previewSeqRef = useRef<number | null>(null)

  useEffect(
    () =>
      replies.subscribe((reply) => {
        if (reply.type === "nav-error") setError(reply.message)
        else if (reply.seq !== null && reply.seq === previewSeqRef.current) setPreview(reply)
      }),
    [replies]
  )

  const send = useCallback(
    (msg: NavCommand) => {
      setError(null)
      sendRaw(msg)
    },
    [sendRaw]
  )

  const setPreviewSeq = useCallback((seq: number | null) => {
    previewSeqRef.current = seq
    setPreview(null)
  }, [])

  const setOpen = useCallback(
    (next: boolean) => {
      if (openRef.current === next) return
      openRef.current = next
      setOpenState(next)
      if (releaseRef.current) clearTimeout(releaseRef.current)
      releaseRef.current = null
      if (next) {
        frozenRef.current = true
        openedAtRef.current = Date.now()
        setHint(null)
        return
      }
      setSelection(null)
      setPreviewSeq(null)
      setHint(Date.now() + REENGAGE_HINT_MS)
      // Stay paused until the host has surely disengaged the arms, so a quick
      // open and close can't hand them a controller that moved meanwhile.
      const wait = openedAtRef.current + MIN_FREEZE_MS - Date.now()
      if (wait <= 0) {
        frozenRef.current = false
      } else {
        releaseRef.current = setTimeout(() => {
          releaseRef.current = null
          if (!openRef.current) frozenRef.current = false
        }, wait)
      }
    },
    [setPreviewSeq]
  )

  // The map can go away while open (lidar socket closed, map unloaded):
  // close it so the arms aren't left frozen with nothing on screen.
  useEffect(() => {
    if (!available && openRef.current) setOpen(false)
  }, [available, setOpen])

  // Never leave the pose stream paused after the panel unmounts.
  useEffect(
    () => () => {
      if (releaseRef.current) clearTimeout(releaseRef.current)
      openRef.current = false
      frozenRef.current = false
    },
    []
  )

  const toggle = useCallback(() => setOpen(!openRef.current), [setOpen])

  const pick = useCallback(
    (p: MapPick) => {
      const seq = ++seqRef.current
      setSelection(p)
      setPreviewSeq(seq)
      send({ type: "nav-preview", seq, target: pickTarget(p) })
    },
    [send, setPreviewSeq]
  )

  const clearSelection = useCallback(() => {
    setSelection(null)
    setPreviewSeq(null)
  }, [setPreviewSeq])

  const go = useCallback(() => {
    if (!selection) return
    send(gotoMessage(selection))
  }, [selection, send])

  const stop = useCallback(() => send({ type: "nav-stop" }), [send])
  const retry = useCallback(() => send({ type: "nav-retry" }), [send])

  const savePosition = useCallback(
    (waypoints: readonly { name: string }[]) =>
      send({
        type: "nav-save-waypoint",
        name: nextWaypointName(waypoints.map((w) => w.name)),
      }),
    [send]
  )

  const deleteWaypoint = useCallback(
    (name: string) => {
      send({ type: "nav-delete-waypoint", name })
      setSelection((s) => (s?.kind === "waypoint" && s.name === name ? null : s))
    },
    [send]
  )

  return {
    open,
    openRef,
    frozenRef,
    selection,
    preview,
    error,
    reengageHintUntil,
    setOpen,
    toggle,
    pick,
    clearSelection,
    go,
    stop,
    retry,
    savePosition,
    deleteWaypoint,
  }
}
