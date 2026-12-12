/**
 * The state behind the navigation controls and the map's pins: the tool a
 * map click uses, the waypoint selected, a spot being placed, path previews,
 * the route being built, and Undo. The panel (`NavControls`) and the 3D
 * view's {@link NavLayer} share one controller.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  navActive,
  type NavCommand,
  type NavPreviewReply,
  type NavReplies,
  type NavStatus,
  type NavTarget,
} from "@/lib/nav-protocol"
import {
  nextWaypointName,
  renameInRoute,
  moveItem,
  undoCommand,
  type NavDraft,
  type NavEdit,
  type NavTool,
} from "@/lib/nav-ui"

/** A preview on screen: what it is for, and the planned path once it arrives. */
export interface NavPreviewView {
  /** What it previews: `wp:<name>`, `spot` or `route`. */
  key: string
  loading: boolean
  ok: boolean
  /** x and y per point, flat, map frame. */
  path: number[]
  length: number
  eta: number | null
  message: string | null
}

/** What the 3D view needs to draw the pins and take clicks on the map. */
export interface NavLayerInput {
  tool: NavTool
  selected: string | null
  draft: NavDraft | null
  /** The previewed path, flat x and y. Empty when there is none. */
  previewPath: number[]
  /** Waypoint names of the route being built, in order. */
  route: string[]
  /** Pins can be dragged and turned. */
  editable: boolean
  /** Fly the view to this map point when `seq` changes. */
  focus: { x: number; y: number; seq: number } | null
  onSelect: (name: string | null) => void
  /**
   * A spot placed with the tool: on press (`done` false, no heading), while
   * dragging the heading, and on release (`done` true).
   */
  onPlace: (draft: NavDraft, done: boolean) => void
  onMoveWaypoint: (name: string, x: number, y: number, yaw: number) => void
  /** A click on the map with no tool on places a Go here spot (a drag turns the view). */
  clickGo: boolean
  onClickGo: (x: number, y: number) => void
}

export interface NavController {
  nav: NavStatus
  tool: NavTool
  setTool: (tool: NavTool) => void
  /** Drop the tool and any spot being placed (Esc). */
  cancel: () => void
  draft: NavDraft | null
  /** A new waypoint was placed and waits for its name. */
  naming: boolean
  defaultName: string
  selected: string | null
  select: (name: string | null, focus?: boolean) => void
  preview: NavPreviewView | null
  route: string[]
  repeat: boolean
  setRepeat: (repeat: boolean) => void
  addToRoute: (name: string) => void
  removeFromRoute: (index: number) => void
  moveInRoute: (from: number, to: number) => void
  clearRoute: () => void
  previewRoute: () => void
  startRoute: () => void
  goTo: (name: string) => void
  goToDraft: () => void
  saveDraft: (name: string) => void
  savePosition: (name: string) => void
  rename: (from: string, to: string) => void
  remove: (name: string) => void
  lastEdit: NavEdit | null
  undo: () => void
  stop: () => void
  retry: () => void
  clearObstacles: () => void
  /** Put back the saved map from before its newest automatic change. */
  undoMapChange: () => void
  /** This page's last request problem, or null. */
  error: string | null
  dismissError: () => void
  /** The robot can be sent somewhere now. */
  canGo: boolean
  driving: boolean
  layer: NavLayerInput
}

interface PendingPreview {
  key: string
  seqs: number[]
  replies: Map<number, NavPreviewReply>
}

function combine(key: string, pending: PendingPreview): NavPreviewView {
  const done = pending.seqs.every((s) => pending.replies.has(s))
  if (!done) return { key, loading: true, ok: false, path: [], length: 0, eta: null, message: null }
  const legs = pending.seqs.map((s) => pending.replies.get(s)!)
  const failed = legs.find((l) => !l.ok)
  return {
    key,
    loading: false,
    ok: !failed,
    path: legs.flatMap((l) => l.path),
    length: legs.reduce((sum, l) => sum + l.length, 0),
    eta: legs.some((l) => l.eta === null) ? null : legs.reduce((sum, l) => sum + (l.eta ?? 0), 0),
    message: failed?.message ?? legs.find((l) => l.message)?.message ?? null,
  }
}

export function useNavController({
  nav,
  send,
  replies,
  robotYaw = () => null,
}: {
  nav: NavStatus
  send: (command: NavCommand) => void
  replies: NavReplies | null
  /** The robot's heading on the map now, for Set position without a drag. */
  robotYaw?: () => number | null
}): NavController {
  const [toolState, setToolState] = useState<NavTool>("select")
  const [draftState, setDraft] = useState<NavDraft | null>(null)
  const [namingState, setNaming] = useState(false)
  const [selected, setSelected] = useState<string | null>(null)
  const [focus, setFocus] = useState<NavLayerInput["focus"]>(null)
  const [route, setRoute] = useState<string[]>([])
  const [repeat, setRepeat] = useState(false)
  const [edits, setEdits] = useState<NavEdit[]>([])
  const [error, setError] = useState<string | null>(null)
  // The server's error the operator dismissed; a different one shows again.
  const [dismissed, setDismissed] = useState<string | null>(null)
  const [previewState, setPreview] = useState<NavPreviewView | null>(null)
  const pending = useRef<PendingPreview | null>(null)
  const seq = useRef(0)

  const driving = navActive(nav)
  // A drive in progress takes over: no tool, no spot being placed, no preview.
  const tool = driving ? "select" : toolState
  const draft = driving ? null : draftState
  const naming = !driving && namingState
  const preview = driving ? null : previewState
  const onMap = nav.localization.state === "ok"
  const canGo = nav.driveBlocker === null && onMap
  const names = useMemo(() => nav.waypoints.map((w) => w.name), [nav.waypoints])
  const defaultName = nextWaypointName(names)
  // A selection or route entry whose waypoint is gone (deleted elsewhere).
  const shownSelected = selected !== null && names.includes(selected) ? selected : null
  const shownRoute = useMemo(() => route.filter((n) => names.includes(n)), [route, names])

  useEffect(() => {
    if (!replies) return
    return replies.subscribe((reply) => {
      if (reply.type === "nav-error") {
        setError(reply.message)
        return
      }
      const p = pending.current
      if (!p || typeof reply.seq !== "number" || !p.seqs.includes(reply.seq)) return
      p.replies.set(reply.seq, reply)
      setPreview(combine(p.key, p))
    })
  }, [replies])

  const requestPreview = useCallback(
    (key: string, legs: { target: NavTarget; from?: NavTarget }[]) => {
      const seqs = legs.map(() => ++seq.current)
      const p: PendingPreview = { key, seqs, replies: new Map() }
      pending.current = p
      setPreview(combine(key, p))
      legs.forEach((leg, i) =>
        send({
          type: "nav-preview",
          seq: seqs[i],
          target: leg.target,
          ...(leg.from ? { from: leg.from } : {}),
        })
      )
    },
    [send]
  )

  const clearPreview = useCallback(() => {
    pending.current = null
    setPreview(null)
  }, [])

  const run = useCallback(
    (command: NavCommand) => {
      setError(null)
      send(command)
    },
    [send]
  )

  const cancel = useCallback(() => {
    setToolState("select")
    setDraft(null)
    setNaming(false)
    if (pending.current?.key === "spot") clearPreview()
  }, [clearPreview])

  const setTool = useCallback(
    (next: NavTool) => {
      setDraft(null)
      setNaming(false)
      if (pending.current?.key === "spot") clearPreview()
      setToolState((now) => (now === next ? "select" : next))
    },
    [clearPreview]
  )

  const select = useCallback(
    (name: string | null, fly = false) => {
      setSelected(name)
      if (name === null) {
        if (pending.current?.key.startsWith("wp:")) clearPreview()
        return
      }
      const wp = nav.waypoints.find((w) => w.name === name)
      if (fly && wp) setFocus((f) => ({ x: wp.x, y: wp.y, seq: (f?.seq ?? 0) + 1 }))
      if (onMap && !driving) requestPreview(`wp:${name}`, [{ target: { waypoint: name } }])
    },
    [nav.waypoints, onMap, driving, requestPreview, clearPreview]
  )

  const afterGo = useCallback(() => {
    setToolState("select")
    setDraft(null)
    setNaming(false)
    clearPreview()
  }, [clearPreview])

  const goTo = useCallback(
    (name: string) => {
      run({ type: "nav-goto", targets: [{ waypoint: name }] })
      afterGo()
    },
    [run, afterGo]
  )

  const goToDraft = useCallback(() => {
    const d = draft
    if (!d) return
    const target: NavTarget = d.yaw === null ? { x: d.x, y: d.y } : { x: d.x, y: d.y, yaw: d.yaw }
    run({ type: "nav-goto", targets: [target] })
    afterGo()
  }, [draft, run, afterGo])

  const routeLegs = useCallback((stops: string[]) => {
    return stops.map((name, i) => ({
      target: { waypoint: name } as NavTarget,
      ...(i > 0 ? { from: { waypoint: stops[i - 1] } as NavTarget } : {}),
    }))
  }, [])

  const previewRoute = useCallback(() => {
    if (shownRoute.length && onMap && !driving) requestPreview("route", routeLegs(shownRoute))
  }, [shownRoute, onMap, driving, requestPreview, routeLegs])

  const updateRoute = useCallback(
    (next: string[]) => {
      setRoute(next)
      if (next.length && onMap && !driving) requestPreview("route", routeLegs(next))
      else if (pending.current?.key === "route") clearPreview()
    },
    [onMap, driving, requestPreview, routeLegs, clearPreview]
  )

  const startRoute = useCallback(() => {
    if (!shownRoute.length) return
    run({
      type: "nav-goto",
      targets: shownRoute.map((name) => ({ waypoint: name })),
      loop: repeat,
    })
    afterGo()
  }, [shownRoute, repeat, run, afterGo])

  const pushEdit = useCallback((edit: NavEdit) => setEdits((e) => [...e.slice(-19), edit]), [])

  const saveDraft = useCallback(
    (name: string) => {
      const d = draft
      const trimmed = name.trim()
      if (!d || !trimmed) return
      run({ type: "nav-save-waypoint", name: trimmed, x: d.x, y: d.y, yaw: d.yaw ?? 0 })
      pushEdit({ kind: "add", name: trimmed })
      setDraft(null)
      setNaming(false)
      setToolState("select")
      setSelected(trimmed)
    },
    [draft, run, pushEdit]
  )

  const savePosition = useCallback(
    (name: string) => {
      const trimmed = name.trim()
      if (!trimmed) return
      run({ type: "nav-save-waypoint", name: trimmed })
      pushEdit({ kind: "add", name: trimmed })
      setSelected(trimmed)
    },
    [run, pushEdit]
  )

  const rename = useCallback(
    (from: string, to: string) => {
      const trimmed = to.trim()
      if (!trimmed || trimmed === from) return
      run({ type: "nav-update-waypoint", name: from, newName: trimmed })
      pushEdit({ kind: "rename", from, to: trimmed })
      setRoute((r) => renameInRoute(r, from, trimmed))
      setSelected((s) => (s === from ? trimmed : s))
    },
    [run, pushEdit]
  )

  const remove = useCallback(
    (name: string) => {
      const wp = nav.waypoints.find((w) => w.name === name)
      if (!wp) return
      run({ type: "nav-delete-waypoint", name })
      pushEdit({ kind: "delete", waypoint: { ...wp } })
      setRoute((r) => renameInRoute(r, name, null))
      setSelected((s) => (s === name ? null : s))
      if (pending.current?.key === `wp:${name}`) clearPreview()
    },
    [nav.waypoints, run, pushEdit, clearPreview]
  )

  const move = useCallback(
    (name: string, x: number, y: number, yaw: number) => {
      const wp = nav.waypoints.find((w) => w.name === name)
      if (!wp) return
      run({ type: "nav-update-waypoint", name, x, y, yaw })
      pushEdit({ kind: "move", name, before: { x: wp.x, y: wp.y, yaw: wp.yaw } })
    },
    [nav.waypoints, run, pushEdit]
  )

  const undo = useCallback(() => {
    const last = edits[edits.length - 1]
    if (!last) return
    run(undoCommand(last))
    if (last.kind === "rename") {
      setRoute((r) => renameInRoute(r, last.to, last.from))
      setSelected((s) => (s === last.to ? last.from : s))
    }
    setEdits(edits.slice(0, -1))
  }, [edits, run])

  const place = useCallback(
    (d: NavDraft, done: boolean) => {
      setDraft(d)
      setNaming(false)
      if (!done) return
      if (tool === "go-here") {
        const target: NavTarget =
          d.yaw === null ? { x: d.x, y: d.y } : { x: d.x, y: d.y, yaw: d.yaw }
        requestPreview("spot", [{ target }])
      } else if (tool === "add-waypoint") {
        setNaming(true)
      } else if (tool === "set-position") {
        const yaw = d.yaw ?? robotYaw() ?? 0
        run({ type: "nav-set-pose", x: d.x, y: d.y, yaw })
        setDraft(null)
        setToolState("select")
      }
    },
    [tool, requestPreview, robotYaw, run]
  )

  // A plain click on the map: Go here, without pressing it first.
  const clickGo = useCallback(
    (x: number, y: number) => {
      setToolState("go-here")
      setNaming(false)
      setDraft({ x, y, yaw: null })
      requestPreview("spot", [{ target: { x, y } }])
    },
    [requestPreview]
  )

  // Esc drops the tool; Ctrl+Z (or Cmd+Z) undoes the last edit, unless typing.
  const placing = tool !== "select" || draft !== null
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing =
        e.target instanceof HTMLElement &&
        (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")
      if (e.key === "Escape" && placing) cancel()
      else if (!typing && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault()
        undo()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [placing, cancel, undo])

  const layer = useMemo<NavLayerInput>(
    () => ({
      tool,
      selected: shownSelected,
      draft,
      previewPath: preview && !preview.loading && preview.ok ? preview.path : [],
      route: shownRoute,
      editable: !driving,
      focus,
      onSelect: (name) => select(name),
      onPlace: place,
      onMoveWaypoint: move,
      clickGo: canGo && !driving,
      onClickGo: clickGo,
    }),
    [
      tool,
      shownSelected,
      draft,
      preview,
      shownRoute,
      driving,
      focus,
      select,
      place,
      move,
      canGo,
      clickGo,
    ]
  )

  return {
    nav,
    tool,
    setTool,
    cancel,
    draft,
    naming,
    defaultName,
    selected: shownSelected,
    select,
    preview,
    route: shownRoute,
    repeat,
    setRepeat,
    addToRoute: (name) => updateRoute([...shownRoute, name]),
    removeFromRoute: (index) => updateRoute(shownRoute.filter((_, i) => i !== index)),
    moveInRoute: (from, to) => updateRoute(moveItem(shownRoute, from, to)),
    clearRoute: () => updateRoute([]),
    previewRoute,
    startRoute,
    goTo,
    goToDraft,
    saveDraft,
    savePosition,
    rename,
    remove,
    lastEdit: edits[edits.length - 1] ?? null,
    undo,
    stop: () => run({ type: "nav-stop" }),
    retry: () => run({ type: "nav-retry" }),
    clearObstacles: () => run({ type: "nav-clear-obstacles" }),
    undoMapChange: () => run({ type: "nav-undo-map-change" }),
    error: error ?? (nav.error !== dismissed ? nav.error : null),
    dismissError: () => {
      setError(null)
      setDismissed(nav.error)
    },
    canGo,
    driving,
    layer,
  }
}
