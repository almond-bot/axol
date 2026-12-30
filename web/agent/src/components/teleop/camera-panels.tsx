/**
 * The robot's camera feeds as floating panels over Teleop's 3D view, like
 * the screens in the headset: drag one by its body, resize it from its
 * bottom-right corner, hide it with its close button. Where each sits is
 * kept per browser (see `lib/floating-panels.ts`).
 *
 * The panels sit beside the canvas, not inside it, so dragging one never
 * orbits the view and a click on one never picks in the scene. The feeds
 * come from one shared connection (`useCameraFeeds`).
 */
import { useEffect, useRef, useState, type RefObject } from "react"
import { GripVertical, X } from "lucide-react"
import { FeedVideo } from "@/components/camera-feeds"
import { FEED_ASPECT, feedLabel, type Feed } from "@/lib/camera-feeds"
import {
  defaultPlace,
  dragPanel,
  placeOf,
  panelTop,
  resizePanel,
  resolvePanel,
  type Bounds,
  type PanelLayout,
  type PanelPlace,
  type PanelRect,
} from "@/lib/floating-panels"
import { cn } from "@/lib/utils"

/** The size of an element, kept up to date. */
function useBounds(ref: RefObject<HTMLElement | null>): Bounds | null {
  const [bounds, setBounds] = useState<Bounds | null>(null)
  // A passive effect: the container is usually this component's parent,
  // whose ref is attached after the children's layout effects run.
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const measure = () => {
      const r = el.getBoundingClientRect()
      setBounds((b) =>
        b && b.width === r.width && b.height === r.height ? b : { width: r.width, height: r.height }
      )
    }
    measure()
    if (typeof ResizeObserver === "undefined") return
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [ref])
  return bounds
}

type Gesture = {
  kind: "drag" | "resize"
  pointer: number
  x: number
  y: number
  start: PanelRect
}

function CameraPanel({
  feed,
  place,
  bounds,
  onPlace,
  notice,
}: {
  feed: Feed
  place: PanelPlace
  bounds: Bounds
  onPlace: (place: PanelPlace) => void
  notice?: string
}) {
  const [aspect, setAspect] = useState(FEED_ASPECT)
  // The rect while a drag or resize is under way; the stored place otherwise.
  const [live, setLive] = useState<PanelRect | null>(null)
  const gesture = useRef<Gesture | null>(null)
  const rect = live ?? resolvePanel(place, bounds, aspect)
  const label = feedLabel(feed.name)

  const begin = (kind: Gesture["kind"], event: React.PointerEvent<HTMLElement>) => {
    if (event.button !== 0) return
    event.stopPropagation()
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    gesture.current = {
      kind,
      pointer: event.pointerId,
      x: event.clientX,
      y: event.clientY,
      start: rect,
    }
    setLive(rect)
  }
  const move = (event: React.PointerEvent<HTMLElement>) => {
    const g = gesture.current
    if (!g || g.pointer !== event.pointerId) return
    const dx = event.clientX - g.x
    const dy = event.clientY - g.y
    setLive(
      g.kind === "drag"
        ? dragPanel(g.start, dx, dy, bounds)
        : resizePanel(g.start, dx, dy, bounds, aspect)
    )
  }
  const end = (event: React.PointerEvent<HTMLElement>) => {
    const g = gesture.current
    if (!g || g.pointer !== event.pointerId) return
    gesture.current = null
    if (live) onPlace(placeOf(live, bounds))
    setLive(null)
  }

  return (
    <div
      role="group"
      aria-label={label}
      data-testid={`camera-panel-${feed.name}`}
      className={cn(
        "group pointer-events-auto absolute touch-none overflow-hidden rounded-lg border bg-black shadow-lg shadow-black/50 select-none",
        live ? "cursor-grabbing border-[#eff483]/60" : "cursor-grab border-white/20"
      )}
      style={{ left: rect.left, top: rect.top, width: rect.width, height: rect.height }}
      onPointerDown={(event) => begin("drag", event)}
      onPointerMove={move}
      onPointerUp={end}
      onPointerCancel={end}
      onWheel={(event) => event.stopPropagation()}
      onContextMenu={(event) => event.preventDefault()}
    >
      {/* A side-by-side stereo track is twice as wide as the panel: pin it to
          the left edge so only the left eye shows. */}
      <div
        className={cn(
          "pointer-events-none flex h-full w-full items-center",
          feed.leftHalf ? "justify-start" : "justify-center"
        )}
        data-testid="camera-panel-video"
      >
        <FeedVideo feed={feed} onAspect={setAspect} />
      </div>
      {notice && (
        // The video holds its last frame meanwhile: say it isn't live.
        <div
          role="status"
          data-testid={`camera-panel-notice-${feed.name}`}
          className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/60 px-3 text-center text-xs text-white/90"
        >
          {notice}
        </div>
      )}
      <span className="pointer-events-none absolute top-1 left-1.5 flex items-center gap-1 rounded bg-black/60 px-1.5 py-0.5 text-[10px] text-white/80">
        <GripVertical className="size-3 text-white/50" />
        {label}
      </span>
      <button
        type="button"
        aria-label={`Hide ${label}`}
        title="Hide this camera"
        onPointerDown={(event) => event.stopPropagation()}
        onClick={() => onPlace({ ...place, hidden: true })}
        className="absolute top-1 right-1 flex items-center justify-center rounded bg-black/60 p-0.5 text-white/60 pointer-coarse:top-0 pointer-coarse:right-0 pointer-coarse:bg-transparent opacity-70 transition-opacity group-hover:opacity-100 hover:text-white"
      >
        <X className="size-3.5" />
      </button>
      <span
        role="separator"
        aria-label={`Resize ${label}`}
        title="Drag to resize"
        onPointerDown={(event) => begin("resize", event)}
        className="absolute right-0 bottom-0 size-4 cursor-nwse-resize pointer-coarse:size-9"
      >
        <span className="absolute right-1 bottom-1 size-2 border-r-2 border-b-2 border-white/60" />
      </span>
    </div>
  )
}

/**
 * Every shown camera panel, inside `container` (the 3D view). Draws nothing
 * without feeds: the toolbar says what is going on.
 */
export function CameraPanels({
  feeds,
  layout,
  onLayout,
  container,
  notices,
}: {
  feeds: Feed[]
  layout: PanelLayout
  onLayout: (layout: PanelLayout) => void
  container: RefObject<HTMLElement | null>
  /** A short line over a camera's video, by camera name (a camera reconnecting). */
  notices?: Record<string, string>
}) {
  const bounds = useBounds(container)
  // Give a feed seen for the first time its default place, once the view's
  // size is known.
  useEffect(() => {
    if (!bounds || bounds.width === 0 || bounds.height === 0) return
    const fresh = feeds.filter((f) => !layout[f.name])
    if (!fresh.length) return
    const next = { ...layout }
    feeds.forEach((f, i) => {
      if (!next[f.name]) next[f.name] = defaultPlace(i, bounds, FEED_ASPECT, panelTop())
    })
    onLayout(next)
  }, [bounds, feeds, layout, onLayout])
  if (!bounds || bounds.width === 0 || feeds.length === 0) return null
  return (
    <div className="pointer-events-none absolute inset-0 z-10 overflow-hidden">
      {feeds.map((feed) => {
        const place = layout[feed.name]
        if (!place || place.hidden) return null
        return (
          <CameraPanel
            key={feed.name}
            feed={feed}
            place={place}
            bounds={bounds}
            onPlace={(next) => onLayout({ ...layout, [feed.name]: next })}
            notice={notices?.[feed.name]}
          />
        )
      })}
    </div>
  )
}
