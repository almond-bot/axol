import { useEffect, useRef, useState } from "react"
import { Loader2, Maximize2, Minimize2, ShieldCheck, VideoOff } from "lucide-react"
import { authorizeCert } from "@/lib/cert-accept"
import { FEED_ASPECT, useCameraFeeds, type Feed, type VrHud } from "@/lib/camera-feeds"
import { Button } from "@/components/ui/button"

export type { VrHud } from "@/lib/camera-feeds"

/**
 * Live camera feeds in the control panel, for driving a session with the
 * headset off. A stereo camera streaming both eyes arrives as a single
 * side-by-side track (`{name}_sbs`); only its left half is shown. When
 * both eyes arrive as separate tracks, only the left one is shown.
 *
 * The VR server's self-signed certificate must be accepted per origin, so a
 * connection that keeps failing offers the same authorize-popup flow the VR
 * app uses (see lib/cert-accept.ts).
 */
export function CameraFeeds({
  host,
  vrPort,
  expanded = false,
  onToggleFullscreen,
  onHud,
  onSocket,
}: {
  host: string
  vrPort: number
  /** Fullscreen operator view: let the feed grid grow to fill the screen. */
  expanded?: boolean
  /** Renders a fullscreen toggle in the header when provided. */
  onToggleFullscreen?: () => void
  /** Relayed headset HUD state (must be referentially stable, e.g. a setState). */
  onHud?: (hud: VrHud | null) => void
  /**
   * The VR-server socket once open, null when it drops (must be referentially
   * stable, e.g. a setState). Lets sibling cards share this connection.
   */
  onSocket?: (ws: WebSocket | null) => void
}) {
  const { feeds, wsOpen, videoOff, certHint, vrOrigin } = useCameraFeeds(host, vrPort, {
    onHud,
    onSocket,
  })

  return (
    <div
      className={`flex flex-col gap-2 rounded-lg border border-white/10 bg-white/[0.02] p-3 ${
        expanded ? "min-h-0 flex-1" : ""
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-mono text-xs tracking-widest text-white/40 uppercase">
          Camera feeds
        </span>
        <div className="flex items-center gap-2">
          {feeds.length > 0 && <span className="font-mono text-[0.65rem] text-white/40">live</span>}
          {onToggleFullscreen && (
            <button
              type="button"
              onClick={onToggleFullscreen}
              title={expanded ? "Exit fullscreen (Esc)" : "Fullscreen operator view"}
              className="text-white/40 transition-colors hover:text-white/80"
            >
              {expanded ? <Minimize2 className="size-4" /> : <Maximize2 className="size-4" />}
            </button>
          )}
        </div>
      </div>

      {feeds.length > 0 ? (
        <div
          className={`grid grid-cols-2 ${expanded ? "min-h-0 flex-1 gap-3" : "gap-2"}`}
          // In the fullscreen operator view the grid fills the remaining
          // viewport height and splits it evenly across rows, so every feed
          // (and the episode state above) is visible without scrolling.
          style={
            expanded
              ? { gridTemplateRows: `repeat(${Math.ceil(feeds.length / 2)}, minmax(0, 1fr))` }
              : undefined
          }
        >
          {feeds.map((feed) => (
            <FeedTile
              key={feed.name}
              feed={feed}
              wide={feeds.length % 2 === 1 && feed === feeds[0]}
              fit={expanded}
            />
          ))}
        </div>
      ) : videoOff ? (
        <p className="flex items-center gap-2 text-xs text-white/45">
          <VideoOff className="size-3.5 shrink-0" />
          This operation isn&apos;t streaming video. Turn on streaming in the camera settings.
        </p>
      ) : (
        <p className="flex items-center gap-2 text-xs text-white/45">
          <Loader2 className="size-3.5 shrink-0 animate-spin" />
          {wsOpen ? "Waiting for video…" : "Connecting to the camera stream…"}
        </p>
      )}

      {certHint && (
        <div className="flex flex-wrap items-center gap-2 text-xs text-white/45">
          <span>If the video never connects, authorize the camera certificate once.</span>
          <Button variant="outline" size="sm" onClick={() => authorizeCert(vrOrigin)}>
            <ShieldCheck />
            Authorize
          </Button>
        </div>
      )}
    </div>
  )
}

/**
 * One feed's video, filling a box sized to the feed's aspect (the caller's).
 * For a side-by-side track the box is one eye wide, and the height-fitted
 * video is twice its width, so only the left eye shows. `onAspect` gets the
 * visible aspect once the track reports its size.
 */
export function FeedVideo({ feed, onAspect }: { feed: Feed; onAspect?: (aspect: number) => void }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    video.srcObject = feed.stream
    video.play().catch(() => {
      // Autoplay of a muted video is allowed everywhere modern; best-effort.
    })
  }, [feed.stream])
  return (
    <video
      ref={videoRef}
      autoPlay
      muted
      playsInline
      onLoadedMetadata={() => {
        const v = videoRef.current
        if (v && v.videoWidth > 0 && v.videoHeight > 0) {
          onAspect?.(v.videoWidth / (feed.leftHalf ? 2 : 1) / v.videoHeight)
        }
      }}
      className={feed.leftHalf ? "h-full w-auto max-w-none" : "h-full w-full object-contain"}
    />
  )
}

function FeedTile({ feed, wide, fit }: { feed: Feed; wide: boolean; fit: boolean }) {
  // Displayed aspect (width/height of the visible region). ZED streams are
  // 16:10 per eye; corrected from the track's real dimensions on metadata.
  const [aspect, setAspect] = useState(FEED_ASPECT)

  // `fit` (the fullscreen operator view): the grid cell's height is fixed by
  // the viewport, so size the tile to the largest aspect-true box inside the
  // cell — like object-contain, but done by hand because the side-by-side
  // crop needs the box itself (not just the video) at the single-eye aspect.
  const cellRef = useRef<HTMLDivElement>(null)
  const [cell, setCell] = useState<{ w: number; h: number } | null>(null)
  useEffect(() => {
    if (!fit) return
    const el = cellRef.current
    if (!el) return
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect()
      setCell({ w: r.width, h: r.height })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [fit])

  const box = (
    <div
      className={`relative overflow-hidden rounded-lg border border-white/10 bg-black ${
        !fit && wide ? "col-span-2" : ""
      }`}
      style={
        fit
          ? cell
            ? {
                width: Math.floor(Math.min(cell.w, cell.h * aspect)),
                height: Math.floor(Math.min(cell.w, cell.h * aspect) / aspect),
              }
            : { width: 0, height: 0 }
          : { aspectRatio: aspect }
      }
    >
      <FeedVideo feed={feed} onAspect={setAspect} />
      <span className="absolute bottom-1 left-1.5 rounded bg-black/60 px-1.5 py-0.5 font-mono text-[0.6rem] text-white/70">
        {feed.name.replace(/_/g, " ")}
      </span>
    </div>
  )

  if (!fit) return box
  return (
    <div
      ref={cellRef}
      className={`flex min-h-0 min-w-0 items-center justify-center ${wide ? "col-span-2" : ""}`}
    >
      {box}
    </div>
  )
}
