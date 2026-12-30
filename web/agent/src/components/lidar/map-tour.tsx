/**
 * The tour of a saved map while it is updated: Update map starts it, and the
 * robot drives to viewpoints along the route the map was made on, then back
 * to where it started. Shows how far it got and which viewpoints it skipped,
 * with **Stop tour**, or **Start tour** to drive it again, and **Return to
 * start** when it stopped away from its start. The update stays open either
 * way, so the operator can also drive by hand and press Save map.
 */
import { AlertTriangle, Check, Loader2, Play, Square, Undo2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { type LidarMapCommand } from "@/lib/lidar-stream"
import { type NavStatus } from "@/lib/nav-protocol"
import { tourView } from "@/lib/nav-ui"
import { cn } from "@/lib/utils"

export function MapTourPanel({
  nav,
  send,
}: {
  nav: NavStatus
  send: (command: LidarMapCommand) => void
}) {
  const view = tourView(nav)
  const notes = nav.tour?.notes ?? []
  return (
    <div
      data-testid="map-tour"
      className={cn(
        "flex flex-col gap-2 rounded-lg border px-3 py-2.5",
        view.tone === "ok" && "border-emerald-400/25 bg-emerald-400/[0.06]",
        view.tone === "wait" && "border-amber-400/30 bg-amber-400/[0.07]",
        view.tone === "bad" && "border-red-400/30 bg-red-400/[0.07]"
      )}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 items-start gap-2">
          {view.busy && <Loader2 className="mt-0.5 size-4 shrink-0 animate-spin text-white/60" />}
          {nav.tour?.state === "done" && (
            <Check className="mt-0.5 size-4 shrink-0 text-emerald-300" />
          )}
          {view.tone === "bad" && <AlertTriangle className="mt-0.5 size-4 shrink-0 text-red-300" />}
          <div className="flex min-w-0 flex-col gap-0.5">
            <span className="text-sm text-white/90">{view.title}</span>
            {view.detail && <span className="text-xs text-white/60">{view.detail}</span>}
          </div>
        </div>
        {view.action === "stop" && (
          <Button
            variant="destructive"
            size="sm"
            onClick={() => send({ type: "nav-tour-stop" })}
            title="Stop the robot. The update stays open."
          >
            <Square />
            Stop tour
          </Button>
        )}
        {(view.action === "start" || view.canReturn) && (
          <div className="flex flex-wrap gap-2">
            {view.canReturn && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => send({ type: "nav-tour-return" })}
                title="Drive back to where the tour started"
              >
                <Undo2 />
                Return to start
              </Button>
            )}
            {view.action === "start" && (
              <Button
                size="sm"
                onClick={() => send({ type: "nav-tour-start" })}
                title="Drive the route the map was made on, then come back"
              >
                <Play />
                Start tour
              </Button>
            )}
          </div>
        )}
      </div>
      {view.warning && (
        <span className="flex items-center gap-1 text-xs text-amber-300">
          <AlertTriangle className="size-3.5 shrink-0" />
          {view.warning}
        </span>
      )}
      {view.progress !== null && (
        <div
          className="h-1.5 overflow-hidden rounded-full bg-white/10"
          role="progressbar"
          aria-label="Tour progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(view.progress * 100)}
        >
          <div
            className="h-full rounded-full bg-emerald-400/80"
            style={{ width: `${Math.round(view.progress * 100)}%` }}
          />
        </div>
      )}
      {notes.map((note) => (
        <span key={note} className="flex items-center gap-1 text-xs text-amber-300">
          <AlertTriangle className="size-3.5 shrink-0" />
          {note}
        </span>
      ))}
    </div>
  )
}
