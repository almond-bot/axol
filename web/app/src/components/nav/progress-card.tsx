/**
 * The drive in progress: where the robot is going, how far and how long,
 * which stop of a route, and **Stop**. While it waits for something in its
 * way, it says for how long and offers **Retry** and **Cancel**. After a
 * stop it couldn't reach, **Retry** tries again.
 */
import { AlertTriangle, Check, Loader2, RotateCcw, Square } from "lucide-react"
import { Button } from "@/components/ui/button"
import { progressView } from "@/lib/nav-ui"
import { cn } from "@/lib/utils"
import { type NavController } from "./use-nav-controller"

export function ProgressCard({ ctl }: { ctl: NavController }) {
  const view = progressView(ctl.nav)
  if (!view) return null
  const { state } = ctl.nav
  const blocked = state === "blocked"
  return (
    <div
      data-testid="nav-progress"
      className={cn(
        "flex flex-col gap-2 rounded-lg border px-3 py-2.5",
        view.tone === "ok" && "border-emerald-400/25 bg-emerald-400/[0.06]",
        view.tone === "wait" && "border-amber-400/30 bg-amber-400/[0.07]",
        view.tone === "bad" && "border-red-400/30 bg-red-400/[0.07]"
      )}
    >
      <div className="flex items-start gap-2">
        {state === "driving" && (
          <Loader2 className="mt-0.5 size-4 shrink-0 animate-spin text-emerald-300" />
        )}
        {state === "arrived" && <Check className="mt-0.5 size-4 shrink-0 text-emerald-300" />}
        {(blocked || state === "failed") && (
          <AlertTriangle
            className={cn("mt-0.5 size-4 shrink-0", blocked ? "text-amber-300" : "text-red-300")}
          />
        )}
        <div className="flex min-w-0 flex-col gap-0.5">
          <span className="text-sm text-white/90">{view.title}</span>
          {view.detail && <span className="text-xs text-white/60">{view.detail}</span>}
          {view.stops && <span className="text-xs text-white/45">{view.stops}</span>}
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {ctl.driving && !blocked && (
          <Button variant="destructive" className="flex-1" onClick={ctl.stop}>
            <Square />
            Stop
          </Button>
        )}
        {blocked && (
          <>
            <Button size="sm" onClick={ctl.retry} title="Look for another way now">
              <RotateCcw />
              Retry
            </Button>
            <Button variant="destructive" size="sm" onClick={ctl.stop}>
              <Square />
              Cancel
            </Button>
          </>
        )}
        {state === "failed" && (
          <Button size="sm" onClick={ctl.retry} title="Try the same stop again">
            <RotateCcw />
            Retry
          </Button>
        )}
      </div>
    </div>
  )
}
