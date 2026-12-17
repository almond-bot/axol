/**
 * Where the robot is on the map, in plain words.
 */
import { Loader2, MapPinned } from "lucide-react"
import { localizationView } from "@/lib/nav-ui"
import { cn } from "@/lib/utils"
import { type NavController } from "./use-nav-controller"

export function LocalizationCard({ ctl }: { ctl: NavController }) {
  const view = localizationView(ctl.nav)
  return (
    <div className="flex flex-col gap-1.5" data-testid="nav-localization">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span
          className={cn(
            "flex items-center gap-1.5",
            view.tone === "ok" && "text-emerald-300",
            view.tone === "wait" && "text-white/60",
            view.tone === "bad" && "text-amber-300"
          )}
        >
          {view.looking ? (
            <Loader2 className="size-3.5 animate-spin" />
          ) : (
            <MapPinned className="size-3.5" />
          )}
          {view.text}
        </span>
      </div>
      {view.looking &&
        (view.detail ? (
          <p className="text-xs text-white/60" data-testid="nav-localization-detail">
            {view.detail}
          </p>
        ) : (
          <p className="text-xs text-white/45">
            Keep people and carts away from the robot. If this takes more than a minute, drive it to
            another spot on the map.
          </p>
        ))}
    </div>
  )
}
