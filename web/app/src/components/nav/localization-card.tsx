/**
 * Where the robot is on the map, in plain words, and **Set position** to
 * tell it: click where it stands on the map and drag the way it faces.
 */
import { Crosshair, Loader2, MapPinned } from "lucide-react"
import { Button } from "@/components/ui/button"
import { localizationView } from "@/lib/nav-ui"
import { cn } from "@/lib/utils"
import { type NavController } from "./use-nav-controller"

export function LocalizationCard({ ctl }: { ctl: NavController }) {
  const view = localizationView(ctl.nav)
  const setting = ctl.tool === "set-position"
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
          {view.tone === "wait" ? (
            <Loader2 className="size-3.5 animate-spin" />
          ) : (
            <MapPinned className="size-3.5" />
          )}
          {view.text}
        </span>
        <Button
          variant={setting ? "secondary" : view.lost ? "default" : "outline"}
          size="sm"
          className="ml-auto"
          aria-pressed={setting}
          disabled={ctl.driving}
          onClick={() => ctl.setTool("set-position")}
          title="Click where the robot is on the map, then drag the way it faces"
        >
          <Crosshair />
          Set position
        </Button>
      </div>
      {setting && (
        <p className="text-xs text-white/55">
          Click where the robot is on the map, then drag the way it faces. Esc cancels.
        </p>
      )}
      {view.lost && !setting && (
        <p className="text-xs text-white/45">
          Press Set position, or drive the robot to a mapped area and press Find robot.
        </p>
      )}
    </div>
  )
}
