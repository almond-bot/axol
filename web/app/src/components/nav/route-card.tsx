/**
 * A route of several waypoints, driven in order. Drag a stop (or use its
 * arrows) to reorder it, turn on **Repeat** to keep going round, and see the
 * whole route's length and time before **Start route**.
 */
import { useState } from "react"
import { ArrowDown, ArrowUp, GripVertical, Play, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Switch } from "@/components/ui/switch"
import { cn } from "@/lib/utils"
import { type NavController } from "./use-nav-controller"
import { PreviewLine } from "./waypoint-list"

export function RouteCard({ ctl }: { ctl: NavController }) {
  const [dragged, setDragged] = useState<number | null>(null)
  const { route } = ctl
  if (route.length === 0) return null
  const preview = ctl.preview?.key === "route" ? ctl.preview : null
  return (
    <div
      className="flex flex-col gap-2 rounded-lg border border-white/10 px-3 py-2.5"
      data-testid="nav-route"
    >
      <span className="font-mono text-xs tracking-widest text-white/40 uppercase">Route</span>
      <ol className="flex flex-col gap-1" aria-label="Route stops">
        {route.map((name, i) => (
          <li
            key={`${name}-${i}`}
            draggable
            onDragStart={() => setDragged(i)}
            onDragOver={(e) => e.preventDefault()}
            onDrop={() => {
              if (dragged !== null) ctl.moveInRoute(dragged, i)
              setDragged(null)
            }}
            onDragEnd={() => setDragged(null)}
            className={cn(
              "flex items-center gap-1.5 rounded-md px-1 py-0.5 text-sm text-white/85",
              dragged === i && "opacity-50"
            )}
          >
            <GripVertical className="size-3.5 shrink-0 cursor-grab text-white/35" />
            <span className="w-5 font-mono text-xs text-white/45">{i + 1}.</span>
            <span className="min-w-0 flex-1 truncate">{name}</span>
            <Button
              variant="ghost"
              size="icon"
              className="size-7"
              aria-label={`Move ${name} up`}
              disabled={i === 0}
              onClick={() => ctl.moveInRoute(i, i - 1)}
            >
              <ArrowUp />
            </Button>
            <Button
              variant="ghost"
              size="icon"
              className="size-7"
              aria-label={`Move ${name} down`}
              disabled={i === route.length - 1}
              onClick={() => ctl.moveInRoute(i, i + 1)}
            >
              <ArrowDown />
            </Button>
            <Button
              variant="ghost"
              size="icon"
              className="size-7"
              aria-label={`Remove ${name} from the route`}
              onClick={() => ctl.removeFromRoute(i)}
            >
              <X />
            </Button>
          </li>
        ))}
      </ol>
      <PreviewLine preview={preview} />
      <div className="flex flex-wrap items-center gap-3">
        <label className="flex items-center gap-2 text-xs text-white/60">
          <Switch checked={ctl.repeat} onChange={ctl.setRepeat} aria-label="Repeat" />
          Repeat
        </label>
        {!preview && (
          <Button variant="ghost" size="sm" onClick={ctl.previewRoute} disabled={ctl.driving}>
            Show path
          </Button>
        )}
        <Button
          size="sm"
          className="ml-auto"
          disabled={!ctl.canGo || ctl.driving}
          onClick={ctl.startRoute}
        >
          <Play />
          Start route
        </Button>
        <Button variant="ghost" size="sm" onClick={ctl.clearRoute}>
          Clear route
        </Button>
      </div>
    </div>
  )
}
