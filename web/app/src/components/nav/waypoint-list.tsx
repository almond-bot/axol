/**
 * The saved waypoints, mirroring the pins on the map. Click one to select it
 * and show it on the map, with its path from the robot. The selected one can
 * be renamed, sent to, added to a route, or deleted.
 */
import { useState } from "react"
import { ListPlus, MapPin, Play, Trash2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { pathSummary } from "@/lib/nav-ui"
import { cn } from "@/lib/utils"
import { type NavController, type NavPreviewView } from "./use-nav-controller"

/** One line about a preview: planning, its length and time, or why it can't. */
export function PreviewLine({ preview }: { preview: NavPreviewView | null }) {
  if (!preview) return null
  if (preview.loading) return <span className="text-xs text-white/45">Planning a path…</span>
  if (!preview.ok)
    return <span className="text-xs text-amber-300">{preview.message ?? "No path there."}</span>
  return (
    <span className="text-xs text-white/60">
      Path: {pathSummary(preview.length, preview.eta)}
      {preview.message ? `. ${preview.message}` : ""}
    </span>
  )
}

function NameField({ name, onRename }: { name: string; onRename: (to: string) => void }) {
  const [value, setValue] = useState(name)
  const commit = () => {
    if (value.trim() && value.trim() !== name) onRename(value)
    else setValue(name)
  }
  return (
    <Input
      aria-label="Waypoint name"
      value={value}
      onChange={(e) => setValue(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit()
        if (e.key === "Escape") setValue(name)
      }}
      className="h-8"
    />
  )
}

export function WaypointList({ ctl }: { ctl: NavController }) {
  const { waypoints } = ctl.nav
  if (waypoints.length === 0)
    return (
      <p className="text-xs text-white/45" data-testid="nav-waypoints">
        No waypoints yet. Press Add waypoint and click the map, or drive the robot somewhere and
        press Save position.
      </p>
    )
  return (
    <ul className="flex flex-col gap-1" data-testid="nav-waypoints" aria-label="Waypoints">
      {waypoints.map((w) => {
        const selected = ctl.selected === w.name
        const preview = selected && ctl.preview?.key === `wp:${w.name}` ? ctl.preview : null
        return (
          <li
            key={w.name}
            className={cn(
              "rounded-md border",
              selected ? "border-white/25 bg-white/[0.05]" : "border-transparent"
            )}
          >
            <button
              type="button"
              className="flex w-full items-center gap-2 px-2 py-1.5 text-left text-sm text-white/85 hover:text-white"
              onClick={() => ctl.select(selected ? null : w.name, !selected)}
              aria-pressed={selected}
            >
              <MapPin className="size-3.5 shrink-0 text-sky-300" />
              <span className="min-w-0 truncate">{w.name}</span>
              {ctl.route.includes(w.name) && (
                <span className="ml-auto font-mono text-[0.65rem] text-white/45">
                  Stop {ctl.route.indexOf(w.name) + 1}
                </span>
              )}
            </button>
            {selected && (
              <div className="flex flex-col gap-2 px-2 pb-2">
                <NameField key={w.name} name={w.name} onRename={(to) => ctl.rename(w.name, to)} />
                <PreviewLine preview={preview} />
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    size="sm"
                    disabled={!ctl.canGo || ctl.driving}
                    onClick={() => ctl.goTo(w.name)}
                  >
                    <Play />
                    Go
                  </Button>
                  <Button variant="outline" size="sm" onClick={() => ctl.addToRoute(w.name)}>
                    <ListPlus />
                    Add to route
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    className="ml-auto"
                    onClick={() => ctl.remove(w.name)}
                  >
                    <Trash2 />
                    Delete
                  </Button>
                </div>
                {!ctl.driving && (
                  <p className="text-xs text-white/40">
                    Drag the pin on the map to move it, or its white dot to turn it.
                  </p>
                )}
              </div>
            )}
          </li>
        )
      })}
    </ul>
  )
}
