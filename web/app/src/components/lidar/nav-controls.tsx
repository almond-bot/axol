/**
 * Driving to goals on a saved map, under Jog's map controls: pick a goal on
 * the map, go to a saved waypoint, save where the robot is, and stop. The
 * server plans the path and steers the base (`almond_axol/serve/lidar_link.py`);
 * touching any drive control takes over from it.
 */
import { useState } from "react"
import { AlertTriangle, Crosshair, Loader2, MapPin, Play, Square } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectOption } from "@/components/ui/select"
import { navActive, type NavStatus } from "@/lib/lidar-map"
import { type LidarMapCommand } from "@/lib/lidar-stream"
import { cn } from "@/lib/utils"

/** How the status line looks for each drive state. */
function tone(state: string): string {
  if (state === "driving" || state === "arrived") return "text-emerald-300"
  if (state === "blocked" || state === "failed" || state === "not localized")
    return "text-amber-300"
  return "text-white/55"
}

export function NavControls({
  nav,
  send,
  picking,
  onPickingChange,
  draftGoal = null,
  onStartGoal,
}: {
  nav: NavStatus
  send: (command: LidarMapCommand) => void
  /** Clicks on the map set the goal. */
  picking: boolean
  onPickingChange: (picking: boolean) => void
  /** The goal picked on the map, waiting for Start driving. */
  draftGoal?: { x: number; y: number } | null
  /** Drive to the picked goal. */
  onStartGoal?: () => void
}) {
  const [chosen, setChosen] = useState("")
  const [naming, setNaming] = useState(false)
  const [name, setName] = useState("")
  const names = nav.waypoints.map((w) => w.name)
  const waypoint = names.includes(chosen) ? chosen : (names[0] ?? "")
  const canGo = nav.driveBlocker === null
  const driving = navActive(nav)

  const saveWaypoint = () => {
    const trimmed = name.trim()
    if (!trimmed) return
    send({ type: "nav-save-waypoint", name: trimmed })
    setChosen(trimmed)
    setName("")
    setNaming(false)
  }

  return (
    <div className="flex flex-col gap-2 border-t border-white/10 pt-3" data-testid="nav-controls">
      <div className="flex items-center gap-2 text-xs">
        {driving && <Loader2 className="size-3.5 shrink-0 animate-spin text-emerald-300" />}
        <span className={cn("min-w-0", tone(nav.state))}>{nav.message}</span>
      </div>
      {nav.error && (
        <p className="flex items-center gap-1 text-xs text-amber-300">
          <AlertTriangle className="size-3.5 shrink-0" />
          {nav.error}
        </p>
      )}
      {nav.driveBlocker && <p className="text-xs text-white/45">{nav.driveBlocker}</p>}
      {nav.obstacles > 0 && (
        <p className="text-xs text-white/45">
          The robot drives around the pink squares. They mark things that aren't on the saved map.
        </p>
      )}

      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant={picking ? "secondary" : "outline"}
          size="sm"
          disabled={!canGo}
          aria-pressed={picking}
          onClick={() => onPickingChange(!picking)}
          title="Click the map where the robot should go"
        >
          <Crosshair />
          Pick goal
        </Button>
        <Button
          variant="destructive"
          size="sm"
          disabled={!driving}
          onClick={() => {
            onPickingChange(false)
            send({ type: "nav-stop" })
          }}
        >
          <Square />
          Stop
        </Button>
        {picking && !draftGoal && (
          <span className="text-xs text-white/55">Click the map where the robot should go.</span>
        )}
      </div>
      {picking && draftGoal && (
        <div className="flex flex-wrap items-center gap-2" data-testid="nav-draft">
          <Button size="sm" disabled={!canGo} onClick={onStartGoal}>
            <Play />
            Start driving
          </Button>
          <Button variant="ghost" size="sm" onClick={() => onPickingChange(false)}>
            Cancel
          </Button>
          <span className="text-xs text-white/55">Click the map to move the goal.</span>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2">
        <Select
          aria-label="Waypoint"
          value={waypoint}
          onChange={(e) => setChosen(e.target.value)}
          disabled={names.length === 0}
          className="h-8 w-44"
        >
          {names.length === 0 && <SelectOption value="" label="No waypoints" />}
          {names.map((n) => (
            <SelectOption key={n} value={n} label={n} />
          ))}
        </Select>
        <Button
          variant="outline"
          size="sm"
          disabled={!canGo || !waypoint}
          onClick={() => {
            onPickingChange(false)
            send({ type: "nav-goto", waypoint })
          }}
        >
          Go
        </Button>
        <Button
          variant="ghost"
          size="sm"
          disabled={!waypoint}
          onClick={() => send({ type: "nav-delete-waypoint", name: waypoint })}
        >
          Delete
        </Button>
        <Button
          variant="outline"
          size="sm"
          onClick={() => setNaming((v) => !v)}
          title="Save where the robot is now as a waypoint"
        >
          <MapPin />
          Save position
        </Button>
      </div>

      {naming && (
        <form
          className="flex flex-wrap items-center gap-2"
          onSubmit={(e) => {
            e.preventDefault()
            saveWaypoint()
          }}
        >
          <Input
            aria-label="Waypoint name"
            placeholder="Waypoint name, like bench"
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="h-8 w-56"
            autoFocus
          />
          <Button type="submit" size="sm" disabled={!name.trim()}>
            Save
          </Button>
          <Button type="button" variant="ghost" size="sm" onClick={() => setNaming(false)}>
            Cancel
          </Button>
        </form>
      )}
    </div>
  )
}
