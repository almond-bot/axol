/**
 * Driving to places on a saved map: where the robot is, the drive in
 * progress, the tools a map click uses (**Go here**, **Add waypoint**), the
 * waypoint list, a route, and Undo. The 3D view draws the same pins and
 * takes the clicks (`components/nav/nav-layer.tsx`); both share one
 * controller (`useNavController`). The server plans and steers
 * (`almond_axol/serve/nav_api.py`); touching any drive control takes over.
 */
import { useState } from "react"
import { AlertTriangle, Eraser, MapPin, MapPinPlus, Navigation, Play, Undo2, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { LocalizationCard } from "@/components/nav/localization-card"
import { ProgressCard } from "@/components/nav/progress-card"
import { RouteCard } from "@/components/nav/route-card"
import { type NavController } from "@/components/nav/use-nav-controller"
import { PreviewLine, WaypointList } from "@/components/nav/waypoint-list"
import { type NavMapUpkeep } from "@/lib/nav-protocol"
import { editLabel, type NavTool } from "@/lib/nav-ui"

const HINTS: Record<Exclude<NavTool, "select" | "set-position">, string> = {
  "go-here": "Click the map where the robot should go. Drag to set the way it faces.",
  "add-waypoint": "Click the map where the waypoint goes, and drag the way the robot should face.",
}

function NameForm({
  initial,
  label,
  onSave,
  onCancel,
}: {
  initial: string
  label: string
  onSave: (name: string) => void
  onCancel: () => void
}) {
  const [name, setName] = useState(initial)
  return (
    <form
      className="flex flex-wrap items-center gap-2"
      onSubmit={(e) => {
        e.preventDefault()
        if (name.trim()) onSave(name)
      }}
    >
      <Input
        aria-label={label}
        value={name}
        onChange={(e) => setName(e.target.value)}
        onFocus={(e) => e.target.select()}
        className="h-8 w-52"
        autoFocus
      />
      <Button type="submit" size="sm" disabled={!name.trim()}>
        Save
      </Button>
      <Button type="button" variant="ghost" size="sm" onClick={onCancel}>
        Cancel
      </Button>
    </form>
  )
}

function when(seconds: number): string {
  return new Date(seconds * 1000).toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  })
}

/** What the robot last changed on the saved map, with Undo map change. */
function MapUpkeepLine({
  upkeep,
  driving,
  onUndo,
}: {
  upkeep: NavMapUpkeep
  driving: boolean
  onUndo: () => void
}) {
  const { last, pending, busy, error } = upkeep
  let text = "Keeping the map up to date. No changes saved yet."
  if (busy) text = "Saving map changes..."
  else if (last?.kind === "restore") text = `Earlier map put back ${when(last.time)}.`
  else if (last)
    text = `Map updated ${when(last.time)}: ${last.added ?? 0} cells added, ${last.removed ?? 0} removed.`
  const waiting = !busy && (pending.added > 0 || pending.removed > 0)
  return (
    <div
      className="flex flex-wrap items-center gap-2 text-xs text-white/45"
      data-testid="nav-map-upkeep"
    >
      <span className="min-w-0 flex-1">
        {text}
        {waiting && " More changes are saved when the robot is parked."}
      </span>
      {last?.canUndo && !busy && (
        <Button
          variant="outline"
          size="sm"
          disabled={driving}
          onClick={onUndo}
          title="Put back the map from before this change"
        >
          <Undo2 />
          Undo map change
        </Button>
      )}
      {error && <span className="w-full text-amber-300">{error}</span>}
    </div>
  )
}

export function NavControls({ ctl }: { ctl: NavController }) {
  const [savingHere, setSavingHere] = useState(false)
  const { nav, tool } = ctl
  const placingSpot = tool === "go-here" && ctl.draft !== null
  const spotPreview = ctl.preview?.key === "spot" ? ctl.preview : null

  return (
    <div className="flex flex-col gap-3 border-t border-white/10 pt-3" data-testid="nav-controls">
      <LocalizationCard ctl={ctl} />
      <ProgressCard ctl={ctl} />

      {!ctl.driving && (
        <div className="flex flex-wrap items-center gap-2" data-testid="nav-tools">
          <Button
            variant={tool === "go-here" ? "secondary" : "outline"}
            size="sm"
            aria-pressed={tool === "go-here"}
            disabled={!ctl.canGo}
            onClick={() => ctl.setTool("go-here")}
            title="Click a spot on the map, and drag the way the robot should face"
          >
            <Navigation />
            Go here
          </Button>
          <Button
            variant={tool === "add-waypoint" ? "secondary" : "outline"}
            size="sm"
            aria-pressed={tool === "add-waypoint"}
            onClick={() => ctl.setTool("add-waypoint")}
            title="Click the map to add a waypoint there"
          >
            <MapPinPlus />
            Add waypoint
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={nav.localization.state !== "ok"}
            onClick={() => setSavingHere((v) => !v)}
            title="Save where the robot is now as a waypoint"
          >
            <MapPin />
            Save position
          </Button>
        </div>
      )}

      {tool === "select" && ctl.canGo && !ctl.driving && !ctl.naming && (
        <p className="text-xs text-white/55">
          Click the map to drive there. Drag to turn the view.
        </p>
      )}

      {(tool === "go-here" || tool === "add-waypoint") && !ctl.naming && !placingSpot && (
        <p className="text-xs text-white/55">{HINTS[tool]} Esc cancels.</p>
      )}

      {placingSpot && (
        <div className="flex flex-col gap-2" data-testid="nav-spot">
          <PreviewLine preview={spotPreview} />
          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              disabled={!ctl.canGo || !spotPreview || spotPreview.loading || !spotPreview.ok}
              onClick={ctl.goToDraft}
            >
              <Play />
              Go
            </Button>
            <Button variant="ghost" size="sm" onClick={ctl.cancel}>
              Cancel
            </Button>
            <span className="text-xs text-white/45">Click the map to move the spot.</span>
          </div>
        </div>
      )}

      {ctl.naming && (
        <NameForm
          key={`${ctl.draft?.x}:${ctl.draft?.y}`}
          initial={ctl.defaultName}
          label="New waypoint name"
          onSave={ctl.saveDraft}
          onCancel={ctl.cancel}
        />
      )}

      {savingHere && !ctl.driving && (
        <NameForm
          initial={ctl.defaultName}
          label="Name for this position"
          onSave={(name) => {
            ctl.savePosition(name)
            setSavingHere(false)
          }}
          onCancel={() => setSavingHere(false)}
        />
      )}

      <WaypointList ctl={ctl} />
      <RouteCard ctl={ctl} />

      {ctl.lastEdit && (
        <div className="flex items-center gap-2 text-xs text-white/55" data-testid="nav-undo">
          <span className="min-w-0 truncate">{editLabel(ctl.lastEdit)}.</span>
          <Button variant="ghost" size="sm" onClick={ctl.undo} title="Undo (Ctrl+Z)">
            <Undo2 />
            Undo
          </Button>
        </div>
      )}

      {ctl.error && (
        <p className="flex items-center gap-1.5 text-xs text-amber-300" role="alert">
          <AlertTriangle className="size-3.5 shrink-0" />
          <span className="min-w-0">{ctl.error}</span>
          <button
            type="button"
            className="ml-auto text-white/40 hover:text-white/70"
            aria-label="Dismiss"
            onClick={ctl.dismissError}
          >
            <X className="size-3.5" />
          </button>
        </p>
      )}
      {nav.driveBlocker && <p className="text-xs text-white/45">{nav.driveBlocker}</p>}
      {nav.obstacles > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-xs text-white/45">
          <span className="min-w-0 flex-1">
            The robot drives around the pink squares. They mark things that aren't on the saved map.
          </span>
          <Button
            variant="outline"
            size="sm"
            onClick={ctl.clearObstacles}
            title="Forget the pink squares once the things they mark are gone"
          >
            <Eraser />
            Clear remembered obstacles
          </Button>
        </div>
      )}
      {nav.mapUpkeep && (
        <MapUpkeepLine upkeep={nav.mapUpkeep} driving={ctl.driving} onUndo={ctl.undoMapChange} />
      )}
    </div>
  )
}
