/**
 * The lidar map's controls, shared by the Sensors page and Jog: pick the live
 * map or a saved one, reset it, and save the live map for navigation. The map
 * is shared by everyone viewing it, so these act on the same map on both
 * pages.
 */
import { useEffect, useState, type ReactNode } from "react"
import { AlertTriangle, Check, Loader2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectOption } from "@/components/ui/select"
import { fetchSavedMaps, type LidarMapStatus } from "@/lib/lidar-map"
import { type LidarMapCommand } from "@/lib/lidar-stream"
import { apiUrl } from "@/lib/supervisor"

const LIVE = "__live__"

export function MapToolbar({
  enabled,
  mapStatus,
  send,
  label = true,
  children,
}: {
  /** A lidar is set up, so there is a map to control. */
  enabled: boolean
  mapStatus: LidarMapStatus | null
  send: (command: LidarMapCommand) => void
  /** Show the "Map" label before the controls. */
  label?: boolean
  /** Controls for the right end of the row. */
  children?: ReactNode
}) {
  const [savedMaps, setSavedMaps] = useState<string[]>([])
  const [naming, setNaming] = useState(false)
  const [mapName, setMapName] = useState("")
  const save = mapStatus?.save ?? null
  const source = mapStatus?.source ?? null
  // Look again once a save adds a map.
  const savedName = save?.state === "saved" ? save.name : null

  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    fetchSavedMaps(apiUrl("/api/lidar/maps")).then((maps) => {
      if (cancelled) return
      setSavedMaps(maps)
      // A save went through: close the name form.
      if (savedName) setNaming(false)
    })
    return () => {
      cancelled = true
    }
  }, [enabled, savedName])

  const saveMap = (overwrite = false) => {
    const name = mapName.trim()
    if (!name) return
    send({ type: "save-map", name, overwrite })
  }

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <div className="flex flex-wrap items-center gap-3">
          {label && (
            <span className="font-mono text-xs tracking-widest text-white/40 uppercase">Map</span>
          )}
          {enabled && (
            <>
              <Select
                aria-label="Map"
                value={source ?? LIVE}
                onChange={(e) =>
                  send({
                    type: "map-source",
                    source: e.target.value === LIVE ? null : e.target.value,
                  })
                }
                className="h-8 w-48"
                title="Build a map as you drive, or find the robot on a saved map"
              >
                <SelectOption value={LIVE} label="Live map" />
                {savedMaps.map((name) => (
                  <SelectOption key={name} value={name} label={`Saved: ${name}`} />
                ))}
                {source && !savedMaps.includes(source) && (
                  <SelectOption value={source} label={`Saved: ${source}`} />
                )}
              </Select>
              <Button
                variant="outline"
                size="sm"
                onClick={() => send({ type: "reset-map" })}
                title={
                  source
                    ? "Search for the robot on the map again"
                    : "Clear the map and start again from here"
                }
              >
                {source ? "Find robot" : "Reset map"}
              </Button>
              {!source && (
                <Button
                  variant="outline"
                  size="sm"
                  disabled={!mapStatus?.canSave || save?.state === "saving"}
                  onClick={() => setNaming((v) => !v)}
                  title="Save the map so the robot can navigate on it"
                >
                  Save map
                </Button>
              )}
            </>
          )}
        </div>
        {children}
      </div>

      {enabled && !source && naming && (
        <form
          className="flex flex-wrap items-center gap-2"
          onSubmit={(e) => {
            e.preventDefault()
            saveMap()
          }}
        >
          <Input
            aria-label="Map name"
            placeholder="Map name, like office"
            value={mapName}
            onChange={(e) => setMapName(e.target.value)}
            className="h-8 w-56"
            autoFocus
          />
          <Button type="submit" size="sm" disabled={!mapName.trim() || save?.state === "saving"}>
            Save
          </Button>
          <Button type="button" variant="ghost" size="sm" onClick={() => setNaming(false)}>
            Cancel
          </Button>
          <span className="text-xs text-white/45">
            The map starts where you last pressed Reset map.
          </span>
        </form>
      )}

      {enabled && !source && save && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {save.state === "saving" && (
            <span className="flex items-center gap-1 text-white/55">
              <Loader2 className="size-3.5 animate-spin" />
              Saving the map as {save.name}…
            </span>
          )}
          {save.state === "saved" && (
            <span className="flex items-center gap-1 text-emerald-300">
              <Check className="size-3.5" />
              Saved as {save.name}. Navigate on it with <code>axol nav.run {save.name}</code>.
            </span>
          )}
          {save.state === "exists" && (
            <>
              <span className="flex items-center gap-1 text-amber-300">
                <AlertTriangle className="size-3.5" />
                {save.error}
              </span>
              <Button variant="outline" size="sm" onClick={() => saveMap(true)}>
                Replace it
              </Button>
            </>
          )}
          {save.state === "error" && (
            <span className="flex items-center gap-1 text-amber-300">
              <AlertTriangle className="size-3.5" />
              {save.error}
            </span>
          )}
        </div>
      )}
    </>
  )
}
