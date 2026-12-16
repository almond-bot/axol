/**
 * The lidar map's controls, shared by the Sensors page and Teleop: pick the live
 * map or a saved one, reset it, save the live map for navigation, update
 * a saved map with what the robot sees now, and delete saved maps. The map is
 * shared by everyone viewing it, so these act on the same map on both pages.
 *
 * Update map also starts a tour: the robot drives around the saved map so
 * the lidar sees all of it (see `MapTourPanel`).
 *
 * When the lidar starts, the robot looks for a saved map it is on and
 * switches to it; the toolbar then says which map it found.
 */
import { useEffect, useState, type ReactNode } from "react"
import { AlertTriangle, Check, Loader2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectOption } from "@/components/ui/select"
import { deleteSavedMap, fetchSavedMaps, type LidarMapStatus } from "@/lib/lidar-map"
import { type LidarMapCommand } from "@/lib/lidar-stream"
import { apiUrl } from "@/lib/supervisor"
import { MapTourPanel } from "./map-tour"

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
  const [deleting, setDeleting] = useState(false)
  const [toDelete, setToDelete] = useState("")
  const [deleteError, setDeleteError] = useState<string | null>(null)
  const save = mapStatus?.save ?? null
  const source = mapStatus?.source ?? null
  const updating = source !== null && (mapStatus?.updating ?? false)
  // A live map, or an update of a saved one, can be saved.
  const canEdit = !source || updating
  // Look again once a save adds a map.
  const savedName = save?.state === "saved" ? save.name : null
  // The tour of a map being updated (a robot that can tour reports `nav`).
  const tourNav = updating ? (mapStatus?.nav ?? null) : null
  const tourDone = tourNav?.tour?.state === "done"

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

  // The map in use can't be deleted.
  const deletable = savedMaps.filter((name) => name !== source)
  const target = deletable.includes(toDelete) ? toDelete : (deletable[0] ?? "")
  // Named only while the robot is on the map, not while it is still looking.
  const onMap = mapStatus?.state === "ok" || mapStatus?.state === "weak"
  const found =
    onMap && mapStatus?.found && mapStatus.found.name === source ? mapStatus.found : null

  const deleteMap = async () => {
    if (!target) return
    if (!window.confirm(`Delete the map ${target}? This can't be undone.`)) return
    const result = await deleteSavedMap(apiUrl("/api/lidar/maps"), target)
    if ("error" in result) {
      setDeleteError(result.error)
      return
    }
    setSavedMaps(result.maps)
    setDeleteError(null)
    setDeleting(false)
  }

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
                  updating
                    ? "Drop the changes and find the robot on the map again"
                    : source
                      ? "Start the search for the robot over now"
                      : "Clear the map and start again from here"
                }
              >
                {updating ? "Start over" : source ? "Find robot" : "Reset map"}
              </Button>
              {source && !updating && (
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => send({ type: "update-map", update: true, tour: true })}
                  title="The robot drives around this map and adds what it sees now"
                >
                  Update map
                </Button>
              )}
              {canEdit && (
                <Button
                  variant={tourDone ? "default" : "outline"}
                  size="sm"
                  disabled={!mapStatus?.canSave || save?.state === "saving"}
                  onClick={() => {
                    if (updating && !mapName.trim() && source) setMapName(source)
                    setNaming((v) => !v)
                  }}
                  title="Save the map so the robot can navigate on it"
                >
                  Save map
                </Button>
              )}
              {savedMaps.length > 0 && (
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => {
                    setDeleteError(null)
                    setDeleting((v) => !v)
                  }}
                  title="Delete a saved map"
                >
                  Delete map
                </Button>
              )}
              {updating && (
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={save?.state === "saving"}
                  onClick={() => {
                    setNaming(false)
                    send({ type: "update-map", update: false })
                  }}
                  title="Drop the changes and go back to the saved map"
                >
                  Cancel update
                </Button>
              )}
            </>
          )}
        </div>
        {children}
      </div>

      {enabled && tourNav && <MapTourPanel nav={tourNav} send={send} />}

      {enabled && found && (
        <div className="flex items-center gap-1 text-xs text-emerald-300">
          <Check className="size-3.5" />
          Found the robot on the saved map {found.name}.
        </div>
      )}

      {enabled && deleting && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {deletable.length > 0 ? (
            <>
              <Select
                aria-label="Map to delete"
                value={target}
                onChange={(e) => setToDelete(e.target.value)}
                className="h-8 w-48"
              >
                {deletable.map((name) => (
                  <SelectOption key={name} value={name} label={name} />
                ))}
              </Select>
              <Button variant="destructive" size="sm" onClick={() => void deleteMap()}>
                Delete
              </Button>
            </>
          ) : null}
          <Button variant="ghost" size="sm" onClick={() => setDeleting(false)}>
            Cancel
          </Button>
          {source && (
            <span className="text-white/45">To delete {source}, choose Live map first.</span>
          )}
          {deleteError && (
            <span className="flex items-center gap-1 text-amber-300">
              <AlertTriangle className="size-3.5" />
              {deleteError}
            </span>
          )}
        </div>
      )}

      {enabled && canEdit && naming && (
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
            {updating
              ? "Use the same name to replace the map."
              : "The map starts where you last pressed Reset map."}
          </span>
        </form>
      )}

      {enabled && save && (canEdit || save.state === "saved") && (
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
              {source === save.name
                ? `Saved as ${save.name}.`
                : `Saved as ${save.name}. To drive to places on it, choose it in the map list on the Teleop page.`}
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
