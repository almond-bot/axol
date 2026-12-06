/**
 * What to do next with the lidar map, when there is no saved map to drive on:
 * how to make one, or how to finish updating one. On a saved map the
 * navigation controls take over.
 */
import { Info } from "lucide-react"
import { type LidarMapStatus } from "@/lib/lidar-map"

export function MapGuide({ mapStatus }: { mapStatus: LidarMapStatus | null }) {
  if (!mapStatus) return null
  let text: string | null = null
  if (mapStatus.source === null) {
    text =
      mapStatus.points > 0
        ? "Making a new map. Drive slowly through every area and doorway, then press Save map. To drive to places instead, choose a saved map in Map."
        : "To drive to places, choose a saved map in Map. To make a new map, press Reset map where the map should start, then drive slowly around the space."
  } else if (mapStatus.updating) {
    text =
      "Drive slowly past what changed. Start and finish where nothing changed, then press Save map."
  }
  if (!text) return null
  return (
    <p className="flex items-start gap-1.5 text-xs text-white/50" data-testid="map-guide">
      <Info className="mt-0.5 size-3.5 shrink-0" />
      {text}
    </p>
  )
}
