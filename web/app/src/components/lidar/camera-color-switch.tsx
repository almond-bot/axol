import { Loader2 } from "lucide-react"
import { Switch } from "@/components/ui/switch"
import { cameraColorLine, type LidarColorStatus } from "@/lib/lidar"
import { cn } from "@/lib/utils"

/**
 * Turns camera colors on the live scan on and off, with one line on how it
 * is going. Points the overhead camera doesn't see keep the **Color by**
 * coloring.
 */
export function CameraColorSwitch({
  checked,
  onChange,
  status,
}: {
  checked: boolean
  onChange: (on: boolean) => void
  status: LidarColorStatus | null
}) {
  const line = cameraColorLine(status)
  return (
    <label
      className="flex items-center gap-3 text-xs text-white/55"
      title="Color the scan with what the overhead camera sees"
    >
      <Switch checked={checked} onChange={onChange} aria-label="Camera color" />
      Camera color
      {checked && (
        <span
          className={cn(
            "ml-auto flex items-center gap-1 text-right",
            line.tone === "bad" ? "text-amber-300" : "text-white/45"
          )}
        >
          {line.tone === "wait" && <Loader2 className="size-3.5 animate-spin" />}
          {line.text}
        </span>
      )}
    </label>
  )
}
