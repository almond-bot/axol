import { Loader2 } from "lucide-react"
import { Switch } from "@/components/ui/switch"
import { motorsHint } from "@/lib/keep-ready"
import type { MotorsState } from "@/lib/supervisor"

/**
 * The running Teleop's arm motors: on (the arms move to rest, then follow the
 * headset and the page) or off (the arms move to rest, then hang free).
 * Teleop, the cameras and the 3D scene keep running either way.
 */
export function MotorsSwitch({
  motors,
  busy = false,
  onChange,
}: {
  motors: MotorsState
  /** A switch this page asked for is on its way. */
  busy?: boolean
  onChange: (on: boolean) => void
}) {
  const changing = busy || motors.changing !== null
  const checked = motors.changing ? motors.changing === "on" : motors.on
  const hint = motorsHint(motors)
  return (
    <div className="flex flex-col items-end gap-1" data-testid="motors-switch">
      <div className="flex items-center gap-2 text-sm font-medium text-white/85">
        {changing && <Loader2 className="size-4 animate-spin text-white/60" />}
        <span>Motors</span>
        <Switch checked={checked} disabled={changing} onChange={onChange} aria-label="Motors" />
      </div>
      {hint && <p className="max-w-72 text-right text-xs text-white/60">{hint}</p>}
      {motors.error && (
        <p className="max-w-72 text-right text-xs text-red-300" role="alert">
          {motors.error}
        </p>
      )}
    </div>
  )
}
