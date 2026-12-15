/**
 * The run, first on Teleop's toolbar: one word for where Teleop is (Ready,
 * Starting, Waiting, Stopped), and a popover to start and stop it. The robot
 * computer starts Teleop by itself, so **Stop** is for powering down and
 * **Start** for coming back.
 */
import { useState } from "react"
import { Loader2, Play, RefreshCw, Square } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Switch } from "@/components/ui/switch"
import { SimRobotPicker, type SimRobot } from "@/components/sim-robot-picker"
import { OverlayPopover } from "@/components/teleop/overlay"
import type { RunTone, RunView } from "@/lib/run-view"
import { cn } from "@/lib/utils"

const DOT: Record<RunTone, string> = {
  ready: "bg-emerald-400",
  busy: "bg-sky-400",
  idle: "bg-white/40",
  warn: "bg-amber-400",
  bad: "bg-red-400",
}

export function RunMenu({
  view,
  busy,
  sim,
  onSimChange,
  simRobot,
  onSimRobotChange,
  locked,
  onStart,
  onStop,
  onRecheck,
}: {
  view: RunView
  /** A start or stop the page sent is on its way. */
  busy: boolean
  /** The next Start runs in simulation. */
  sim: boolean
  onSimChange: (sim: boolean) => void
  simRobot: SimRobot
  onSimRobotChange: (robot: SimRobot) => void
  /** The robot is locked until the motors read off. */
  locked: boolean
  onStart: () => void
  onStop: () => void
  onRecheck: () => void
}) {
  const [open, setOpen] = useState(false)
  const working = busy || view.tone === "busy"
  return (
    <OverlayPopover
      label={view.label}
      icon={
        working ? (
          <Loader2 className="animate-spin" />
        ) : (
          <span aria-hidden className={cn("size-2 shrink-0 rounded-full", DOT[view.tone])} />
        )
      }
      title="Start or stop Teleop"
      open={open}
      onOpenChange={setOpen}
    >
      <div className="flex flex-col gap-1">
        <span className="text-sm font-medium text-white/90">Teleop</span>
        <p data-testid="run-detail" className="leading-relaxed text-white/60">
          {view.detail ??
            "Axol is ready. The arms hold their pose until you move them. The lift and base move only while you hold their controls."}
        </p>
      </div>

      {view.canStop && (
        <Button variant="destructive" size="sm" disabled={busy} onClick={onStop}>
          {busy ? <Loader2 className="animate-spin" /> : <Square />} Stop Teleop
        </Button>
      )}

      {locked && (
        <Button variant="outline" size="sm" disabled={busy} onClick={onRecheck}>
          {busy ? <Loader2 className="animate-spin" /> : <RefreshCw />} Check motors again
        </Button>
      )}

      {view.canStart && (
        <>
          <Button size="sm" disabled={busy} onClick={onStart}>
            {busy ? <Loader2 className="animate-spin" /> : <Play />}{" "}
            {sim ? "Start in simulation" : "Start Teleop"}
          </Button>
          <label className="flex items-center justify-between gap-3 border-t border-white/10 pt-3 text-white/60">
            <span>
              Simulation
              <span className="block text-[11px] text-white/40">
                Try Teleop without moving the robot.
              </span>
            </span>
            <Switch aria-label="Simulation" checked={sim} onChange={onSimChange} />
          </label>
          {sim && <SimRobotPicker value={simRobot} onChange={onSimRobotChange} />}
        </>
      )}
    </OverlayPopover>
  )
}
