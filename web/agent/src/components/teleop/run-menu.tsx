/**
 * The run, first on Teleop's toolbar. The **Motors** switch turns the arm
 * motors on (the arms go to rest) and off (after going to rest). Next to it,
 * one word says where Teleop is (Ready, Motors off, Starting, Waiting), with a
 * menu that explains it and stops or starts Teleop. A page that the robot
 * computer doesn't serve also names the address it talks to there, and can
 * switch to another one.
 */
import { useState } from "react"
import { Loader2, Play, RefreshCw, Server, Square } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Switch } from "@/components/ui/switch"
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
  pending,
  locked,
  onMotors,
  onStopTeleop,
  onStartTeleop,
  onRecheck,
  host = null,
  onChangeHost,
}: {
  view: RunView
  /** A start or stop the page sent is on its way. */
  busy: boolean
  /** Where the operator just put the switch, until the host answers. */
  pending: boolean | null
  /** The robot is locked until the motors read off. */
  locked: boolean
  onMotors: (on: boolean) => void
  onStopTeleop: () => void
  onStartTeleop: () => void
  onRecheck: () => void
  /** The robot computer's address, on a page it doesn't serve. Null hides it. */
  host?: string | null
  onChangeHost?: () => void
}) {
  const [open, setOpen] = useState(false)
  const working = busy || view.tone === "busy"
  const motorsOn = pending ?? view.motorsOn
  return (
    <>
      <label
        title={
          motorsOn
            ? "Move the arms to rest, then turn the motors off"
            : "Turn the motors on and move the arms to rest"
        }
        className={cn(
          "flex h-8 items-center gap-2 rounded-md border bg-black/65 pr-1.5 pl-2.5 text-xs backdrop-blur transition-colors",
          // On a small screen the switch and the stop buttons share the first line.
          "compact:order-first bar-flow:order-first pointer-coarse:min-h-11",
          motorsOn ? "border-[#eff483]/50 text-[#eff483]" : "border-white/15 text-white/80"
        )}
      >
        Motors
        <Switch
          aria-label="Motors"
          checked={motorsOn}
          disabled={busy || !view.canSwitchMotors}
          onChange={onMotors}
        />
      </label>

      <OverlayPopover
        label={
          // The switch and the dot say as much: leave the room to the stop buttons.
          <span
            className={cn(
              view.motorsInTeleop &&
                (view.tone === "ready" || view.tone === "idle") &&
                "bar-flow:sr-only"
            )}
          >
            {view.label}
          </span>
        }
        icon={
          working ? (
            <Loader2 className="animate-spin" />
          ) : (
            <span aria-hidden className={cn("size-2 shrink-0 rounded-full", DOT[view.tone])} />
          )
        }
        title="Teleop status"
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

        {view.canStopTeleop && (
          <div className="flex flex-col gap-1.5 border-t border-white/10 pt-2">
            <p className="leading-relaxed text-white/60">
              Stop Teleop to use the robot or the cameras from a terminal.
            </p>
            <Button
              variant="outline"
              size="sm"
              disabled={busy}
              onClick={() => {
                setOpen(false)
                onStopTeleop()
              }}
            >
              <Square /> Stop Teleop
            </Button>
          </div>
        )}
        {view.canStartTeleop && (
          <Button
            variant="outline"
            size="sm"
            disabled={busy}
            onClick={() => {
              setOpen(false)
              onStartTeleop()
            }}
          >
            <Play /> Start Teleop
          </Button>
        )}

        {locked && (
          <Button variant="outline" size="sm" disabled={busy} onClick={onRecheck}>
            {busy ? <Loader2 className="animate-spin" /> : <RefreshCw />} Check motors again
          </Button>
        )}

        {host && onChangeHost && (
          <div className="flex flex-col gap-1.5 border-t border-white/10 pt-2">
            <p data-testid="run-host" className="truncate text-white/60" title={host}>
              Robot computer: <span className="text-white/90">{host}</span>
            </p>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                setOpen(false)
                onChangeHost()
              }}
            >
              <Server /> Change robot computer
            </Button>
          </div>
        )}
      </OverlayPopover>
    </>
  )
}
