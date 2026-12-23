import { useCallback, useEffect, useState } from "react"
import { CheckCircle2, Hand, Loader2 } from "lucide-react"

import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import {
  ApiRequestError,
  cancelArmIdentification,
  fetchArmIdentification,
  startArmIdentification,
  type ArmIdentificationState,
  type ArmSide,
} from "@/lib/supervisor"

const POLL_MS = 400
/** A start is refused while an earlier wait or check is still finishing. */
const START_ATTEMPTS = 30

const other = (arm: ArmSide): ArmSide => (arm === "left" ? "right" : "left")
const capitalize = (text: string) => text[0].toUpperCase() + text.slice(1)

/**
 * Asks the operator to move one arm so the host learns which is left and
 * which is right. Shown when each arm is on its own CAN adapter.
 */
export function ArmIdentifyDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  // Mounted only while open, so every opening starts fresh.
  return open ? <OpenDialog onClose={onClose} /> : null
}

/**
 * Opens the dialog at any time, for arms on separate adapters. A swapped pair
 * of CAN cables looks the same to the host, so only the operator can tell.
 */
export function IdentifyArmsRow({ onIdentify }: { onIdentify: () => void }) {
  return (
    <div className="flex flex-wrap items-center gap-3 rounded-xl border border-white/10 bg-white/[0.02] p-4">
      <Hand className="size-4 shrink-0 text-white/40" />
      <p className="min-w-0 flex-1 text-sm text-white/60">
        Each arm has its own CAN adapter. If you moved a CAN cable or changed the robot, identify
        the arms again.
      </p>
      <Button variant="outline" size="sm" onClick={onIdentify}>
        Identify arms
      </Button>
    </div>
  )
}

function OpenDialog({ onClose }: { onClose: () => void }) {
  const [arm, setArm] = useState<ArmSide>("left")
  // Set once the operator says which arm the only one answering is.
  const [confirmed, setConfirmed] = useState(false)
  const [run, setRun] = useState(0)
  const [state, setState] = useState<ArmIdentificationState | null>(null)
  const phase = state?.phase ?? "starting"
  const sideNeeded = phase === "waiting" && state?.sideNeeded === true
  const waiting = phase === "waiting" && !sideNeeded

  useEffect(() => {
    let live = true
    let timer = 0
    const later = (fn: () => void) => {
      if (live) timer = window.setTimeout(fn, POLL_MS)
    }
    const poll = async () => {
      try {
        const next = await fetchArmIdentification()
        if (!live) return
        setState(next)
        if (!["starting", "waiting", "saving"].includes(next.phase)) return
      } catch {
        // A missed poll is not news; the next one catches up.
      }
      later(() => void poll())
    }
    const start = async (attempt: number) => {
      try {
        const next = await startArmIdentification(arm, confirmed)
        if (!live) return
        setState(next)
        later(() => void poll())
      } catch (error) {
        if (!live) return
        if (
          error instanceof ApiRequestError &&
          error.status === 409 &&
          error.retryable &&
          attempt < START_ATTEMPTS
        ) {
          later(() => void start(attempt + 1))
          return
        }
        setState({
          phase: "error",
          message:
            error instanceof ApiRequestError ? error.message : "Can't reach the Host Computer.",
        })
      }
    }
    void start(1)
    return () => {
      live = false
      window.clearTimeout(timer)
    }
  }, [arm, confirmed, run])

  const close = useCallback(() => {
    if (phase === "starting" || phase === "waiting") void cancelArmIdentification().catch(() => {})
    onClose()
  }, [onClose, phase])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close()
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [close])

  const restart = () => {
    setState(null)
    setConfirmed(false)
    setRun((n) => n + 1)
  }
  const checkAgain = async () => {
    // The host looks for the arms only at the start of a wait.
    await cancelArmIdentification().catch(() => {})
    restart()
  }
  const setUpOnly = (side: ArmSide) => {
    setState(null)
    setArm(side)
    setConfirmed(true)
  }
  const onlyOneArm = state?.armsAnswering === 1
  const failed = phase === "timeout" || phase === "error" || phase === "cancelled"

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
      <Card
        role="dialog"
        aria-modal="true"
        aria-labelledby="arm-identify-title"
        className="w-full max-w-sm gap-4 bg-[#1a1a1a] p-5"
      >
        <div className="flex flex-col gap-1">
          <h3 id="arm-identify-title" className="font-heading text-base font-semibold">
            {phase === "done"
              ? "Arms identified"
              : sideNeeded
                ? "One arm is missing"
                : waiting || phase === "saving"
                  ? `Move the ${arm} arm`
                  : "Identify arms"}
          </h3>
          <p className="text-sm leading-relaxed text-white/60" aria-live="polite">
            {phase === "starting" && "Checking the arms…"}
            {waiting &&
              (state?.bothMoved
                ? `Both arms moved. Move only the ${arm} arm.`
                : onlyOneArm
                  ? "Move it by hand, about 15 cm. The motors stay off."
                  : `Move it by hand, about 15 cm. Leave the ${other(arm)} arm still. The motors stay off.`)}
            {sideNeeded && "Only one arm is answering. For the other arm, check that:"}
            {phase === "saving" && `Found the ${arm} arm. Saving…`}
            {phase === "done" &&
              (onlyOneArm
                ? `${capitalize(state?.arm ?? arm)} arm saved.`
                : "Left and right arms saved.")}
            {phase === "timeout" && "No arm moved. Try again when you are next to Axol."}
            {phase === "cancelled" && "This was stopped before an arm moved."}
            {phase === "error" && state?.message}
          </p>
          {sideNeeded && (
            <>
              <ul className="list-disc pl-5 text-sm leading-relaxed text-white/60">
                <li>Its CAN adapter is plugged into the Host Computer.</li>
                <li>Its CAN cable is connected at both ends.</li>
                <li>It has power and the E-stop is released.</li>
              </ul>
              <p className="text-sm leading-relaxed text-white/60">
                Then press Check again. To set up only the connected arm, choose which arm it is.
              </p>
            </>
          )}
        </div>

        {waiting && (
          <div
            role="progressbar"
            aria-label="Movement seen"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round((state?.progress ?? 0) * 100)}
            className="h-1.5 overflow-hidden rounded-full bg-white/10"
          >
            <div
              className="h-full rounded-full bg-[#eff483] transition-[width] duration-300"
              style={{ width: `${(state?.progress ?? 0) * 100}%` }}
            />
          </div>
        )}
        {(phase === "starting" || phase === "saving") && (
          <Loader2 className="size-5 animate-spin text-white/45" />
        )}
        {phase === "done" && <CheckCircle2 className="size-6 text-emerald-400" />}

        <div className="flex flex-wrap justify-end gap-2">
          {sideNeeded && (
            <>
              <Button size="sm" onClick={() => void checkAgain()}>
                Check again
              </Button>
              {(["left", "right"] as const).map((side) => (
                <Button key={side} variant="outline" size="sm" onClick={() => setUpOnly(side)}>
                  Set up {side} arm
                </Button>
              ))}
            </>
          )}
          {waiting && !onlyOneArm && (
            <Button variant="outline" size="sm" onClick={() => setArm(other(arm))}>
              Move the {other(arm)} arm instead
            </Button>
          )}
          {failed && (
            <Button size="sm" onClick={restart}>
              Try again
            </Button>
          )}
          {phase === "done" ? (
            <Button size="sm" onClick={onClose}>
              Close
            </Button>
          ) : (
            phase !== "saving" && (
              <Button variant="ghost" size="sm" onClick={close}>
                Not now
              </Button>
            )
          )}
        </div>
      </Card>
    </div>
  )
}
