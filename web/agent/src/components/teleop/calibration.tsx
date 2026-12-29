/**
 * Calibration on the Teleop page: the list in **Settings → Calibration**, the
 * dialog that takes a calibration's parameters, and the panel that follows
 * the run. A calibration needs the robot to itself, so the page stops Teleop
 * first (the arms go to rest) and starts it again when the run ends.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { ChevronRight, Loader2 } from "lucide-react"
import { ActionDialog, ActiveRunPanel, type RunOutcome } from "@/components/teleop/calibration-run"
import {
  armOptions,
  calibrationTools,
  channelArgs,
  hiddenChannelKeys,
  runOutcome,
  type CalibrationEntry,
} from "@/lib/calibration"
import { pendingPromptLine } from "@/lib/prompt"
import {
  fetchCommands,
  fetchSessions,
  sendSessionInput,
  startCalibrationRun,
  stopSession,
  useSessionLogs,
  type CalibrationUse,
  type CommandSpec,
  type FormValue,
  type RobotStatus,
  type SessionInfo,
} from "@/lib/supervisor"

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))
const messageOf = (reason: unknown) =>
  (reason instanceof Error ? reason.message : String(reason)).replace(/^Error:\s*/, "")
const isLive = (s: SessionInfo) =>
  s.status === "starting" || s.status === "running" || s.status === "stopping"

/** Tries after Teleop has stopped, while the robot comes back to the host. */
const LAUNCH_TRIES = 6
const RESUME_TRIES = 6
const RETRY_MS = 1500

interface ActiveRun {
  command: string
  session: SessionInfo
  /** The page stopped Teleop for this run, so it starts Teleop again after. */
  resumeTeleop: boolean
}

interface FinishedRun {
  label: string
  since: number | null
  lines: string[]
  outcome: RunOutcome
}

export interface Calibration {
  /** The calibrations this robot offers. Empty until the host lists them. */
  entries: CalibrationEntry[]
  /** The calibration that is running, by its label. */
  running: string | null
  /** Starting or stopping a run. */
  busy: boolean
  open: (command: string) => void
  /** The dialog and the run panel, drawn over the page. */
  overlays: React.ReactNode
}

export function useCalibration({
  online,
  robot,
  onJelly,
  teleopOnRobot,
  disabled,
  stopTeleop,
  startTeleop,
  onError,
}: {
  online: boolean
  robot: RobotStatus | null
  onJelly: boolean
  /** Teleop is running on the hardware. */
  teleopOnRobot: boolean
  /** Something keeps a calibration from starting (a lockout, an update). */
  disabled: boolean
  /** Stop whatever runs with the arms at rest, and wait until it has ended. */
  stopTeleop: () => Promise<void>
  startTeleop: () => Promise<void>
  onError: (message: string) => void
}): Calibration {
  const [commands, setCommands] = useState<CommandSpec[]>([])
  useEffect(() => {
    if (!online) return
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | undefined
    // The host's first answer can take a while. Ask again until it comes.
    const load = () => {
      fetchCommands()
        .then((list) => {
          if (!cancelled) setCommands(list)
        })
        .catch(() => {
          if (!cancelled) timer = setTimeout(load, 3000)
        })
    }
    load()
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [online])
  const entries = useMemo(() => calibrationTools(commands, { onJelly }), [commands, onJelly])

  const [openCommand, setOpenCommand] = useState<string | null>(null)
  const [active, setActive] = useState<ActiveRun | null>(null)
  const [finished, setFinished] = useState<FinishedRun | null>(null)
  const [busy, setBusy] = useState(false)
  const labelOf = useCallback(
    (command: string) => entries.find((e) => e.spec.id === command)?.spec.label ?? command,
    [entries]
  )

  // A run started from another browser shows here too, with its Stop.
  useEffect(() => {
    if (!online || active || busy || entries.length === 0) return
    let cancelled = false
    const look = () => {
      fetchSessions()
        .then((sessions) => {
          if (cancelled) return
          const live = sessions
            .filter((s) => isLive(s) && entries.some((e) => e.spec.id === s.command))
            .sort((a, b) => b.startedAt - a.startedAt)[0]
          if (live) setActive({ command: live.command, session: live, resumeTeleop: false })
        })
        .catch(() => {})
    }
    look()
    const timer = setInterval(look, 3000)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [online, active, busy, entries])

  const { lines, status } = useSessionLogs(active?.session.id ?? null)
  const linesRef = useRef<string[]>([])
  useEffect(() => {
    linesRef.current = lines
  }, [lines])

  // A hands-on step prints a prompt and waits. Its button hides once pressed,
  // so a second press can't answer the next step too.
  const promptLine = useMemo(() => pendingPromptLine(lines), [lines])
  const [answered, setAnswered] = useState<{ id: string; index: number } | null>(null)
  const prompt =
    promptLine &&
    !(answered && answered.id === active?.session.id && answered.index === promptLine.index)
      ? promptLine.text
      : null

  const stoppedRef = useRef<string | null>(null)
  const startTeleopRef = useRef(startTeleop)
  const onErrorRef = useRef(onError)
  useEffect(() => {
    startTeleopRef.current = startTeleop
    onErrorRef.current = onError
  })

  /** Start Teleop again, waiting out the host's cleanup after the run. */
  const resume = useCallback(async () => {
    for (let attempt = 1; ; attempt += 1) {
      try {
        await startTeleopRef.current()
        return
      } catch (reason) {
        if (attempt >= RESUME_TRIES) {
          onErrorRef.current(`Teleop did not start again: ${messageOf(reason)}`)
          return
        }
        await sleep(RETRY_MS)
      }
    }
  }, [])

  // The run ended: keep its panel up with the outcome, and bring Teleop back.
  const endedRef = useRef<string | null>(null)
  useEffect(() => {
    if (!active || !status || status.id !== active.session.id) return
    const outcome = runOutcome(status, stoppedRef.current === active.session.id)
    if (!outcome || endedRef.current === active.session.id) return
    // Let the last lines arrive before the output is taken.
    const timer = setTimeout(() => {
      endedRef.current = active.session.id
      setFinished({
        label: labelOf(active.command),
        since: active.session.startedAt,
        lines: linesRef.current,
        outcome,
      })
      setActive(null)
      if (active.resumeTeleop) void resume()
    }, 800)
    return () => clearTimeout(timer)
  }, [active, status, labelOf, resume])

  const launch = async (entry: CalibrationEntry, args: Record<string, FormValue>) => {
    setBusy(true)
    setOpenCommand(null)
    // One that listens to Teleop needs it running, so nothing stops for it.
    const beside = entry.spec.besideTeleop === true
    const resumeTeleop = teleopOnRobot && !beside
    let stopped = false
    try {
      if (!beside) {
        await stopTeleop()
        stopped = true
      }
      const launchArgs = { ...args, ...channelArgs(entry.spec, robot, args) }
      for (let attempt = 1; ; attempt += 1) {
        try {
          const session = await startCalibrationRun(entry.spec.id, launchArgs)
          setFinished(null)
          setActive({ command: entry.spec.id, session, resumeTeleop })
          return
        } catch (reason) {
          // Right after Teleop stops, the host is still taking the arms back.
          if (!resumeTeleop || attempt >= LAUNCH_TRIES) throw reason
          await sleep(RETRY_MS)
        }
      }
    } catch (reason) {
      onError(messageOf(reason))
      if (stopped && resumeTeleop) void resume()
    } finally {
      setBusy(false)
    }
  }

  const answer = async () => {
    if (!active) return
    if (promptLine) setAnswered({ id: active.session.id, index: promptLine.index })
    try {
      await sendSessionInput(active.session.id)
    } catch (reason) {
      setAnswered(null)
      onError(messageOf(reason))
    }
  }

  const stop = async () => {
    if (!active) return
    stoppedRef.current = active.session.id
    setBusy(true)
    try {
      await stopSession(active.session.id)
    } catch (reason) {
      onError(messageOf(reason))
    } finally {
      setBusy(false)
    }
  }

  const opened = entries.find((e) => e.spec.id === openCommand) ?? null
  const overlays = (
    <>
      {opened && (
        <ActionDialog
          spec={opened.spec}
          modes={opened.tool.modes}
          presetArgs={opened.tool.presetArgs}
          hideKeys={hiddenChannelKeys(robot)}
          busOptions={opened.tool.pickArm ? armOptions(robot) : undefined}
          pickerJoints={opened.tool.pickerJoints}
          note={
            opened.spec.besideTeleop
              ? teleopOnRobot
                ? "Teleop keeps running."
                : "Start Teleop first."
              : teleopOnRobot
                ? "Teleop stops and the arms go to rest before this starts. Teleop starts again when it ends."
                : undefined
          }
          running={active?.command === opened.spec.id}
          blocked={active != null && active.command !== opened.spec.id}
          busy={busy}
          disabled={disabled || !online || (opened.spec.besideTeleop === true && !teleopOnRobot)}
          onLaunch={(args) => void launch(opened, args)}
          onStop={() => void stop()}
          onClose={() => setOpenCommand(null)}
        />
      )}
      {active ? (
        <ActiveRunPanel
          label={labelOf(active.command)}
          since={active.session.startedAt}
          lines={lines}
          prompt={prompt}
          busy={busy}
          onContinue={() => void answer()}
          onStop={() => void stop()}
        />
      ) : (
        finished && (
          <ActiveRunPanel
            label={finished.label}
            since={finished.since}
            lines={finished.lines}
            prompt={null}
            busy={false}
            outcome={finished.outcome}
            onContinue={() => {}}
            onStop={() => {}}
            onClose={() => setFinished(null)}
          />
        )
      )}
    </>
  )

  return {
    entries,
    running: active ? labelOf(active.command) : null,
    busy,
    open: setOpenCommand,
    overlays,
  }
}

/** **Settings → Calibration**: one row per calibration this robot offers. */
export function CalibrationTab({
  calibration,
  disabled,
  cameraUse = null,
}: {
  calibration: Pick<Calibration, "entries" | "running" | "busy" | "open">
  disabled: boolean
  /** Whether Teleop uses the camera calibration, shown on its row. */
  cameraUse?: CalibrationUse | null
}) {
  const { entries, running, busy, open } = calibration
  if (entries.length === 0)
    return (
      <p className="flex items-center gap-2 text-white/45">
        <Loader2 className="size-3.5 animate-spin" /> Loading the calibrations…
      </p>
    )
  return (
    <ul className="-mx-1 flex max-h-[60vh] flex-col overflow-y-auto">
      {entries.map(({ spec }) => {
        const active = running === spec.label
        return (
          <li key={spec.id}>
            <button
              type="button"
              disabled={disabled || busy || !spec.available}
              title={spec.available ? undefined : (spec.error ?? undefined)}
              onClick={() => open(spec.id)}
              className="flex w-full items-center gap-2 rounded-md px-1 py-1.5 text-left transition-colors hover:bg-white/[0.06] disabled:pointer-events-none disabled:opacity-45"
            >
              <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                <span className="flex items-center gap-2 text-white/85">
                  {spec.label}
                  {active && (
                    <span className="flex items-center gap-1 text-emerald-300">
                      <span className="size-1.5 animate-pulse rounded-full bg-emerald-400" />
                      Running
                    </span>
                  )}
                </span>
                <span className="line-clamp-2 leading-snug text-white/45">{spec.description}</span>
                {spec.id === "calibration.cameras" && cameraUse && (
                  <span
                    title={cameraUse.problems?.join(" ") || undefined}
                    className={`leading-snug ${cameraUse.in_use ? "text-emerald-300/90" : "text-amber-300/90"}`}
                  >
                    {cameraUse.message}
                  </span>
                )}
              </span>
              <ChevronRight className="size-4 shrink-0 text-white/35" />
            </button>
          </li>
        )
      })}
    </ul>
  )
}
