/**
 * What the Teleop page says about its one run: a word for the toolbar, a
 * sentence under it, and whether Start or Stop applies. The robot computer
 * keeps Teleop running by itself (see `KeepReadyStatus`), so most of the
 * time there is nothing to press.
 */
import type { KeepReadyStatus, SessionInfo } from "@/lib/supervisor"

export type RunTone = "ready" | "busy" | "idle" | "warn" | "bad"

export interface RunView {
  tone: RunTone
  /** One or two words for the toolbar. */
  label: string
  /** One sentence for the 3D view while nothing runs, and for the menu. */
  detail: string | null
  canStart: boolean
  canStop: boolean
}

/** What Teleop is doing while it starts, by the step the host reports. */
const STARTUP_STEPS: Record<string, string> = {
  arms: "Connecting to Axol.",
  jelly: "Connecting to Jelly.",
  grippers: "Calibrating the grippers.",
  ik: "Starting the IK solver. This can take a minute.",
  ik_reset: "Starting the IK solver. This can take a minute.",
  cameras: "Starting the cameras.",
}

function startupDetail(session: SessionInfo, sim: boolean): string {
  const progress = session.progress
  const step = progress && !progress.ready ? progress.steps[progress.current] : undefined
  if (step === "arms" && sim) return "Starting the simulator."
  return (step && STARTUP_STEPS[step]) || "Teleop is starting."
}

const live = (s: SessionInfo | null) =>
  s !== null && (s.status === "starting" || s.status === "running" || s.status === "stopping")

/** The live Teleop session, or null when none is (or another command runs). */
export function teleopSession(session: SessionInfo | null): SessionInfo | null {
  return session && live(session) && session.command === "teleop" ? session : null
}

export function runView({
  online,
  session,
  solverReady,
  keepReady,
  lockout,
  calibrating = null,
}: {
  /** The page reaches the robot computer. */
  online: boolean
  /** The host's current (or last) operation. */
  session: SessionInfo | null
  /** The running Teleop's IK solver has started. */
  solverReady: boolean
  keepReady: KeepReadyStatus | null
  lockout: boolean
  /** The calibration that has the robot, by its label. */
  calibrating?: string | null
}): RunView {
  if (!online) {
    return {
      tone: "bad",
      label: "Offline",
      detail: "Can't reach the robot computer. Check that it is on and on this network.",
      canStart: false,
      canStop: false,
    }
  }
  if (calibrating && !(session && live(session))) {
    return {
      tone: "busy",
      label: "Calibrating",
      detail: `${calibrating} is running. Teleop starts again when it ends.`,
      canStart: false,
      canStop: false,
    }
  }
  if (session && live(session)) {
    if (session.command !== "teleop") {
      return {
        tone: "warn",
        label: "In use",
        detail: `${session.command} is running on the robot. Stop it to use Teleop.`,
        canStart: false,
        canStop: session.status !== "stopping",
      }
    }
    const sim = String(session.args?.sim) === "true"
    if (session.status === "stopping") {
      return {
        tone: "busy",
        label: "Stopping",
        detail: "Teleop is stopping.",
        canStart: false,
        canStop: false,
      }
    }
    if (session.status === "starting" || !solverReady) {
      return {
        tone: "busy",
        label: "Starting",
        detail: startupDetail(session, sim),
        canStart: false,
        canStop: true,
      }
    }
    return {
      tone: "ready",
      label: sim ? "Sim ready" : "Ready",
      detail: null,
      canStart: false,
      canStop: true,
    }
  }
  if (lockout) {
    return {
      tone: "bad",
      label: "Locked",
      detail:
        "The robot is locked because Teleop could not confirm that the motors are off. Press the E-Stop, then release it.",
      canStart: false,
      canStop: false,
    }
  }
  if (keepReady?.state === "starting") {
    return {
      tone: "busy",
      label: "Starting",
      detail: keepReady.message ?? "Teleop is starting.",
      canStart: false,
      canStop: false,
    }
  }
  if (keepReady?.state === "waiting") {
    return {
      tone: "warn",
      label: "Waiting",
      detail: keepReady.message ?? "Waiting for the robot.",
      canStart: true,
      canStop: false,
    }
  }
  const failed = session?.command === "teleop" && session.status === "error" && session.error
  return {
    tone: failed ? "bad" : "idle",
    label: "Stopped",
    detail: failed
      ? `Teleop stopped with an error: ${session.error}`
      : "Press Start to drive Axol.",
    canStart: true,
    canStop: false,
  }
}
