/**
 * What the Teleop page says about its one run: a word for the toolbar, a
 * sentence under it, and where the **Motors** switch stands. The switch
 * turns the robot's motors on and starts Teleop, and off again. The robot
 * computer never turns the motors on by itself (see `KeepReadyStatus`).
 */
import type { KeepReadyStatus, SessionInfo } from "@/lib/supervisor"

export type RunTone = "ready" | "busy" | "idle" | "warn" | "bad"

export interface RunView {
  tone: RunTone
  /** One or two words for the toolbar. */
  label: string
  /** One sentence for the 3D view while nothing runs, and for the menu. */
  detail: string | null
  /** An operation has the robot's motors. */
  motorsOn: boolean
  /** The Motors switch can be moved. */
  canSwitchMotors: boolean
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

const inSim = (s: SessionInfo) => String(s.args?.sim) === "true"

/** The live Teleop session, or null when none is (or another command runs). */
export function teleopSession(session: SessionInfo | null): SessionInfo | null {
  return session && live(session) && session.command === "teleop" ? session : null
}

const OFF = { motorsOn: false, canSwitchMotors: false }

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
      ...OFF,
      tone: "bad",
      label: "Offline",
      detail: "Can't reach the robot computer. Check that it is on and on this network.",
    }
  }
  if (calibrating && !(session && live(session))) {
    return {
      ...OFF,
      tone: "busy",
      label: "Calibrating",
      detail: `${calibrating} is running.`,
    }
  }
  if (session && live(session)) {
    // The page starts Teleop on the robot only. A simulated run is one a
    // developer started on the host, and the switch stops it the same way.
    const sim = inSim(session)
    const stopping = session.status === "stopping"
    const switches = { motorsOn: !stopping, canSwitchMotors: !stopping }
    if (session.command !== "teleop") {
      return {
        ...switches,
        tone: "warn",
        label: "In use",
        detail: `${session.command} is running on the robot. Turn off Motors to stop it.`,
      }
    }
    if (stopping) {
      return { ...switches, tone: "busy", label: "Stopping", detail: "Teleop is stopping." }
    }
    if (session.status === "starting" || !solverReady) {
      return { ...switches, tone: "busy", label: "Starting", detail: startupDetail(session, sim) }
    }
    return { ...switches, tone: "ready", label: sim ? "Sim ready" : "Ready", detail: null }
  }
  if (lockout) {
    return {
      ...OFF,
      tone: "bad",
      label: "Locked",
      detail:
        "The robot is locked because Teleop could not confirm that the motors are off. Press the E-Stop, then release it.",
    }
  }
  const idle = { motorsOn: false, canSwitchMotors: true }
  if (keepReady?.state === "connecting") {
    return { ...idle, tone: "busy", label: "Connecting", detail: "Connecting to the robot." }
  }
  if (keepReady?.state === "waiting") {
    return {
      ...idle,
      tone: "warn",
      label: "Waiting",
      detail: keepReady.message ?? "Waiting for the robot.",
    }
  }
  if (session?.command === "teleop" && session.status === "error" && session.error) {
    return {
      ...idle,
      tone: "bad",
      label: "Stopped",
      detail: `Teleop stopped with an error: ${session.error}`,
    }
  }
  // The switch next to this label already shows that the motors are off, so
  // the label says what the robot computer has done so far.
  return {
    ...idle,
    tone: "idle",
    label: keepReady?.state === "ready" ? "Connected" : "Stopped",
    detail: "Turn on Motors to drive Axol.",
  }
}
