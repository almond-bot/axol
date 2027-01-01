/**
 * The calibrations the Teleop page runs: which of the host's commands they
 * are, how each dialog is set up, and how a run's end reads. The commands,
 * their labels and their parameters come from the host (`/api/commands`).
 */
import { useEffect, useState } from "react"
import type { ActionMode, BusOption, RunOutcome } from "@/components/teleop/calibration-run"
import { JOINTS, type JointName } from "@/lib/joints"
import {
  fetchCalibrationUse,
  flattenFields,
  type CalibrationUse,
  type CommandSpec,
  type FormValue,
  type HardwareProfile,
  type RobotStatus,
  type SessionInfo,
} from "@/lib/supervisor"

export interface CalibrationTool {
  /** The host's command id. */
  command: string
  /** Shown only on Axol on Jelly. */
  jellyOnly?: boolean
  presetArgs?: Record<string, FormValue>
  modes?: ActionMode[]
  /** The dialog picks an arm for this one. */
  pickArm?: boolean
  /** Restrict the dialog's joint picker. */
  pickerJoints?: readonly JointName[]
}

/**
 * In the order the page lists them: the whole robot first, then the parts.
 * Left to the terminal: one joint's friction or gravity (`tune.friction`,
 * `tune.gravity`, which the factory calibration runs for every joint) and
 * copying the factory calibration (`calibration.pull`, `calibration.push`).
 */
export const CALIBRATION_TOOLS: CalibrationTool[] = [
  { command: "tune.factory" },
  { command: "calibration.cameras" },
  { command: "calibration.cameras-recalculate" },
  { command: "calibration.lidar", jellyOnly: true },
  {
    command: "motor.set-zero-pos",
    pickArm: true,
    // The gripper finds its own zero each time it is switched on.
    pickerJoints: JOINTS.filter((j) => j !== "GRIPPER"),
    modes: [
      {
        key: "guided",
        label: "Guided",
        armOnly: true,
        description:
          "Zero each selected joint of one arm against an end stop. Each step shows what to do and waits for Continue.",
        presetArgs: { guided: true },
        hideKeys: ["id", "type"],
      },
      {
        key: "single",
        label: "One motor",
        description:
          "Set one motor's zero to its current position and save it to the motor. Damiao motors need a power cycle afterwards.",
        hideKeys: ["guided", "joints"],
      },
    ],
  },
  { command: "lift.home", jellyOnly: true },
  { command: "tune.gravity-refit" },
]

export interface CalibrationEntry {
  tool: CalibrationTool
  spec: CommandSpec
}

/** The calibrations this host offers, in the page's order. */
export function calibrationTools(
  commands: readonly CommandSpec[],
  { onJelly }: { onJelly: boolean }
): CalibrationEntry[] {
  const entries: CalibrationEntry[] = []
  for (const tool of CALIBRATION_TOOLS) {
    if (tool.jellyOnly && !onJelly) continue
    const spec = commands.find((c) => c.id === tool.command)
    if (spec) entries.push({ tool, spec })
  }
  return entries
}

/** The hub's CAN interface names. A run on them needs no channel argument. */
const DEFAULT_CHANNELS: Record<HardwareProfile, Record<"left" | "right", string>> = {
  axol: { left: "can_alm_axol_l", right: "can_alm_axol_r" },
  mantis: { left: "can_mantis_l", right: "can_mantis_r" },
}

/**
 * The CAN arguments a run needs on this robot, so the operator never types
 * an interface name: each arm's interface where it isn't the hub's own, and
 * a skip for an arm that has none.
 */
export function channelArgs(
  spec: CommandSpec,
  robot: RobotStatus | null,
  args: Record<string, FormValue>
): Record<string, FormValue> {
  const channels = robot?.channels
  if (!channels) return {}
  const profile = robot.profile ?? "axol"
  const defaults = DEFAULT_CHANNELS[profile]
  const keys = new Set(flattenFields(spec.schema).map((f) => f.key))
  const out: Record<string, FormValue> = {}
  if (keys.has("target")) out.target = profile
  for (const side of ["left", "right"] as const) {
    if (!keys.has(`${side}_channel`)) continue
    const channel = channels[side]
    if (channel && channel !== defaults[side]) out[`${side}_channel`] = channel
    if (!channel && keys.has(`no_${side}`)) out[`no_${side}`] = true
  }
  if (keys.has("channel") && keys.has("arm") && args.arm && !args.channel) {
    const side = args.arm === "right" ? "right" : "left"
    const channel = channels[side]
    if (channel && channel !== defaults[side]) out.channel = channel
  }
  return out
}

/** Fields the page fills in for every dialog. */
export function hiddenChannelKeys(robot: RobotStatus | null): string[] {
  const keys = ["left_channel", "right_channel", "channel", "target"]
  if (robot?.channels && !robot.channels.left) keys.push("no_left")
  if (robot?.channels && !robot.channels.right) keys.push("no_right")
  return keys
}

/** The arms a per-arm calibration can pick. */
export function armOptions(robot: RobotStatus | null): BusOption[] {
  const channels = robot?.channels
  const arms = [
    { value: "left", label: "Left arm" },
    { value: "right", label: "Right arm" },
  ] as const
  return arms.filter((arm) => !channels || channels[arm.value])
}

/** How an ended run reads: it finished, the operator stopped it, or it failed. */
export function runOutcome(session: SessionInfo, stoppedByOperator: boolean): RunOutcome | null {
  if (session.status !== "exited" && session.status !== "error") return null
  const code = session.exitCode ?? 0
  if (session.status === "exited" && code === 0) return "finished"
  return stoppedByOperator || code < 0 || code === 130 ? "stopped" : "failed"
}

/** How long after a change the host is asked again: Teleop picks its robot
 * model a moment after it starts. */
const USE_RETRY_MS = [0, 2500, 8000]

/**
 * Whether Teleop uses the camera calibration. Asked when the page connects
 * and whenever `refresh` changes (Teleop starts or stops, a calibration ends).
 */
export function useCalibrationUse(online: boolean, refresh: string): CalibrationUse | null {
  const [use, setUse] = useState<CalibrationUse | null>(null)
  useEffect(() => {
    if (!online) return
    let cancelled = false
    const timers = USE_RETRY_MS.map((delay) =>
      setTimeout(() => {
        fetchCalibrationUse()
          .then((next) => {
            if (!cancelled) setUse(next)
          })
          .catch(() => {})
      }, delay)
    )
    return () => {
      cancelled = true
      timers.forEach(clearTimeout)
    }
  }, [online, refresh])
  return use
}
