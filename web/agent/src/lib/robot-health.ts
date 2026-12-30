/**
 * The robot's health as the Teleop page shows it: one line for the toolbar
 * and a list of what is wrong, from the arm motors, Jelly's wheels and its
 * lift.
 */
import { deviceErrorText } from "@/lib/hardware-status"
import { wheelName } from "@/lib/jelly-view"
import { statusText } from "@/lib/motor-status"
import {
  liftFaultLabel,
  wheelFaults,
  type JellyStatus,
  type MotorHealth,
  type RobotStatus,
} from "@/lib/supervisor"

/** Where a motor's temperature readout turns amber, then red. */
export const TEMP_WARN_C = 60
export const TEMP_HOT_C = 75

export type HealthTone = "ok" | "warn" | "bad" | "unknown"

/** One motor's reading: an arm joint or a wheel. */
export interface MotorReading {
  reachable: boolean | null
  status: string | null
  temperature: number | null
}

const HEALTHY_STATUS = new Set(["OK", "DISABLED"])

/**
 * How one motor is doing. While a run owns the bus nobody pings the motor
 * (`reachable` is null), so its status and temperature speak for it.
 */
export function motorTone(m: MotorReading): HealthTone {
  if (m.reachable === false) return "bad"
  if (m.status != null && !HEALTHY_STATUS.has(m.status)) return "bad"
  if (m.temperature != null && m.temperature >= TEMP_HOT_C) return "bad"
  if (m.temperature != null && m.temperature >= TEMP_WARN_C) return "warn"
  if (m.reachable == null && m.status == null && m.temperature == null) return "unknown"
  return "ok"
}

/** "SHOULDER_1" as "Shoulder 1". */
export function jointLabel(joint: string): string {
  const text = joint.replace(/_/g, " ").toLowerCase()
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** What is wrong with one motor, or null when nothing is. */
export function motorProblem(m: MotorReading): string | null {
  if (m.reachable === false) return statusText("UNREACHABLE").full
  if (m.status != null && !HEALTHY_STATUS.has(m.status)) return statusText(m.status).full
  if (m.temperature != null && m.temperature >= TEMP_WARN_C)
    return `${m.temperature >= TEMP_HOT_C ? "Hot" : "Warm"} (${Math.round(m.temperature)} °C)`
  return null
}

/** A joint angle in whole degrees ("90°"), or a dash with no reading. */
export function angleText(radians: number | null | undefined): string {
  if (radians == null || !Number.isFinite(radians)) return "–"
  // No "-0°" for a joint a hair below zero.
  return `${Math.round((radians * 180) / Math.PI) || 0}°`
}

/** One joint of the arms table: the same joint on each arm that has it. */
export interface ArmRow {
  joint: string
  left: MotorHealth | null
  right: MotorHealth | null
}

/** The arm motors as rows of joints, left and right side by side. */
export function armRows(robot: RobotStatus | null | undefined): ArmRow[] {
  const rows = new Map<string, ArmRow>()
  for (const m of robot?.motors ?? []) {
    if (m.arm !== "left" && m.arm !== "right") continue
    const row = rows.get(m.joint) ?? { joint: m.joint, left: null, right: null }
    row[m.arm] = m
    rows.set(m.joint, row)
  }
  return [...rows.values()]
}

/**
 * The voltage an arm's motors see, or null with no reading. The middle
 * reading, so one motor that reports none (a gripper reads 0 V) doesn't
 * speak for the arm.
 */
export function supplyVoltage(motors: (MotorHealth | null)[]): number | null {
  const volts = motors
    .map((m) => m?.voltage)
    .filter((v): v is number => v != null && v > 1)
    .sort((a, b) => a - b)
  return volts.length ? volts[Math.floor(volts.length / 2)] : null
}

export interface HealthSummary {
  tone: HealthTone
  /** One to three words for the toolbar. */
  label: string
  /** The hottest motor's temperature (°C), or null with no reading. */
  hottest: number | null
  /** What is wrong, one line each. Empty when all is well. */
  problems: string[]
}

const WORST: HealthTone[] = ["ok", "unknown", "warn", "bad"]
const worse = (a: HealthTone, b: HealthTone): HealthTone =>
  WORST.indexOf(b) > WORST.indexOf(a) ? b : a

/**
 * The robot's health in one line. `jelly` is null on a robot without Jelly
 * (or a host that doesn't report it).
 */
export function healthSummary(
  robot: RobotStatus | null | undefined,
  jelly: JellyStatus | null | undefined = null
): HealthSummary {
  const problems: string[] = []
  // A warm motor is listed with the problems but is not a fault.
  let faults = 0
  let tone: HealthTone = "ok"
  const temps: number[] = []

  const arms = robot?.motors ?? []
  if (!robot || robot.state === "disconnected" || robot.state === "connecting") {
    tone = "unknown"
  } else if (robot.state === "error") {
    tone = "bad"
    faults += 1
    problems.push(deviceErrorText(robot.error, "Axol"))
  } else {
    const allDown = arms.length > 0 && arms.every((m) => m.reachable === false)
    if (allDown) {
      tone = "bad"
      faults += 1
      problems.push("Axol isn't answering. Turn on its power.")
    } else {
      for (const m of arms) {
        const motor = motorTone(m)
        tone = worse(tone, motor)
        const problem = motorProblem(m)
        if (problem) {
          if (motor === "bad") faults += 1
          problems.push(`${jointLabel(m.arm)} ${jointLabel(m.joint).toLowerCase()}: ${problem}`)
        }
      }
    }
  }
  for (const m of arms) if (m.temperature != null) temps.push(m.temperature)

  const wheels = jelly?.wheels
  if (wheels && (wheels.state === "connected" || wheels.state === "busy")) {
    for (const m of wheels.motors) {
      if (m.temperature != null) temps.push(m.temperature)
      // A wheel nobody is reading says nothing either way.
      const wheel = motorTone(m)
      if (wheel !== "unknown") tone = worse(tone, wheel)
    }
    for (const m of wheelFaults(wheels)) {
      tone = "bad"
      faults += 1
      problems.push(`${wheelName(m)} wheel: ${motorProblem(m) ?? "Fault"}`)
    }
  }
  const liftFault = liftFaultLabel(jelly?.lift)
  if (liftFault) {
    tone = "bad"
    faults += 1
    problems.push(`Lift: ${liftFault}`)
  }

  const label =
    tone === "bad"
      ? faults === 1
        ? "1 fault"
        : `${faults} faults`
      : tone === "warn"
        ? "Motors warm"
        : tone === "unknown"
          ? "No motor data"
          : "Motors OK"
  return { tone, label, hottest: temps.length ? Math.max(...temps) : null, problems }
}
