import type { MotorsState, OpStatus } from "@/lib/supervisor"

/**
 * The running Teleop's Motors switch, when the host has one to show: a Teleop
 * on the robot (not the simulator) on a host that reports its arm motors.
 * Null on an older host, while no Teleop runs, and in sim.
 */
export function teleopMotors(op: OpStatus | null | undefined): MotorsState | null {
  if (!op?.running || op.session?.command !== "teleop") return null
  const motors = op.motors
  return motors && motors.switchable ? motors : null
}

/**
 * Teleop runs with the arm motors off: nothing moves, and the host stops it
 * by itself when another operation, an update or a diagnostics run needs the
 * robot. That is how the host keeps Teleop ready (`op.keepReady`), and also a
 * Teleop whose motors the operator turned off.
 */
export function idleTeleop(op: OpStatus | null | undefined): boolean {
  const motors = teleopMotors(op)
  return motors !== null && !motors.on && motors.changing === null
}

/**
 * Whether a Start of `opId` first stops an idle Teleop that holds the robot
 * and its cameras. The camera check before the start is then skipped (the
 * cameras are in use until Teleop stops), and the start asks the host to
 * connect the robot again (`prepare`).
 */
export function startFreesIdleTeleop(op: OpStatus | null | undefined, opId: string): boolean {
  return opId !== "teleop" && idleTeleop(op)
}

/** One short line under the Motors switch, or null when there is nothing to say. */
export function motorsHint(motors: MotorsState): string | null {
  if (motors.changing === "on") return "Turning on the motors. The arms move to rest."
  if (motors.changing === "off") return "The arms move to rest, then the motors turn off."
  if (!motors.on) return "The arm motors are off. Turn on Motors to move the arms."
  return null
}

/** Teleop runs on the robot, not in the simulator. */
export function teleopOnRobot(op: OpStatus | null | undefined): boolean {
  return Boolean(op?.running) && op?.session?.command === "teleop" && op.session.args?.sim !== true
}
