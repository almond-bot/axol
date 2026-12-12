import { useState } from "react"

import type { AxolModel, GripperType, JellyDesign, WristCamera } from "@/lib/supervisor"

/** The robot a host drives, from its settings. */
export type HostRobot = {
  model: AxolModel
  gripper: GripperType
  jelly: JellyDesign
  camera?: WristCamera
}

function sameRobot(a: HostRobot | null, b: HostRobot | null): boolean {
  return (
    a?.model === b?.model &&
    a?.gripper === b?.gripper &&
    a?.jelly === b?.jelly &&
    a?.camera === b?.camera
  )
}

/**
 * The host's robot, or the last one it reported while its settings are
 * reloading. The settings drop out whenever the panel reconnects, and a view
 * keyed on the robot would otherwise be rebuilt (and reframed) on each blip.
 */
export function useHeldRobot(robot: HostRobot | null): HostRobot | null {
  const [held, setHeld] = useState(robot)
  if (robot && !sameRobot(robot, held)) setHeld(robot)
  return robot ?? held
}
