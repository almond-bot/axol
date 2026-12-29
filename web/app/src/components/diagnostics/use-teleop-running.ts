import { useEffect, useState } from "react"
import { teleopOnRobot } from "@/lib/keep-ready"
import { fetchOpStatus } from "@/lib/supervisor"

const POLL_MS = 3000

/** Whether Teleop runs on the robot, for the commands that listen to it. */
export function useTeleopRunning(enabled: boolean): boolean {
  const [running, setRunning] = useState(false)
  useEffect(() => {
    if (!enabled) return
    let active = true
    const tick = () => {
      fetchOpStatus()
        .then((op) => active && setRunning(teleopOnRobot(op)))
        .catch(() => active && setRunning(false))
    }
    tick()
    const timer = window.setInterval(tick, POLL_MS)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [enabled])
  return enabled && running
}
