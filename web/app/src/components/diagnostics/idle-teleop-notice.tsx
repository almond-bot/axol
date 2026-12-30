import { useCallback, useEffect, useState } from "react"
import { Loader2, Square } from "lucide-react"
import { Button } from "@/components/ui/button"
import { idleTeleop } from "@/lib/keep-ready"
import { fetchOpStatus, stopOperation, type OpStatus } from "@/lib/supervisor"

/** How often the notice asks whether an idle Teleop holds the robot (ms). */
const POLL_MS = 3000

/**
 * Shown while Teleop runs with the arm motors off. It holds the robot's link,
 * so the tests and motor tools on this page can't use it. Stopping Teleop
 * frees the robot, and it stays stopped until it is started again.
 */
export function IdleTeleopNotice({
  enabled,
  onStopped,
}: {
  /** The page reaches the Host Computer. */
  enabled: boolean
  /** Teleop stopped: the page can refresh the robot's link. */
  onStopped?: () => void
}) {
  const [op, setOp] = useState<OpStatus | null>(null)
  const [stopping, setStopping] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      setOp(await fetchOpStatus())
    } catch {
      setOp(null)
    }
  }, [])

  useEffect(() => {
    if (!enabled) return
    let active = true
    const tick = () => {
      fetchOpStatus()
        .then((next) => {
          if (active) setOp(next)
        })
        .catch(() => {
          if (active) setOp(null)
        })
    }
    tick()
    const timer = window.setInterval(tick, POLL_MS)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [enabled])

  if (!enabled || !idleTeleop(op)) return null

  async function stop() {
    setStopping(true)
    setError(null)
    try {
      await stopOperation()
      await refresh()
      onStopped?.()
    } catch (e) {
      setError(String(e).replace(/^Error:\s*/, ""))
    } finally {
      setStopping(false)
    }
  }

  return (
    <div
      className="flex flex-wrap items-center gap-3 rounded-lg border border-amber-400/25 bg-amber-400/[0.05] p-3"
      data-testid="idle-teleop-notice"
    >
      <div className="min-w-0 flex-1 text-sm text-amber-100/80">
        <p>
          Teleop is running with the arm motors off, so this page can&apos;t use the robot. Stop
          Teleop to run tests or change motor settings. It stays stopped until you start it again.
        </p>
        {error && <p className="mt-1 text-xs text-red-300">{error}</p>}
      </div>
      <Button variant="outline" size="sm" onClick={() => void stop()} disabled={stopping}>
        {stopping ? <Loader2 className="animate-spin" /> : <Square />}
        Stop Teleop
      </Button>
    </div>
  )
}
