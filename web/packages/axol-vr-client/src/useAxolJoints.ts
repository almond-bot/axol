import type { RefObject } from "react"
import { useEffect, useRef } from "react"
import type { AxolJointState } from "./types"

/** The finite numbers in a push's name-to-value map (empty if it isn't one). */
function finiteValues(raw: unknown): Record<string, number> {
  const out: Record<string, number> = {}
  if (!raw || typeof raw !== "object") return out
  for (const [name, value] of Object.entries(raw)) {
    if (typeof value === "number" && Number.isFinite(value)) out[name] = value
  }
  return out
}

/** Latest joint push plus the local time (ms, `performance.now()`) it arrived. */
export type AxolJointSample = AxolJointState & { receivedAt: number }

function parseHead(head: unknown): AxolJointState["head"] {
  const { pan, tilt } = (head ?? {}) as { pan?: unknown; tilt?: unknown }
  return Number.isFinite(pan) && Number.isFinite(tilt)
    ? { pan: pan as number, tilt: tilt as number }
    : null
}

/**
 * Mirrors the teleop server's live joint state as a frame-readable ref.
 *
 * The server pushes `{"type":"joints","value":{q, l_grip, r_grip, engaged, pair}}`
 * ~20x/s over the teleop WebSocket (see `AxolJointState`); this hook keeps the
 * newest sample so a per-frame loop (the HUD's box-mode readout) can read it
 * without React re-renders. `null` until the first push on the current
 * connection — an older server that never pushes joints simply leaves it null.
 *
 * A `message` *listener* is added (not `ws.onmessage`) so this coexists with
 * the other consumers on the same socket.
 */
export function useAxolJoints(
  wsRef: RefObject<WebSocket | null>,
  connected: boolean
): RefObject<AxolJointSample | null> {
  const sampleRef = useRef<AxolJointSample | null>(null)

  useEffect(() => {
    const ws = wsRef.current
    sampleRef.current = null
    if (!connected || !ws) return
    const onMessage = (event: MessageEvent) => {
      try {
        const msg = JSON.parse(event.data as string) as { type: string; value: unknown }
        if (msg.type !== "joints") return
        const v = msg.value as Partial<AxolJointState> | null
        if (!v || typeof v.q !== "object" || v.q === null) return
        const pair = v.pair
        sampleRef.current = {
          q: v.q,
          l_grip: typeof v.l_grip === "number" ? v.l_grip : 1,
          r_grip: typeof v.r_grip === "number" ? v.r_grip : 1,
          grip_joints: finiteValues(v.grip_joints),
          engaged: !!v.engaged,
          urdf: typeof v.urdf === "string" && v.urdf ? v.urdf : null,
          lift: typeof v.lift === "number" && Number.isFinite(v.lift) ? v.lift : null,
          head: parseHead(v.head),
          pair:
            pair && typeof pair === "object" && typeof pair.width === "number"
              ? {
                  aligned: !!pair.aligned,
                  width: pair.width,
                  grasp: typeof pair.grasp === "string" ? pair.grasp : "",
                  elbow: typeof pair.elbow === "number" ? pair.elbow : null,
                  squeeze: typeof pair.squeeze === "number" ? pair.squeeze : null,
                  trim: typeof pair.trim === "number" ? pair.trim : null,
                }
              : null,
          receivedAt: performance.now(),
        }
      } catch {
        // ignore malformed messages
      }
    }
    ws.addEventListener("message", onMessage)
    return () => {
      ws.removeEventListener("message", onMessage)
      sampleRef.current = null
    }
  }, [wsRef, connected])

  return sampleRef
}
