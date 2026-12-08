import type { RefObject } from "react"
import { useEffect, useRef } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import {
  HAPTICS_STALE_MS,
  SILENT,
  nextHapticPulse,
  parseHaptics,
  playHapticPulse,
  stepTrackingLoss,
  type AxolHaptics,
  type HapticClock,
  type TrackingLoss,
} from "./haptics"
import type { AxolArmsEngaged } from "./types"
import { parseArmsEngaged } from "./useAxolJoints"

// Per-arm engage from `joints` pushes (~20x/s) older than this is ignored and
// the whole-session `engagedRef` is used instead.
const ARMS_STALE_MS = 500

/**
 * Plays the teleop server's haptics on the Quest controllers.
 *
 * Listens for `{"type":"haptics"}` pushes on the teleop WebSocket (see
 * `haptics.ts` for the levels and the pattern) and, every XR frame, pulses
 * each hand's controller. Levels that stop arriving for `HAPTICS_STALE_MS`
 * fall silent, so a dropped link never leaves a controller rumbling. An
 * older server that never pushes haptics leaves the controllers alone.
 *
 * With `engagedRef` (from `useAxolTracking`), it also plays a double buzz on a
 * controller that leaves the headset cameras' view while its arm is engaged
 * (see `stepTrackingLoss`). Per-arm engage comes from the `joints` push's
 * `arms`; a server that doesn't send it falls back to `engagedRef` (either
 * arm engaged buzzes both controllers). The session's
 * **Haptics** switch (live setting `haptics`) turns it off along with the rest.
 *
 * A `message` *listener* is added (not `ws.onmessage`) so this coexists with
 * the other consumers on the same socket. Must be used inside a `<Canvas>`
 * (it relies on the R3F frame loop and XR session).
 */
export function useAxolHaptics(
  wsRef: RefObject<WebSocket | null>,
  options: { engagedRef?: RefObject<boolean> } = {}
): void {
  const { gl } = useThree()
  const { engagedRef } = options

  const levelsRef = useRef<AxolHaptics | null>(null)
  const receivedAtRef = useRef(0)
  const clocksRef = useRef<Record<"left" | "right", HapticClock>>({
    left: { nextAt: 0 },
    right: { nextAt: 0 },
  })
  // The session's Haptics switch (from the server's settings pushes).
  const enabledRef = useRef(true)
  // Per-arm engage from the joints push, and when it arrived.
  const armsRef = useRef<AxolArmsEngaged | null>(null)
  const armsAtRef = useRef(0)
  const lossRef = useRef<Record<"left" | "right", TrackingLoss>>({
    left: { since: null, engagedAt: null },
    right: { since: null, engagedAt: null },
  })
  // WebSocket we've attached the haptics listener to, to avoid re-attaching.
  const attachedWsRef = useRef<WebSocket | null>(null)
  const listenerRef = useRef<((event: MessageEvent) => void) | null>(null)

  useEffect(
    () => () => {
      if (attachedWsRef.current && listenerRef.current) {
        attachedWsRef.current.removeEventListener("message", listenerRef.current)
      }
      attachedWsRef.current = null
      listenerRef.current = null
    },
    []
  )

  useFrame(() => {
    const ws = wsRef.current
    if (ws !== attachedWsRef.current) {
      if (attachedWsRef.current && listenerRef.current) {
        attachedWsRef.current.removeEventListener("message", listenerRef.current)
      }
      attachedWsRef.current = ws
      listenerRef.current = null
      levelsRef.current = null
      enabledRef.current = true
      armsRef.current = null
      if (ws) {
        const onMessage = (event: MessageEvent) => {
          if (wsRef.current !== ws) return
          try {
            const msg = JSON.parse(event.data as string) as { type: string; value: unknown }
            if (msg.type === "settings") {
              // The session's Haptics switch also silences the tracking buzz.
              const values = (msg.value as { values?: Record<string, unknown> } | null)?.values
              if (values && typeof values.haptics === "boolean") enabledRef.current = values.haptics
              return
            }
            if (msg.type === "joints") {
              const arms = parseArmsEngaged((msg.value as { arms?: unknown } | null)?.arms)
              if (arms) {
                armsRef.current = arms
                armsAtRef.current = performance.now()
              }
              return
            }
            if (msg.type !== "haptics") return
            const levels = parseHaptics(msg.value)
            if (!levels) return
            levelsRef.current = levels
            receivedAtRef.current = performance.now()
          } catch {
            // ignore malformed messages
          }
        }
        listenerRef.current = onMessage
        ws.addEventListener("message", onMessage)
      }
    }

    const session = gl.xr.getSession()
    if (!session) return
    const now = performance.now()
    const levels = now - receivedAtRef.current > HAPTICS_STALE_MS ? null : levelsRef.current
    const frame = gl.xr.getFrame()
    const refSpace = gl.xr.getReferenceSpace()
    const arms = now - armsAtRef.current > ARMS_STALE_MS ? null : armsRef.current
    const anyEngaged = engagedRef?.current ?? false
    for (const source of session.inputSources) {
      const hand = source.handedness
      if (hand !== "left" && hand !== "right") continue
      let lost = false
      if (engagedRef && enabledRef.current && frame && refSpace) {
        // WebXR sets emulatedPosition while the controller's position is only
        // dead-reckoned (occluded or out of camera view); no pose at all is
        // lost too. Same test AxolVRClient uses for l_tracked / r_tracked.
        const pose = frame.getPose(source.targetRaySpace, refSpace)
        const tracked = pose != null && pose.emulatedPosition !== true
        const engaged = arms ? arms[hand] : anyEngaged
        lost = stepTrackingLoss(lossRef.current[hand], tracked, engaged, now)
      }
      const pulse = nextHapticPulse(levels?.[hand] ?? SILENT, clocksRef.current[hand], now, lost)
      if (pulse) playHapticPulse(source.gamepad, pulse)
    }
  })
}
