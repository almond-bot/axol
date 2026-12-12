/**
 * The live camera feeds from the running operation's VR server, shared by
 * the camera card on the operation screen and the floating camera panels
 * in Teleop's 3D view.
 */
import { useEffect, useMemo, useRef, useState } from "react"
import { useAxolVideo, type CameraStreams } from "@almond/axol-vr-client"
import { cameraVideoFeeds } from "@/lib/cloud-video"
import { vrHostname } from "@/lib/vr-socket"

/**
 * Headset HUD state relayed by the VR server (`{"type":"hud",...}` messages):
 * the armed save/discard confirmation popup and the record-start countdown.
 * The headset app publishes it so the panel can mirror the popups the
 * operator would see in VR — they may be driving with the controllers while
 * the headset is off. Null when nothing is armed (or no headset connected).
 */
export interface VrHud {
  confirm: "save" | "discard" | null
  countdownRemainingMs: number | null
}

/** What the camera feeds look like now, from {@link useCameraFeeds}. */
export interface CameraFeedsState {
  /** One displayable feed per camera, head first. */
  feeds: Feed[]
  /** The VR server's socket is open. */
  wsOpen: boolean
  /** The server says it streams no video. */
  videoOff: boolean
  /** The connection keeps failing: offer to authorize the certificate. */
  certHint: boolean
  /** The VR server's origin, for the certificate flow. */
  vrOrigin: string
}

/**
 * The live camera feeds from the running operation's VR server, and the
 * socket they arrive on. The panel joins the server
 * (`wss://host:vrPort/ws`) as one more view-only client and negotiates the
 * same WebRTC camera tracks the headset would receive: no new backend video
 * path, and the relay's encoders are shared. One connection serves every
 * view of the feeds on a page.
 *
 * The same socket also carries the relayed headset HUD messages (see
 * VrHud), surfaced through `onHud`, and the live session settings, which
 * is why the open socket is handed out through `onSocket` (the settings
 * card sends its `set` messages on it; see `useAxolSettings`). Both
 * callbacks must be referentially stable (a setState).
 */
export function useCameraFeeds(
  host: string,
  vrPort: number,
  {
    enabled = true,
    onHud,
    onSocket,
  }: {
    enabled?: boolean
    onHud?: (hud: VrHud | null) => void
    onSocket?: (ws: WebSocket | null) => void
  } = {}
): CameraFeedsState {
  const wsRef = useRef<WebSocket | null>(null)
  const [wsOpen, setWsOpen] = useState(false)
  // Consecutive failed connection attempts without ever opening — the
  // signature of an unaccepted self-signed cert (or a server still starting).
  const [failedAttempts, setFailedAttempts] = useState(0)

  const hostname = useMemo(() => vrHostname(host), [host])
  const vrOrigin = `https://${hostname}:${vrPort}`

  // Own the WebSocket to the VR server, reconnecting while mounted: the
  // server only comes up partway through the operation's startup (after the
  // teleop stack connects). Video negotiation itself needs no reconnects —
  // useAxolVideo keeps requesting on this socket until an offer lands.
  useEffect(() => {
    if (!enabled) return
    let closed = false
    let timer: ReturnType<typeof setTimeout> | null = null

    function connect() {
      let ws: WebSocket
      try {
        ws = new WebSocket(`wss://${hostname}:${vrPort}/ws`)
      } catch {
        timer = setTimeout(connect, 3000)
        return
      }
      let opened = false
      wsRef.current = ws
      ws.onopen = () => {
        opened = true
        setWsOpen(true)
        setFailedAttempts(0)
        onSocket?.(ws)
      }
      // Mirror the headset HUD: the server relays the driving client's
      // popup/countdown state as `hud` messages on this same socket.
      ws.addEventListener("message", (event: MessageEvent) => {
        if (!onHud) return
        try {
          const msg = JSON.parse(event.data as string) as { type?: string; value?: unknown }
          if (msg.type !== "hud") return
          const v = msg.value as Partial<VrHud> | null
          onHud(
            v && typeof v === "object"
              ? {
                  confirm: v.confirm === "save" || v.confirm === "discard" ? v.confirm : null,
                  countdownRemainingMs:
                    typeof v.countdownRemainingMs === "number" ? v.countdownRemainingMs : null,
                }
              : null
          )
        } catch {
          // not JSON (or not for us)
        }
      })
      ws.onclose = () => {
        if (wsRef.current === ws) wsRef.current = null
        // The HUD publisher is unreachable through a dead socket: drop any
        // mirrored popup rather than leave a stale dialog up.
        onHud?.(null)
        onSocket?.(null)
        if (closed) return
        setWsOpen(false)
        if (!opened) setFailedAttempts((n) => n + 1)
        timer = setTimeout(connect, 3000)
      }
    }

    connect()
    return () => {
      closed = true
      if (timer) clearTimeout(timer)
      const ws = wsRef.current
      wsRef.current = null
      if (ws) {
        ws.onclose = null
        ws.close()
      }
      setWsOpen(false)
      onSocket?.(null)
    }
  }, [hostname, vrPort, onHud, onSocket, enabled])

  const { streams, available } = useAxolVideo(wsRef, enabled)

  // `available === false` means the server currently reports no video. A new
  // server answers "pending" while its cameras are still starting (available
  // stays null), so a persistent false means streaming is actually off — but
  // debounce it, since an older server can't distinguish the startup race
  // from video-off (useAxolVideo keeps retrying and recovers either way).
  const [videoOff, setVideoOff] = useState(false)
  useEffect(() => {
    if (available !== false) {
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setVideoOff(false)
      return
    }
    const t = setTimeout(() => setVideoOff(true), 10000)
    return () => clearTimeout(t)
  }, [available])

  const feeds = useMemo(() => (enabled ? selectFeeds(streams) : []), [streams, enabled])
  // The scene's live point clouds color themselves from these videos.
  useEffect(() => {
    cameraVideoFeeds.set(feeds)
  }, [feeds])
  useEffect(() => () => cameraVideoFeeds.set([]), [])
  return {
    feeds,
    wsOpen,
    videoOff,
    // A repeatedly-failing connection is either the unaccepted self-signed
    // cert or the VR server still starting; offer the one-tap cert
    // authorize either way (harmless while starting).
    certHint: enabled && !wsOpen && failedAttempts >= 2,
    vrOrigin,
  }
}

export interface Feed {
  /** Camera slot name shown as the label (e.g. "overhead", "left_arm"). */
  name: string
  stream: MediaStream
  /** Side-by-side stereo track: display only the left half (the left eye). */
  leftHalf: boolean
}

/**
 * Pick one displayable feed per camera from the negotiated tracks.
 *
 * - `{name}_sbs` (both eyes packed side-by-side) → shown cropped to the left
 *   eye, labelled `{name}`; any accompanying per-eye tracks are dropped.
 * - `{name}_left` / `{name}_right` (per-eye tracks) → only the left is shown.
 * - anything else (mono or single-eye) → shown as-is.
 */
export function selectFeeds(streams: CameraStreams): Feed[] {
  const names = new Set(Object.keys(streams))
  const feeds: Feed[] = []
  for (const [name, stream] of Object.entries(streams)) {
    if (name.endsWith("_sbs")) {
      feeds.push({ name: name.slice(0, -4), stream, leftHalf: true })
      continue
    }
    if (name.endsWith("_left")) {
      const base = name.slice(0, -5)
      if (names.has(`${base}_sbs`)) continue
      feeds.push({ name: base, stream, leftHalf: false })
      continue
    }
    if (name.endsWith("_right")) {
      const base = name.slice(0, -6)
      if (names.has(`${base}_sbs`) || names.has(`${base}_left`)) continue
      feeds.push({ name: base, stream, leftHalf: false })
      continue
    }
    if (names.has(`${name}_sbs`)) continue
    feeds.push({ name, stream, leftHalf: false })
  }
  // Stable, overhead-first ordering so the primary feed leads the grid.
  return feeds.sort((a, b) =>
    a.name === "overhead" ? -1 : b.name === "overhead" ? 1 : a.name.localeCompare(b.name)
  )
}

/** A feed's display aspect (width / height) before its video reports one: ZED
 *  streams are 16:10 per eye. */
export const FEED_ASPECT = 1.6

const FEED_LABELS: Record<string, string> = {
  overhead: "Head camera",
  left_arm: "Left wrist",
  right_arm: "Right wrist",
}

/** What the operator calls a feed. */
export function feedLabel(name: string): string {
  return FEED_LABELS[name] ?? name.replace(/_/g, " ")
}
