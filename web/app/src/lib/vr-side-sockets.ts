/**
 * The headset's scene and lidar sockets, opened next to the teleop socket.
 *
 * The teleop server announces what it offers on the teleop socket as
 * `{"type": "scene", "value": {"scene": "/scene/ws" | null, "lidar":
 * "/lidar/ws" | null, "nav": bool}}` (plan 2.6). A host that announces
 * nothing (an older one, or a robot without a lidar or depth cameras) gets
 * no scene and no map: the VR app keeps working without them.
 *
 * - Scene socket (`/scene/ws`): a {@link SceneStream} that puts the SCN1
 *   chunks in a {@link SceneCloud} and keeps the 1 Hz status and 2 Hz camera
 *   poses (`lib/scene-protocol.ts`). The host starts a headset at LOD 1,
 *   300k points and 1 MB/s. The headset then sends its own view.
 * - Lidar socket (`/lidar/ws?map=1&points=4000`): the saved or live map into
 *   a {@link LidarMap}, the robot's pose on it and the navigation status.
 *   The headset sends the `nav-*` requests of `lib/nav-protocol.ts` on it,
 *   and the replies meant for it go to `navReplies`.
 *
 * Both connect on the VR port (8000), so they work over Wi-Fi, a USB tunnel
 * or a Funnel the same way the teleop socket does.
 */
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type RefObject,
} from "react"
import { resolveAuthority, type AxolSceneAnnounce } from "@almond/axol-vr-client"
import {
  isMapChunk,
  LidarMap,
  parseMapChunk,
  parseMapObstacles,
  parseMapPose,
  parseMapStatus,
  parseMapTrail,
  type LidarMapStatus,
} from "@/lib/lidar-map"
import { SceneCloud } from "@/lib/scene-cloud"
import { SceneStream, type SceneSnapshot } from "@/lib/scene-stream"
import type { SceneStatus } from "@/lib/scene-protocol"
import { NavReplies, parseNavReply, type NavCommand } from "@/lib/nav-protocol"

/** The `scene` announce from the teleop socket, or null when `msg` isn't one. */
export function parseSceneAnnounce(msg: unknown): AxolSceneAnnounce | null {
  if (!msg || typeof msg !== "object") return null
  const m = msg as { type?: unknown; value?: unknown }
  if (m.type !== "scene" || !m.value || typeof m.value !== "object") return null
  const v = m.value as Record<string, unknown>
  const path = (p: unknown) => (typeof p === "string" && p.startsWith("/") ? p : null)
  return { scene: path(v.scene), lidar: path(v.lidar), nav: v.nav === true }
}

/** `wss://host:port/path?query` on the VR port for an entered host. */
export function sideSocketUrl(host: string, path: string, query: string, port = 8000): string {
  return `wss://${resolveAuthority(host, port)}${path}${query ? `?${query}` : ""}`
}

/** Lidar socket query (plan 2.6): the map, and small scans. */
export const VR_LIDAR_QUERY = "map=1&points=4000"

// ---------------------------------------------------------------- scene

/**
 * Points the headset's scene buffers hold: the Quest's 300k drawn points,
 * plus room for the cloud's per-chunk headroom.
 */
export const VR_SCENE_CAPACITY = 450_000

const OFF_SNAPSHOT: SceneSnapshot = { link: "off", status: null }
const noSubscribe = () => () => {}
const offSnapshot = () => OFF_SNAPSHOT

// ---------------------------------------------------------------- sockets

const RECONNECT_MS = 2000

/**
 * Connect to `url`, reconnecting every 2 s until `close()`. `send` drops
 * messages while the socket is down. `onDown` runs on every disconnect.
 */
export function connectSideSocket(
  url: string,
  onMessage: (data: ArrayBuffer | string) => void,
  onDown: () => void
): { send: (text: string) => void; close: () => void } {
  let ws: WebSocket | null = null
  let live: WebSocket | null = null
  let retry: ReturnType<typeof setTimeout> | null = null
  let closed = false
  const connect = () => {
    if (closed) return
    try {
      ws = new WebSocket(url)
    } catch {
      retry = setTimeout(connect, RECONNECT_MS)
      return
    }
    ws.binaryType = "arraybuffer"
    const open = ws
    ws.onopen = () => {
      live = open
    }
    ws.onmessage = (event: MessageEvent) => onMessage(event.data as ArrayBuffer | string)
    ws.onclose = () => {
      if (live === open) live = null
      onDown()
      if (!closed) retry = setTimeout(connect, RECONNECT_MS)
    }
    ws.onerror = () => open.close()
  }
  connect()
  return {
    send: (text) => {
      if (live && live.readyState === WebSocket.OPEN) live.send(text)
    },
    close: () => {
      closed = true
      if (retry) clearTimeout(retry)
      live = null
      if (ws) {
        ws.onclose = null
        ws.onmessage = null
        ws.close()
      }
      onDown()
    },
  }
}

/**
 * Listen on the teleop socket for the `scene` announce while `connected`.
 * Asks the server to replay its announcements once the listener is on, so
 * an announce sent before React attached it is not missed.
 */
export function useSceneAnnounce(
  wsRef: RefObject<WebSocket | null>,
  connected: boolean
): AxolSceneAnnounce | null {
  const [announce, setAnnounce] = useState<AxolSceneAnnounce | null>(null)
  useEffect(() => {
    const ws = connected ? wsRef.current : null
    if (!ws) return
    const onMessage = (event: MessageEvent) => {
      if (typeof event.data !== "string") return
      try {
        const next = parseSceneAnnounce(JSON.parse(event.data))
        if (next)
          setAnnounce((prev) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next))
      } catch {
        // not JSON
      }
    }
    ws.addEventListener("message", onMessage)
    if (ws.readyState === WebSocket.OPEN)
      ws.send(JSON.stringify({ type: "session-config-request" }))
    return () => {
      ws.removeEventListener("message", onMessage)
      setAnnounce(null)
    }
  }, [wsRef, connected])
  return announce
}

export interface VrSideSockets {
  /**
   * The scene link while the scene socket is open: its cloud, camera poses,
   * and `setView`, `reset` and `pause`. Read it from a frame loop.
   */
  sceneStream: SceneStream | null
  sceneStatus: SceneStatus | null
  map: LidarMap
  mapStatus: LidarMapStatus | null
  /** `nav-preview` and `nav-error` replies sent to this headset. */
  navReplies: NavReplies
  sendNav: (msg: NavCommand) => void
}

/**
 * Open the scene socket while `scenePath` is set and the lidar socket while
 * `lidarPath` is set (both from the announce, and only while the headset
 * shows the scene or the map).
 */
export function useVrSideSockets({
  hostname,
  scenePath,
  lidarPath,
}: {
  hostname: string
  scenePath: string | null
  lidarPath: string | null
}): VrSideSockets {
  const map = useMemo(() => new LidarMap(), [])
  const navSend = useRef<(text: string) => void>(() => {})
  const [mapStatus, setMapStatus] = useState<LidarMapStatus | null>(null)
  const navReplies = useMemo(() => new NavReplies(), [])

  const sceneUrl = hostname && scenePath ? sideSocketUrl(hostname, scenePath, "") : null
  const lidarUrl = hostname && lidarPath ? sideSocketUrl(hostname, lidarPath, VR_LIDAR_QUERY) : null

  // One stream per scene URL. Stopping it (the scene turned off, or the
  // headset left the session) drops the scene.
  const sceneStream = useMemo(
    () =>
      sceneUrl
        ? new SceneStream({ url: sceneUrl, cloud: new SceneCloud(VR_SCENE_CAPACITY) })
        : null,
    [sceneUrl]
  )
  useEffect(() => {
    if (!sceneStream) return
    sceneStream.start()
    return () => sceneStream.stop()
  }, [sceneStream])
  const sceneSnapshot = useSyncExternalStore(
    sceneStream?.subscribe ?? noSubscribe,
    sceneStream?.getSnapshot ?? offSnapshot
  )

  useEffect(() => {
    if (!lidarUrl) return
    const socket = connectSideSocket(
      lidarUrl,
      (data) => {
        if (data instanceof ArrayBuffer) {
          // Scans are not drawn in the headset; only the map is.
          if (!isMapChunk(data)) return
          const chunk = parseMapChunk(data)
          if (chunk) map.apply(chunk)
          return
        }
        try {
          const raw = JSON.parse(data) as Record<string, unknown>
          switch (raw.type) {
            case "pose": {
              const pose = parseMapPose(raw)
              if (pose) map.setPose(pose)
              return
            }
            case "obstacles": {
              const obstacles = parseMapObstacles(raw)
              if (obstacles) map.setObstacles(obstacles)
              return
            }
            case "trail": {
              const trail = parseMapTrail(raw)
              if (trail) map.setTrail(trail.epoch, trail.points)
              return
            }
            case "nav-preview":
            case "nav-error": {
              const reply = parseNavReply(raw)
              if (reply) navReplies.push(reply)
              return
            }
            case "status": {
              const map0 = raw.map as Record<string, unknown> | undefined
              const next = parseMapStatus(map0)
              map.setNav(next?.nav ?? null)
              setMapStatus((prev) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next))
              return
            }
          }
        } catch {
          // not JSON
        }
      },
      () => {
        map.clear()
        setMapStatus(null)
      }
    )
    navSend.current = socket.send
    return () => {
      navSend.current = () => {}
      socket.close()
    }
  }, [lidarUrl, map, navReplies])

  const sendNav = useCallback((msg: NavCommand) => navSend.current(JSON.stringify(msg)), [])

  return {
    sceneStream,
    sceneStatus: sceneSnapshot.status,
    map,
    mapStatus,
    navReplies,
    sendNav,
  }
}
