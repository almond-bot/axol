/**
 * The headset's scene and lidar sockets, opened next to the teleop socket.
 *
 * The teleop server announces what it offers on the teleop socket as
 * `{"type": "scene", "value": {"scene": "/scene/ws" | null, "lidar":
 * "/lidar/ws" | null, "nav": bool}}` (plan 2.6). A host that announces
 * nothing (an older one, or a robot without a lidar or depth cameras) gets
 * no scene and no map: the VR app keeps working without them.
 *
 * - Scene socket (`/scene/ws?lod=1`): SCN1 chunks into {@link VrSceneBuffer},
 *   plus the 1 Hz status and 2 Hz camera poses (`lib/scene-protocol.ts`).
 * - Lidar socket (`/lidar/ws?map=1&points=4000`): the saved or live map into
 *   a {@link LidarMap}, the robot's pose on it and the navigation status.
 *   The headset sends the `nav-*` requests of plan 3.5 on it.
 *
 * Both connect on the VR port (8000), so they work over Wi-Fi, a USB tunnel
 * or a Funnel the same way the teleop socket does.
 */
import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react"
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
import {
  isSceneChunk,
  parseSceneChunk,
  parseSceneMessage,
  sceneChunkPositions,
  SCENE_VOXEL,
  SCENE_CHUNK,
  type SceneCameras,
  type SceneChunk,
  type SceneClientMessage,
  type SceneLod,
  type SceneStatus,
} from "@/lib/scene-protocol"

// ======================================================================
// LOCAL NAV PROTOCOL (plan section 3.5). WS7 owns the shared copy in
// `lib/nav-protocol.ts`; integration swaps these definitions for imports
// from there. Keep this block self-contained.
// ======================================================================

/** A place to drive to: a saved waypoint, or a spot on the map (metres, rad). */
export type NavTarget = { waypoint: string } | { x: number; y: number; yaw?: number }

export interface NavGotoMessage {
  type: "nav-goto"
  targets: NavTarget[]
  loop: boolean
}

export interface NavPreviewMessage {
  type: "nav-preview"
  seq: number
  target: NavTarget
}

export interface NavSaveWaypointMessage {
  type: "nav-save-waypoint"
  name: string
  x?: number
  y?: number
  yaw?: number
}

export interface NavDeleteWaypointMessage {
  type: "nav-delete-waypoint"
  name: string
}

export type VrNavMessage =
  | NavGotoMessage
  | NavPreviewMessage
  | NavSaveWaypointMessage
  | NavDeleteWaypointMessage
  | { type: "nav-stop" }
  | { type: "nav-retry" }

/** Reply to `nav-preview`: the planned path, or why there is none. */
export interface NavPreviewReply {
  type: "nav-preview"
  seq: number
  ok: boolean
  /** Path points, x and y in the map frame. */
  path: [number, number][]
  /** Metres. */
  length: number
  /** Seconds. */
  eta: number
  message: string | null
}

export interface NavErrorReply {
  type: "nav-error"
  request: string
  message: string
}

/** The fields plan 3.5 adds to `map.nav` in the lidar status. */
export interface NavStatusExtras {
  queue: { name: string | null; x: number; y: number }[]
  loop: boolean
  /** Index in `queue` of the stop being driven to. */
  stop: number
  /** Seconds left, or null. */
  eta: number | null
  /** Where the robot waits for the way to clear, or null. */
  blockedAt: [number, number] | null
  /** Seconds it has waited, or null. */
  waited: number | null
  localization: { state: "ok" | "searching" | "lost"; match: number | null }
}

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

export function parseNavPreviewReply(raw: unknown): NavPreviewReply | null {
  if (!raw || typeof raw !== "object") return null
  const m = raw as Record<string, unknown>
  if (m.type !== "nav-preview" || !finite(m.seq)) return null
  const path: [number, number][] = []
  if (Array.isArray(m.path)) {
    for (const p of m.path) {
      if (Array.isArray(p) && p.length >= 2 && finite(p[0]) && finite(p[1])) path.push([p[0], p[1]])
    }
  }
  return {
    type: "nav-preview",
    seq: m.seq,
    ok: m.ok === true,
    path,
    length: finite(m.length) ? m.length : 0,
    eta: finite(m.eta) ? m.eta : 0,
    message: typeof m.message === "string" && m.message ? m.message : null,
  }
}

export function parseNavError(raw: unknown): NavErrorReply | null {
  if (!raw || typeof raw !== "object") return null
  const m = raw as Record<string, unknown>
  if (m.type !== "nav-error") return null
  return {
    type: "nav-error",
    request: typeof m.request === "string" ? m.request : "",
    message: typeof m.message === "string" ? m.message : "",
  }
}

/** The 3.5 additions from a `map.nav` object, or null without one. */
export function parseNavExtras(raw: unknown): NavStatusExtras | null {
  if (!raw || typeof raw !== "object") return null
  const n = raw as Record<string, unknown>
  const queue: NavStatusExtras["queue"] = []
  if (Array.isArray(n.queue)) {
    for (const q of n.queue) {
      if (!q || typeof q !== "object") continue
      const { name, x, y } = q as Record<string, unknown>
      if (finite(x) && finite(y)) queue.push({ name: typeof name === "string" ? name : null, x, y })
    }
  }
  const b = n.blockedAt
  const loc = (n.localization ?? {}) as Record<string, unknown>
  const state = loc.state === "ok" || loc.state === "lost" ? loc.state : "searching"
  return {
    queue,
    loop: n.loop === true,
    stop: finite(n.stop) ? n.stop : 0,
    eta: finite(n.eta) ? n.eta : null,
    blockedAt: Array.isArray(b) && finite(b[0]) && finite(b[1]) ? [b[0], b[1]] : null,
    waited: finite(n.waited) ? n.waited : null,
    localization: { state, match: finite(loc.match) ? loc.match : null },
  }
}

// ======================================================================
// END LOCAL NAV PROTOCOL
// ======================================================================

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

/** Scene socket query (plan 2.6): LOD 1 for the headset. */
export const VR_SCENE_QUERY = "lod=1"
/** Lidar socket query (plan 2.6): the map, and small scans. */
export const VR_LIDAR_QUERY = "map=1&points=4000"

// ---------------------------------------------------------------- scene

/** Chunks per block side. A block (64 chunks) is one draw call. */
export const BLOCK_CHUNKS = 4

/** Cells the headset keeps at most; the oldest chunks go first past it. */
export const VR_SCENE_STORE_CAP = 1_500_000

/** sRGB byte to linear 0..1, for vertex colors. */
const SRGB_TO_LINEAR = (() => {
  const lut = new Float32Array(256)
  for (let i = 0; i < 256; i++) {
    const c = i / 255
    lut[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  }
  return lut
})()

export interface VrChunk {
  key: string
  block: string
  lod: SceneLod
  count: number
  /** Scene-frame cell centres, xyz per cell. */
  positions: Float32Array
  /** Linear RGB 0..1 per cell. */
  colors: Float32Array
}

export interface VrBlockBuffers {
  positions: Float32Array
  colors: Float32Array
  count: number
  /** Coarsest LOD among the block's chunks, for the point size. */
  lod: SceneLod
}

/**
 * The fused scene as the headset holds it: SCN1 chunks keyed by chunk and
 * grouped into blocks of {@link BLOCK_CHUNKS}^3 chunks. A change marks its
 * block dirty, and the renderer rebuilds dirty blocks when it has time.
 *
 * Small and self-contained on purpose: integration can swap it for the
 * control panel's `lib/scene-cloud.ts` (WS5).
 */
export class VrSceneBuffer {
  epoch = -1
  voxel = SCENE_VOXEL
  readonly chunks = new Map<string, VrChunk>()
  readonly blocks = new Map<string, Set<string>>()
  readonly dirty = new Set<string>()
  total = 0
  /** Ticks on every change. */
  revision = 0
  private order: string[] = []

  /** Apply one chunk. A chunk from another epoch clears the scene first. */
  apply(c: SceneChunk) {
    if (c.epoch !== this.epoch || c.replaceAll) {
      if (this.chunks.size > 0) this.clear()
      this.epoch = c.epoch
    }
    if (c.deleteChunk && c.replaceAll && c.count === 0) {
      this.revision++
      return
    }
    const key = `${c.cx},${c.cy},${c.cz}`
    this.drop(key)
    if (c.deleteChunk || c.count === 0) {
      this.revision++
      return
    }
    const block = blockKeyOf(c.cx, c.cy, c.cz)
    const colors = new Float32Array(c.count * 3)
    for (let i = 0; i < c.count * 3; i++) colors[i] = SRGB_TO_LINEAR[c.rgb[i]]
    this.chunks.set(key, {
      key,
      block,
      lod: c.lod,
      count: c.count,
      positions: sceneChunkPositions(c, this.voxel),
      colors,
    })
    let members = this.blocks.get(block)
    if (!members) {
      members = new Set()
      this.blocks.set(block, members)
    }
    members.add(key)
    this.dirty.add(block)
    this.total += c.count
    this.order.push(key)
    this.evict()
    this.revision++
  }

  private drop(key: string) {
    const old = this.chunks.get(key)
    if (!old) return
    this.chunks.delete(key)
    this.total -= old.count
    const members = this.blocks.get(old.block)
    members?.delete(key)
    if (members && members.size === 0) this.blocks.delete(old.block)
    this.dirty.add(old.block)
  }

  private evict() {
    while (this.total > VR_SCENE_STORE_CAP && this.order.length > 0) {
      const key = this.order.shift()!
      // A key re-sent later sits further back in `order` too; skip stale hits.
      if (this.order.includes(key)) continue
      this.drop(key)
    }
    if (this.order.length > this.chunks.size * 4) {
      const live = new Set(this.chunks.keys())
      const seen = new Set<string>()
      const next: string[] = []
      for (let i = this.order.length - 1; i >= 0; i--) {
        const k = this.order[i]
        if (live.has(k) && !seen.has(k)) {
          seen.add(k)
          next.push(k)
        }
      }
      this.order = next.reverse()
    }
  }

  clear() {
    for (const block of this.blocks.keys()) this.dirty.add(block)
    this.chunks.clear()
    this.blocks.clear()
    this.order = []
    this.total = 0
    this.revision++
  }

  /** Clear and forget the epoch (the socket went away). */
  reset() {
    this.clear()
    this.epoch = -1
  }

  /** Points in a block. */
  blockCount(block: string): number {
    let n = 0
    for (const key of this.blocks.get(block) ?? []) n += this.chunks.get(key)?.count ?? 0
    return n
  }

  /** Scene-frame centre of a block (m). */
  blockCenter(block: string): [number, number, number] {
    const [bx, by, bz] = block.split(",").map(Number)
    const size = BLOCK_CHUNKS * SCENE_CHUNK * this.voxel
    return [(bx + 0.5) * size, (by + 0.5) * size, (bz + 0.5) * size]
  }

  /**
   * One block's points in a spread-out order (see `permutationStep`), so
   * any prefix is an even subset, or null when the block is empty.
   */
  buildBlock(block: string, step: (n: number) => number): VrBlockBuffers | null {
    const keys = this.blocks.get(block)
    if (!keys || keys.size === 0) return null
    let count = 0
    let lod: SceneLod = 0
    for (const k of keys) {
      const c = this.chunks.get(k)
      if (!c) continue
      count += c.count
      if (c.lod > lod) lod = c.lod
    }
    const srcP = new Float32Array(count * 3)
    const srcC = new Float32Array(count * 3)
    let at = 0
    for (const k of keys) {
      const c = this.chunks.get(k)
      if (!c) continue
      srcP.set(c.positions, at * 3)
      srcC.set(c.colors, at * 3)
      at += c.count
    }
    const positions = new Float32Array(count * 3)
    const colors = new Float32Array(count * 3)
    const s = step(count)
    let j = 0
    for (let i = 0; i < count; i++) {
      const o = i * 3
      const p = j * 3
      positions[o] = srcP[p]
      positions[o + 1] = srcP[p + 1]
      positions[o + 2] = srcP[p + 2]
      colors[o] = srcC[p]
      colors[o + 1] = srcC[p + 1]
      colors[o + 2] = srcC[p + 2]
      j = (j + s) % count
    }
    return { positions, colors, count, lod }
  }
}

/** Block key of a chunk key. */
export function blockKeyOf(cx: number, cy: number, cz: number): string {
  const b = (v: number) => Math.floor(v / BLOCK_CHUNKS)
  return `${b(cx)},${b(cy)},${b(cz)}`
}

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
  scene: VrSceneBuffer
  sceneStatus: SceneStatus | null
  /** Latest camera poses (2 Hz), read from a frame loop. */
  camerasRef: RefObject<SceneCameras | null>
  map: LidarMap
  mapStatus: LidarMapStatus | null
  navExtras: NavStatusExtras | null
  /** The last `nav-preview` reply. */
  preview: NavPreviewReply | null
  /** The last `nav-error` reply. */
  navError: NavErrorReply | null
  sendScene: (msg: SceneClientMessage) => void
  sendNav: (msg: VrNavMessage) => void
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
  const scene = useMemo(() => new VrSceneBuffer(), [])
  const map = useMemo(() => new LidarMap(), [])
  const camerasRef = useRef<SceneCameras | null>(null)
  const sceneSend = useRef<(text: string) => void>(() => {})
  const navSend = useRef<(text: string) => void>(() => {})
  const [sceneStatus, setSceneStatus] = useState<SceneStatus | null>(null)
  const [mapStatus, setMapStatus] = useState<LidarMapStatus | null>(null)
  const [navExtras, setNavExtras] = useState<NavStatusExtras | null>(null)
  const [preview, setPreview] = useState<NavPreviewReply | null>(null)
  const [navError, setNavError] = useState<NavErrorReply | null>(null)

  const sceneUrl = hostname && scenePath ? sideSocketUrl(hostname, scenePath, VR_SCENE_QUERY) : null
  const lidarUrl = hostname && lidarPath ? sideSocketUrl(hostname, lidarPath, VR_LIDAR_QUERY) : null

  useEffect(() => {
    if (!sceneUrl) return
    const socket = connectSideSocket(
      sceneUrl,
      (data) => {
        if (data instanceof ArrayBuffer) {
          if (!isSceneChunk(data)) return
          const chunk = parseSceneChunk(data)
          if (chunk) scene.apply(chunk)
          return
        }
        try {
          const msg = parseSceneMessage(JSON.parse(data))
          if (!msg) return
          if (msg.type === "status") {
            if (msg.voxel > 0) scene.voxel = msg.voxel
            setSceneStatus((prev) => (JSON.stringify(prev) === JSON.stringify(msg) ? prev : msg))
          } else if (msg.type === "cameras") {
            camerasRef.current = msg
          }
        } catch {
          // not JSON
        }
      },
      () => {
        scene.reset()
        camerasRef.current = null
        setSceneStatus(null)
      }
    )
    sceneSend.current = socket.send
    return () => {
      sceneSend.current = () => {}
      socket.close()
    }
  }, [sceneUrl, scene])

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
            case "nav-preview": {
              const reply = parseNavPreviewReply(raw)
              if (reply) setPreview(reply)
              return
            }
            case "nav-error": {
              const err = parseNavError(raw)
              if (err) setNavError(err)
              return
            }
            case "status": {
              const map0 = raw.map as Record<string, unknown> | undefined
              const next = parseMapStatus(map0)
              map.setNav(next?.nav ?? null)
              setMapStatus((prev) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next))
              const extras = parseNavExtras(map0?.nav)
              setNavExtras((prev) =>
                JSON.stringify(prev) === JSON.stringify(extras) ? prev : extras
              )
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
        setNavExtras(null)
        setPreview(null)
      }
    )
    navSend.current = socket.send
    return () => {
      navSend.current = () => {}
      socket.close()
    }
  }, [lidarUrl, map])

  const sendScene = useCallback(
    (msg: SceneClientMessage) => sceneSend.current(JSON.stringify(msg)),
    []
  )
  const sendNav = useCallback((msg: VrNavMessage) => {
    setNavError(null)
    navSend.current(JSON.stringify(msg))
  }, [])

  return {
    scene,
    sceneStatus,
    camerasRef,
    map,
    mapStatus,
    navExtras,
    preview,
    navError,
    sendScene,
    sendNav,
  }
}
