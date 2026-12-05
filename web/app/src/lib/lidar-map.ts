/**
 * The live map on the Sensors page: map points, where the robot has been and
 * where it is now, from `/api/lidar/ws?map=1` (server side:
 * `almond_axol/serve/lidar_map.py`). Kept free of three.js so it tests
 * without a renderer.
 */
import { type Matrix4 } from "three"
import { heightColor } from "@/lib/lidar"

/**
 * What the map is doing: building (`mapping`), finding the robot on a saved
 * map, or adding to a saved map (`updating`).
 */
export type LidarMapState =
  | "starting"
  | "mapping"
  | "updating"
  | "initializing"
  | "ok"
  | "weak"
  | "lost"
  | "error"

export interface LidarMapStatus {
  /** The saved map shown, or null for a live map. */
  source: string | null
  /** Adding what the robot sees now to the saved map. */
  updating: boolean
  epoch: number
  error: string | null
  state: LidarMapState
  /** Points in the map. */
  points: number
  /** Metres driven since the map started. */
  distance: number
  /** The map reached its size limit and stopped growing. */
  full: boolean
  /** A live map or an update with something in it, which Save map can save. */
  canSave: boolean
  /** The last Save map on this map, or null. */
  save: MapSave | null
  /** Driving to goals, on a saved map; null on a live map. */
  nav: NavStatus | null
}

/** A named place on a saved map, in metres and radians in the map frame. */
export interface NavWaypoint {
  name: string
  x: number
  y: number
  yaw: number
}

/**
 * Driving to a goal on a saved map (server: `NavSession`, through
 * `almond_axol/serve/lidar_link.py`).
 */
export interface NavStatus {
  /** `idle`, `driving`, `blocked`, `arrived`, `failed`, `stopped`, `localizing` or `not localized`. */
  state: string
  /** What the robot is doing, for the operator. */
  message: string
  goal: string | null
  /** Metres left to the goal while driving. */
  remaining: number
  /** The planned path, x and y per point, in the map frame. */
  path: number[]
  waypoints: NavWaypoint[]
  /** Obstacles that aren't on the map, which the robot plans around. */
  obstacles: number
  /** Why the robot can't drive to a goal now, or null when it can. */
  driveBlocker: string | null
  /** The last request's problem, or null. */
  error: string | null
}

/** A drive in progress, which Stop ends. */
export function navActive(nav: NavStatus | null): boolean {
  return nav !== null && (nav.state === "driving" || nav.state === "blocked")
}

function finite(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v)
}

export function parseNavStatus(raw: unknown): NavStatus | null {
  if (!raw || typeof raw !== "object") return null
  const n = raw as Record<string, unknown>
  const text = (v: unknown) => (typeof v === "string" && v ? v : null)
  const path: number[] = []
  if (Array.isArray(n.path)) {
    for (const p of n.path) {
      if (Array.isArray(p) && p.length === 2 && finite(p[0]) && finite(p[1])) path.push(p[0], p[1])
    }
  }
  const waypoints: NavWaypoint[] = []
  if (Array.isArray(n.waypoints)) {
    for (const w of n.waypoints) {
      if (!w || typeof w !== "object") continue
      const { name, x, y, yaw } = w as Record<string, unknown>
      if (typeof name === "string" && finite(x) && finite(y))
        waypoints.push({ name, x, y, yaw: finite(yaw) ? yaw : 0 })
    }
  }
  return {
    state: typeof n.state === "string" ? n.state : "localizing",
    message: typeof n.message === "string" ? n.message : "",
    goal: text(n.goal),
    remaining: finite(n.remaining) ? n.remaining : 0,
    path,
    waypoints,
    obstacles: finite(n.obstacles) ? n.obstacles : 0,
    driveBlocker: text(n.driveBlocker),
    error: text(n.error),
  }
}

/** Saving the live map for navigation. `exists`: a map has that name already. */
export interface MapSave {
  state: "saving" | "saved" | "exists" | "error"
  name: string
  error: string | null
}

const SAVE_STATES = new Set<MapSave["state"]>(["saving", "saved", "exists", "error"])

function parseSave(raw: unknown): MapSave | null {
  if (!raw || typeof raw !== "object") return null
  const s = raw as Record<string, unknown>
  if (!SAVE_STATES.has(s.state as MapSave["state"])) return null
  return {
    state: s.state as MapSave["state"],
    name: typeof s.name === "string" ? s.name : "",
    error: typeof s.error === "string" && s.error ? s.error : null,
  }
}

const STATES = new Set<LidarMapState>([
  "starting",
  "mapping",
  "updating",
  "initializing",
  "ok",
  "weak",
  "lost",
  "error",
])

export function parseMapStatus(raw: unknown): LidarMapStatus | null {
  if (!raw || typeof raw !== "object") return null
  const m = raw as Record<string, unknown>
  const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : 0)
  return {
    source: typeof m.source === "string" && m.source ? m.source : null,
    updating: m.updating === true,
    epoch: num(m.epoch),
    error: typeof m.error === "string" && m.error ? m.error : null,
    state: STATES.has(m.state as LidarMapState) ? (m.state as LidarMapState) : "starting",
    points: num(m.points),
    distance: num(m.distance),
    full: m.full === true,
    canSave: m.canSave === true,
    save: parseSave(m.save),
    nav: parseNavStatus(m.nav),
  }
}

/** One status line for the map, and how it should look. */
export function mapStatusLine(status: LidarMapStatus | null): {
  text: string
  tone: "ok" | "wait" | "bad"
} {
  if (!status) return { text: "Waiting for the lidar…", tone: "wait" }
  if (status.error) return { text: status.error, tone: "bad" }
  const size =
    status.points >= 1000
      ? `${Math.round(status.points / 1000)}k points`
      : `${status.points} points`
  switch (status.state) {
    case "mapping":
      return {
        text: `Mapping, ${status.distance.toFixed(1)} m driven, ${size}${status.full ? " (full)" : ""}`,
        tone: "ok",
      }
    case "updating":
      return {
        text: `Updating the map, ${status.distance.toFixed(1)} m driven${status.full ? " (full)" : ""}`,
        tone: "ok",
      }
    case "ok":
      return { text: `On the map, ${status.distance.toFixed(1)} m driven`, tone: "ok" }
    case "weak":
      return { text: "On the map, weak match", tone: "wait" }
    case "lost":
      return { text: "Lost. Drive back to a mapped area.", tone: "bad" }
    case "initializing":
      return { text: "Finding the robot on the map…", tone: "wait" }
    case "error":
      return { text: "The map stopped", tone: "bad" }
    default:
      return {
        text: status.source ? "Loading the map…" : "Starting the map…",
        tone: "wait",
      }
  }
}

/** A map update: the whole map (`replace`) or points to add. */
export interface MapChunk {
  epoch: number
  replace: boolean
  /** Metres, map frame (Z up), xyz per point. */
  positions: Float32Array
}

const MAP_MAGIC = 0x314d444c // "LDM1", little-endian
const MAP_HEADER = 16

export function parseMapChunk(buf: ArrayBuffer): MapChunk | null {
  if (buf.byteLength < MAP_HEADER) return null
  const view = new DataView(buf)
  if (view.getUint32(0, true) !== MAP_MAGIC) return null
  const epoch = view.getUint32(4, true)
  const replace = (view.getUint32(8, true) & 1) === 1
  const n = view.getUint32(12, true)
  if (buf.byteLength < MAP_HEADER + n * 6) return null
  const cm = new Int16Array(buf.slice(MAP_HEADER, MAP_HEADER + n * 6))
  const positions = new Float32Array(n * 3)
  for (let i = 0; i < positions.length; i++) positions[i] = cm[i] / 100
  return { epoch, replace, positions }
}

/** True if a binary message is a map chunk (rather than a scan). */
export function isMapChunk(buf: ArrayBuffer): boolean {
  return buf.byteLength >= 4 && new DataView(buf).getUint32(0, true) === MAP_MAGIC
}

/** The robot's pose on the map. */
export interface MapPose {
  epoch: number
  /** The first three rows of T_map_base, row by row. */
  m: number[]
  state: LidarMapState
  match: number | null
  /** The scan this pose is for (its `seq`), when the server says. */
  seq: number | null
}

export function parseMapPose(raw: unknown): MapPose | null {
  if (!raw || typeof raw !== "object") return null
  const msg = raw as Record<string, unknown>
  if (msg.type !== "pose" || !Array.isArray(msg.m) || msg.m.length !== 12) return null
  if (!msg.m.every((v) => typeof v === "number" && Number.isFinite(v))) return null
  return {
    epoch: typeof msg.epoch === "number" ? msg.epoch : 0,
    m: msg.m as number[],
    state: STATES.has(msg.state as LidarMapState) ? (msg.state as LidarMapState) : "mapping",
    match: typeof msg.match === "number" ? msg.match : null,
    seq: typeof msg.seq === "number" ? msg.seq : null,
  }
}

export function parseMapTrail(raw: unknown): { epoch: number; points: number[] } | null {
  if (!raw || typeof raw !== "object") return null
  const msg = raw as Record<string, unknown>
  if (msg.type !== "trail" || !Array.isArray(msg.points)) return null
  const points: number[] = []
  for (const p of msg.points) {
    if (Array.isArray(p) && p.length === 3 && p.every((v) => typeof v === "number")) {
      points.push(p[0], p[1], p[2])
    }
  }
  return { epoch: typeof msg.epoch === "number" ? msg.epoch : 0, points }
}

/**
 * Obstacles that aren't on the saved map, which navigation remembers and
 * plans around (server: `almond_axol/nav/obstacles.py`).
 */
export interface MapObstacles {
  epoch: number
  /** Cell size, metres. */
  size: number
  /** Cell centres, x and y per cell, metres in the map frame. */
  cells: Float32Array
}

export function parseMapObstacles(raw: unknown): MapObstacles | null {
  if (!raw || typeof raw !== "object") return null
  const msg = raw as Record<string, unknown>
  if (msg.type !== "obstacles" || !Array.isArray(msg.cells)) return null
  const flat = msg.cells
  const n = Math.floor(flat.length / 2)
  const cells = new Float32Array(n * 2)
  let k = 0
  for (let i = 0; i < n; i++) {
    const x = flat[2 * i]
    const y = flat[2 * i + 1]
    if (!finite(x) || !finite(y)) continue
    cells[k++] = x / 100
    cells[k++] = y / 100
  }
  return {
    epoch: finite(msg.epoch) ? msg.epoch : 0,
    size: finite(msg.size) && msg.size > 0 ? msg.size : 0.1,
    cells: cells.slice(0, k),
  }
}

const TRAIL_STEP = 0.1

/**
 * The map, trail and pose as they arrive. Buffers grow in place; `revision`
 * ticks on any change and `generation` when the map was replaced, so a
 * renderer knows whether to upload only the new points.
 */
export class LidarMap {
  epoch = -1
  positions = new Float32Array(0)
  colors = new Float32Array(0)
  count = 0
  /** Ticks on every change. */
  revision = 0
  /** Ticks when the buffers or the whole map were replaced. */
  generation = 0
  trail: number[] = []
  pose: MapPose | null = null
  /** The drive to a goal, for the 3D view's path and waypoints. */
  nav: NavStatus | null = null
  /** Remembered obstacles' centres, x and y per cell (see {@link MapObstacles}). */
  obstacles: Float32Array = new Float32Array(0)
  obstacleSize = 0.1
  /** Ticks when the obstacles change. */
  obstacleRevision = 0
  private listeners = new Set<() => void>()

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn)
    return () => this.listeners.delete(fn)
  }

  private changed() {
    this.revision++
    for (const fn of this.listeners) fn()
  }

  private reserve(total: number) {
    if (total <= this.positions.length / 3) return
    let cap = Math.max(65536, this.positions.length / 3)
    while (cap < total) cap *= 2
    const positions = new Float32Array(cap * 3)
    const colors = new Float32Array(cap * 3)
    positions.set(this.positions.subarray(0, this.count * 3))
    colors.set(this.colors.subarray(0, this.count * 3))
    this.positions = positions
    this.colors = colors
    // New buffers: the renderer uploads everything again.
    this.generation++
  }

  /** Apply a map update. Updates for an older map are ignored. */
  apply(chunk: MapChunk) {
    if (chunk.replace) {
      this.epoch = chunk.epoch
      this.count = 0
      this.trail = []
      this.pose = null
      this.dropObstacles()
      this.generation++
    } else if (chunk.epoch !== this.epoch) {
      return
    }
    const n = chunk.positions.length / 3
    this.reserve(this.count + n)
    this.positions.set(chunk.positions, this.count * 3)
    for (let i = 0; i < n; i++) {
      const at = (this.count + i) * 3
      heightColor(chunk.positions[i * 3 + 2], this.colors, at)
    }
    this.count += n
    this.changed()
  }

  setNav(nav: NavStatus | null) {
    if (JSON.stringify(nav) === JSON.stringify(this.nav)) return
    this.nav = nav
    this.changed()
  }

  setObstacles(obstacles: MapObstacles) {
    if (obstacles.epoch !== this.epoch) return
    this.obstacles = obstacles.cells
    this.obstacleSize = obstacles.size
    this.obstacleRevision++
    this.changed()
  }

  private dropObstacles() {
    if (this.obstacles.length === 0) return
    this.obstacles = new Float32Array(0)
    this.obstacleRevision++
  }

  setTrail(epoch: number, points: number[]) {
    if (epoch !== this.epoch) return
    this.trail = points
    this.changed()
  }

  setPose(pose: MapPose) {
    if (pose.epoch !== this.epoch) return
    this.pose = pose
    const [x, y, z] = [pose.m[3], pose.m[7], pose.m[11]]
    const t = this.trail
    const n = t.length
    if (n < 3 || Math.hypot(x - t[n - 3], y - t[n - 2]) >= TRAIL_STEP) t.push(x, y, z)
    this.changed()
  }

  clear() {
    this.epoch = -1
    this.count = 0
    this.trail = []
    this.pose = null
    this.nav = null
    this.dropObstacles()
    this.generation++
    this.changed()
  }
}

/** The saved maps the host offers (`axol nav.map`). */
export async function fetchSavedMaps(url: string): Promise<string[]> {
  try {
    const r = await fetch(url)
    if (!r.ok) return []
    const body = (await r.json()) as { maps?: unknown }
    return Array.isArray(body.maps) ? body.maps.filter((m) => typeof m === "string") : []
  } catch {
    return []
  }
}

/** T_map_base from a pose message, or identity. */
export function poseMatrix(m: number[] | null | undefined, out: Matrix4): Matrix4 {
  if (!m) return out.identity()
  return out.set(
    m[0],
    m[1],
    m[2],
    m[3],
    m[4],
    m[5],
    m[6],
    m[7],
    m[8],
    m[9],
    m[10],
    m[11],
    0,
    0,
    0,
    1
  )
}
