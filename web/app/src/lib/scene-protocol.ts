/**
 * The fused 3D scene stream from `axol serve` (`/api/scene/ws` on the panel
 * port, `/scene/ws` on the VR port), kept free of three.js so it tests
 * without a renderer. Mirrors `almond_axol/scene/protocol.py`.
 *
 * Binary messages are "SCN1" voxel chunks. Each replaces everything the
 * client holds for that chunk key. All little-endian:
 *
 *     "SCN1" | epoch u32 | flags u32 | cx i16 | cy i16 | cz i16 | lod u8 | pad u8
 *            | version u32 | n u32 | idx u16[n] | rgb u8[n*3] | seen u16[n]
 *
 * - A chunk key is the same at every LOD: the chunk's corner is
 *   `(cx, cy, cz) * SCENE_CHUNK * voxel` in the scene frame (metres, Z up).
 * - At `lod` the chunk has `S = SCENE_CHUNK >> lod` cells per side (32, or 16
 *   at LOD 1) of `voxel * 2^lod` metres. `idx = x + S*y + S*S*z`.
 * - `seen` is whole seconds since the session started when the cell was last
 *   observed.
 * - Flag 1 (replace-all): drop every chunk first. Flag 2 (delete-chunk): drop
 *   this chunk (no cells). Both with no cells clears the scene.
 *
 * JSON messages are the status, camera poses and pick replies below.
 */

export const SCENE_MAGIC = 0x314e4353 // "SCN1" little-endian
export const SCENE_FLAG_REPLACE_ALL = 1
export const SCENE_FLAG_DELETE_CHUNK = 2
/** Cells per chunk side at LOD 0. */
export const SCENE_CHUNK = 32
/** LOD-0 cell size (m). */
export const SCENE_VOXEL = 0.02
export const SCENE_MAX_LOD = 1
export const SCENE_HEADER = 28

export type SceneLod = 0 | 1

/** One decoded SCN1 chunk. */
export interface SceneChunk {
  epoch: number
  flags: number
  /** Drop every chunk you hold before applying this one. */
  replaceAll: boolean
  /** Drop this chunk (it carries no cells). */
  deleteChunk: boolean
  cx: number
  cy: number
  cz: number
  lod: SceneLod
  version: number
  count: number
  /** Cell index per cell, `x + S*y + S*S*z`. */
  idx: Uint16Array
  /** sRGB, 3 bytes per cell. */
  rgb: Uint8Array
  /** Seconds since session start when each cell was last observed. */
  seen: Uint16Array
}

/** Whether a binary message starts with the SCN1 magic (does not validate). */
export function isSceneChunk(buf: ArrayBuffer): boolean {
  return buf.byteLength >= 4 && new DataView(buf).getUint32(0, true) === SCENE_MAGIC
}

/** Cells per chunk side at `lod`. */
export function sceneSide(lod: SceneLod): number {
  return SCENE_CHUNK >> lod
}

/** Edge length of one cell at `lod` (m). */
export function sceneCellSize(lod: SceneLod, voxel = SCENE_VOXEL): number {
  return voxel * (1 << lod)
}

/** Scene-frame corner of a chunk (m). The same at every LOD. */
export function chunkOrigin(
  cx: number,
  cy: number,
  cz: number,
  voxel = SCENE_VOXEL
): [number, number, number] {
  const size = SCENE_CHUNK * voxel
  return [cx * size, cy * size, cz * size]
}

/** Integer cell coordinates of a cell index at `lod`. */
export function idxToXyz(idx: number, lod: SceneLod): [number, number, number] {
  const s = sceneSide(lod)
  return [idx % s, Math.floor(idx / s) % s, Math.floor(idx / (s * s))]
}

/** Cell index of integer cell coordinates at `lod`. */
export function xyzToIdx(x: number, y: number, z: number, lod: SceneLod): number {
  const s = sceneSide(lod)
  return x + s * y + s * s * z
}

/**
 * Decode one binary message, or null when it isn't a well-formed SCN1 chunk:
 * wrong magic, a length that isn't exactly `28 + 7n`, an unknown LOD, a cell
 * index outside the chunk, or a delete that carries cells. The arrays are
 * copies, safe to keep after the buffer is reused.
 */
export function parseSceneChunk(buf: ArrayBuffer): SceneChunk | null {
  if (buf.byteLength < SCENE_HEADER) return null
  const view = new DataView(buf)
  if (view.getUint32(0, true) !== SCENE_MAGIC) return null
  const flags = view.getUint32(8, true)
  const lod = view.getUint8(18)
  const count = view.getUint32(24, true)
  if (lod > SCENE_MAX_LOD) return null
  if (buf.byteLength !== SCENE_HEADER + count * 7) return null
  const deleteChunk = (flags & SCENE_FLAG_DELETE_CHUNK) !== 0
  if (deleteChunk && count > 0) return null
  // `seen` starts at an odd offset when count is odd, so read through a
  // DataView into fresh, aligned arrays.
  const idx = new Uint16Array(count)
  const seen = new Uint16Array(count)
  const seenAt = SCENE_HEADER + count * 5
  const cells = sceneSide(lod as SceneLod) ** 3
  for (let i = 0; i < count; i++) {
    const v = view.getUint16(SCENE_HEADER + i * 2, true)
    if (v >= cells) return null
    idx[i] = v
    seen[i] = view.getUint16(seenAt + i * 2, true)
  }
  const rgb = new Uint8Array(buf.slice(SCENE_HEADER + count * 2, seenAt))
  return {
    epoch: view.getUint32(4, true),
    flags,
    replaceAll: (flags & SCENE_FLAG_REPLACE_ALL) !== 0,
    deleteChunk,
    cx: view.getInt16(12, true),
    cy: view.getInt16(14, true),
    cz: view.getInt16(16, true),
    lod: lod as SceneLod,
    version: view.getUint32(20, true),
    count,
    idx,
    rgb,
    seen,
  }
}

/** Scene-frame centres of a chunk's cells (m), 3 floats per cell. */
export function sceneChunkPositions(chunk: SceneChunk, voxel = SCENE_VOXEL): Float32Array {
  const [ox, oy, oz] = chunkOrigin(chunk.cx, chunk.cy, chunk.cz, voxel)
  const s = sceneSide(chunk.lod)
  const cell = sceneCellSize(chunk.lod, voxel)
  const out = new Float32Array(chunk.count * 3)
  for (let i = 0; i < chunk.count; i++) {
    const v = chunk.idx[i]
    out[i * 3] = ox + ((v % s) + 0.5) * cell
    out[i * 3 + 1] = oy + ((Math.floor(v / s) % s) + 0.5) * cell
    out[i * 3 + 2] = oz + (Math.floor(v / (s * s)) + 0.5) * cell
  }
  return out
}

// ---------------------------------------------------------------- JSON

export type SceneState = "off" | "starting" | "live" | "paused" | "error"
export type SceneFrame = "map" | "base"
export type ScenePoseQuality = "ok" | "lost" | "moving"
export type SceneCameraState = "live" | "paused" | "unavailable"

export interface SceneCameraStatus {
  slot: string
  /** Product name ("ZED X Mini"). */
  name: string
  depth: boolean
  state: SceneCameraState
  /** One short line for the operator, or null. */
  message: string | null
  fps: number
  /** Frames dropped because the camera moved too fast, or arrived too late. */
  skipped: { moving: number; stale: number }
}

/** The server's 1 Hz status message. */
export interface SceneStatus {
  type: "status"
  state: SceneState
  /** One short line for the operator, or null. */
  message: string | null
  /** "map" when posed on the lidar map, else "base". */
  frame: SceneFrame
  epoch: number
  /** The lidar map's epoch, or null without a lidar. */
  mapEpoch: number | null
  voxel: number
  chunk: number
  voxels: number
  memoryMB: number
  pose: { source: string; quality: ScenePoseQuality }
  cameras: SceneCameraStatus[]
  /** Seconds since the scene's session started (the clock chunk `seen` counts
   *  in), or null while the scene is off or from an older host. */
  sessionS: number | null
}

/**
 * A pose as the top three rows of a 4x4 transform, row-major:
 * `[r00, r01, r02, tx, r10, r11, r12, ty, r20, r21, r22, tz]`.
 */
export type ScenePose12 = number[]

export interface SceneCameraPose {
  slot: string
  /** Camera optical frame to scene frame (see `ScenePose12`). */
  m: ScenePose12
  /** Horizontal and vertical field of view (degrees). */
  fov: [number, number]
}

/** The server's 2 Hz camera poses, for drawing frusta. */
export interface SceneCameras {
  type: "cameras"
  items: SceneCameraPose[]
}

export interface PickHitJson {
  point: [number, number, number]
  /** Unit surface normal, pointing back toward the ray's origin. */
  normal: [number, number, number]
}

/** Reply to a `pick` request. */
export interface PickReply {
  type: "pick"
  seq: number
  hit: PickHitJson | null
  /** Scene frame to torso frame (see `ScenePose12`). */
  T_torso_scene: ScenePose12
}

export type SceneServerMessage = SceneStatus | SceneCameras | PickReply

/** Ask for a level of detail, a point budget, and where to send detail first. */
export interface SceneViewMessage {
  type: "view"
  lod: SceneLod
  budget: number
  focus: [number, number, number]
}

/** Cast a ray into the scene (scene frame, metres). */
export interface ScenePickMessage {
  type: "pick"
  seq: number
  origin: [number, number, number]
  dir: [number, number, number]
}

/** Clear the scene. */
export interface SceneResetMessage {
  type: "reset"
}

/** Pause or resume fusion (control panel only). */
export interface ScenePauseMessage {
  type: "pause"
  on: boolean
}

export type SceneClientMessage =
  | SceneViewMessage
  | ScenePickMessage
  | SceneResetMessage
  | ScenePauseMessage

const num = (v: unknown, fallback = 0): number =>
  typeof v === "number" && Number.isFinite(v) ? v : fallback

const str = (v: unknown): string | null => (typeof v === "string" && v ? v : null)

function vec3(v: unknown): [number, number, number] | null {
  if (!Array.isArray(v) || v.length !== 3) return null
  if (!v.every((x) => typeof x === "number" && Number.isFinite(x))) return null
  return [v[0], v[1], v[2]]
}

function pose12(v: unknown): ScenePose12 | null {
  if (!Array.isArray(v) || v.length !== 12) return null
  return v.every((x) => typeof x === "number" && Number.isFinite(x)) ? (v as number[]) : null
}

function oneOf<T extends string>(v: unknown, options: readonly T[], fallback: T): T {
  return options.includes(v as T) ? (v as T) : fallback
}

const SCENE_STATES = ["off", "starting", "live", "paused", "error"] as const
const CAMERA_STATES = ["live", "paused", "unavailable"] as const
const QUALITIES = ["ok", "lost", "moving"] as const

function parseCameraStatus(raw: unknown): SceneCameraStatus | null {
  if (!raw || typeof raw !== "object") return null
  const c = raw as Record<string, unknown>
  if (typeof c.slot !== "string") return null
  const skipped = (c.skipped ?? {}) as Record<string, unknown>
  return {
    slot: c.slot,
    name: typeof c.name === "string" ? c.name : c.slot,
    depth: c.depth !== false,
    state: oneOf(c.state, CAMERA_STATES, "unavailable"),
    message: str(c.message),
    fps: num(c.fps),
    skipped: { moving: num(skipped.moving), stale: num(skipped.stale) },
  }
}

/** A status message, or null when `msg` isn't one. */
export function parseSceneStatus(msg: unknown): SceneStatus | null {
  if (!msg || typeof msg !== "object") return null
  const m = msg as Record<string, unknown>
  if (m.type !== "status") return null
  const pose = (m.pose ?? {}) as Record<string, unknown>
  const cameras = Array.isArray(m.cameras) ? m.cameras : []
  return {
    type: "status",
    state: oneOf(m.state, SCENE_STATES, "off"),
    message: str(m.message),
    frame: m.frame === "map" ? "map" : "base",
    epoch: num(m.epoch),
    mapEpoch: typeof m.mapEpoch === "number" ? m.mapEpoch : null,
    voxel: num(m.voxel, SCENE_VOXEL),
    chunk: num(m.chunk, SCENE_CHUNK),
    voxels: num(m.voxels),
    memoryMB: num(m.memoryMB),
    pose: {
      source: typeof pose.source === "string" ? pose.source : "",
      quality: oneOf(pose.quality, QUALITIES, "ok"),
    },
    cameras: cameras.map(parseCameraStatus).filter((c): c is SceneCameraStatus => c !== null),
    sessionS: typeof m.sessionS === "number" && Number.isFinite(m.sessionS) ? m.sessionS : null,
  }
}

/** A camera-poses message, or null. Items with a malformed pose are dropped. */
export function parseSceneCameras(msg: unknown): SceneCameras | null {
  if (!msg || typeof msg !== "object") return null
  const m = msg as Record<string, unknown>
  if (m.type !== "cameras" || !Array.isArray(m.items)) return null
  const items: SceneCameraPose[] = []
  for (const raw of m.items) {
    if (!raw || typeof raw !== "object") continue
    const it = raw as Record<string, unknown>
    const mat = pose12(it.m)
    const fov = Array.isArray(it.fov) && it.fov.length === 2 ? it.fov : null
    if (typeof it.slot !== "string" || !mat || !fov) continue
    items.push({ slot: it.slot, m: mat, fov: [num(fov[0]), num(fov[1])] })
  }
  return { type: "cameras", items }
}

/** A pick reply, or null. */
export function parsePickReply(msg: unknown): PickReply | null {
  if (!msg || typeof msg !== "object") return null
  const m = msg as Record<string, unknown>
  if (m.type !== "pick" || typeof m.seq !== "number") return null
  const T = pose12(m.T_torso_scene)
  if (!T) return null
  let hit: PickHitJson | null = null
  if (m.hit && typeof m.hit === "object") {
    const h = m.hit as Record<string, unknown>
    const point = vec3(h.point)
    const normal = vec3(h.normal)
    if (!point || !normal) return null
    hit = { point, normal }
  }
  return { type: "pick", seq: m.seq, hit, T_torso_scene: T }
}

/** Any JSON message from the scene socket, or null when unknown or malformed. */
export function parseSceneMessage(msg: unknown): SceneServerMessage | null {
  if (!msg || typeof msg !== "object") return null
  switch ((msg as { type?: unknown }).type) {
    case "status":
      return parseSceneStatus(msg)
    case "cameras":
      return parseSceneCameras(msg)
    case "pick":
      return parsePickReply(msg)
    default:
      return null
  }
}
