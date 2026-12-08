/**
 * The fused RGB-D scene as point buffers ready for the GPU, built from SCN1
 * chunks (`lib/scene-protocol.ts`). Kept free of three.js so it tests
 * without a renderer: the 3D layer wraps `positions`, `colors`, `seen` and
 * `levels` in buffer attributes and uploads only the ranges {@link SceneCloud.takeDirty}
 * reports.
 *
 * Every chunk owns one contiguous slot in fixed-size buffers, with some
 * headroom so a chunk that grows a little is rewritten in place. A freed
 * slot is parked: its points move far away (the shader drops them) and the
 * slot goes back on a free list. When the holes add up, the buffers are
 * compacted in one pass and uploaded whole. The buffers never grow past
 * `capacity` points: when a new chunk doesn't fit, the chunks farthest from
 * the view's focus are dropped to make room, or the new chunk is, if it is
 * the farthest.
 *
 * With the fine level, a chunk holds a slot for its coarse cells and one per
 * fine octant (LOD -1), following the rules in `lib/scene-protocol.ts`. Each
 * point records its level in `levels`, so one draw call sizes 1, 2 and 4 cm
 * cells correctly.
 */
import {
  SCENE_FINE_LOD,
  SCENE_SUBS,
  SCENE_VOXEL,
  chunkOrigin,
  sceneCellSize,
  sceneSide,
  type SceneChunk,
  type SceneChunkLod,
} from "@/lib/scene-protocol"

/** Where a parked point sits. The shader drops anything beyond {@link PARK_LIMIT}. */
export const PARK = 1e9
export const PARK_LIMIT = 1e8
/** Points the control panel keeps on the GPU at most. */
export const PANEL_POINT_BUDGET = 800_000
// Slots are sized in blocks of this many points, with this much headroom.
const BLOCK = 64
const HEADROOM = 1.25

interface Slot {
  key: string
  cx: number
  cy: number
  cz: number
  lod: SceneChunkLod
  /** The octant of a fine slot, else 0. */
  sub: number
  version: number
  start: number
  capacity: number
  count: number
}

/** What changed since the last upload. */
export interface SceneDirty {
  /** Upload everything up to `used` (after a clear or a compaction). */
  full: boolean
  /** Point ranges `[start, end)` to upload, sorted and merged. */
  ranges: [number, number][]
}

/** The point a ray passes closest to, in the scene frame. */
export interface ScenePointHit {
  index: number
  point: [number, number, number]
  /** Distance along the ray (m). */
  distance: number
}

export const chunkKey = (cx: number, cy: number, cz: number) => `${cx},${cy},${cz}`
/** The slot key of a fine octant. */
export const fineKey = (cx: number, cy: number, cz: number, sub: number) =>
  `${cx},${cy},${cz}/${sub}`

/** A point's level as stored in {@link SceneCloud.levels}: its LOD plus one. */
export const levelCode = (lod: SceneChunkLod) => lod + 1

/** A point's cell size (m) from its level code and the LOD-0 cell size. */
export const levelCellSize = (code: number, voxel = SCENE_VOXEL) => voxel * 2 ** (code - 1)

export class SceneCloud {
  readonly capacity: number
  readonly positions: Float32Array
  /** sRGB, 3 bytes per point. */
  readonly colors: Uint8Array
  /** Seconds since the session started when each point was last observed. */
  readonly seen: Float32Array
  /** Each point's level of detail plus one: 0 for 1 cm cells, 1 for 2 cm, 2 for 4 cm. */
  readonly levels: Uint8Array
  /** Points `[0, used)` may be drawn; parked points among them are dropped. */
  used = 0
  /** Live (not parked) points. */
  count = 0
  /** The scene's epoch; a new one clears everything. */
  epoch = -1
  /** Ticks on every change. */
  version = 0
  /** Points dropped because they didn't fit the budget. */
  dropped = 0
  /** The newest `seen` in the scene, and when (ms) it arrived. */
  latestSeen = 0
  latestSeenAt = 0
  /** Edge length of the coarse cells drawn (m), from the newest coarse chunk's LOD. */
  cellSize = SCENE_VOXEL
  /** LOD-0 cell size (m), from the server's status. */
  voxel = SCENE_VOXEL
  /** Live points at the fine level (LOD -1). */
  fineCount = 0

  private slots = new Map<string, Slot>()
  /** Free ranges below `used`, as `[start, length]`, sorted by start. */
  private free: [number, number][] = []
  private freeTotal = 0
  private dirty: [number, number][] = []
  private full = true
  private focus: [number, number, number] = [0, 0, 0]
  private listeners = new Set<() => void>()
  private readonly now: () => number

  constructor(capacity = PANEL_POINT_BUDGET, now: () => number = () => performance.now()) {
    this.capacity = capacity
    this.positions = new Float32Array(capacity * 3).fill(PARK)
    this.colors = new Uint8Array(capacity * 3)
    this.seen = new Float32Array(capacity)
    this.levels = new Uint8Array(capacity).fill(levelCode(0))
    this.now = now
  }

  get chunkCount(): number {
    return this.slots.size
  }

  /** Where detail matters most (scene frame): eviction drops the farthest chunks first. */
  setFocus(focus: [number, number, number]) {
    this.focus = focus
  }

  /** Called after every change (a cheap callback: schedule a frame, don't draw). */
  subscribe(listener: () => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  /** The server's session clock (`sessionS` in its status), and when (ms) it arrived. */
  private serverSession = 0
  private serverSessionAt = 0

  /** Follow the server's session clock (the status's `sessionS`; null: unknown). */
  syncSession(sessionS: number | null) {
    if (sessionS === null || !Number.isFinite(sessionS)) return
    this.serverSession = sessionS
    this.serverSessionAt = this.now()
  }

  /**
   * Seconds since the session started: the server's clock when it reports
   * one, else the newest `seen` in the scene (which stops when nothing new
   * is fused, so old points would look fresh).
   */
  sessionNow(): number {
    if (this.serverSessionAt)
      return this.serverSession + Math.max(0, this.now() - this.serverSessionAt) / 1000
    if (!this.latestSeenAt) return this.latestSeen
    return this.latestSeen + Math.max(0, this.now() - this.latestSeenAt) / 1000
  }

  /** Drop everything. */
  clear() {
    this.reset()
    this.changed()
  }

  private reset() {
    this.slots.clear()
    this.free = []
    this.freeTotal = 0
    this.positions.fill(PARK, 0, this.used * 3)
    this.used = 0
    this.count = 0
    this.fineCount = 0
    this.dirty = []
    this.full = true
    this.latestSeen = 0
    this.latestSeenAt = 0
    this.serverSession = 0
    this.serverSessionAt = 0
  }

  /**
   * Apply one decoded chunk. Returns false when it changed nothing: an older
   * or repeated version of a chunk already held, or one dropped for the budget.
   * A delete or an empty chunk applies whatever its version (it carries no
   * cells to be stale).
   */
  apply(chunk: SceneChunk, voxel = SCENE_VOXEL): boolean {
    const cleared = chunk.epoch !== this.epoch || chunk.replaceAll
    if (cleared) {
      this.reset()
      this.epoch = chunk.epoch
    }
    if (chunk.replaceAll && chunk.deleteChunk && chunk.count === 0) {
      this.changed()
      return true
    }
    this.voxel = voxel
    const fine = chunk.lod === SCENE_FINE_LOD
    const key = fine
      ? fineKey(chunk.cx, chunk.cy, chunk.cz, chunk.sub)
      : chunkKey(chunk.cx, chunk.cy, chunk.cz)
    const held = this.slots.get(key)
    if (chunk.deleteChunk || chunk.count === 0) {
      let dropped = false
      if (held) {
        this.release(held)
        dropped = true
      }
      // A coarse delete drops the whole chunk, its fine octants included.
      if (!fine && chunk.deleteChunk) {
        for (let s = 0; s < SCENE_SUBS; s++) {
          const octant = this.slots.get(fineKey(chunk.cx, chunk.cy, chunk.cz, s))
          if (octant) {
            this.release(octant)
            dropped = true
          }
        }
      }
      if (dropped || cleared) this.changed()
      return dropped || cleared
    }
    if (held && held.lod === chunk.lod && chunk.version <= held.version) return false
    let slot = held
    if (slot && chunk.count > slot.capacity) {
      this.release(slot)
      slot = undefined
    }
    if (!slot) {
      const capacity = Math.min(this.capacity, Math.ceil((chunk.count * HEADROOM) / BLOCK) * BLOCK)
      const start = this.allocate(capacity, chunk)
      if (start < 0) {
        this.dropped += chunk.count
        if (cleared) this.changed()
        return cleared
      }
      slot = {
        key,
        cx: chunk.cx,
        cy: chunk.cy,
        cz: chunk.cz,
        lod: chunk.lod,
        sub: chunk.sub,
        version: 0,
        start,
        capacity,
        count: 0,
      }
      this.slots.set(key, slot)
      // The GPU copy of a reused range may still hold old points: upload
      // the whole slot, headroom included.
      this.markDirty(start, start + capacity)
    }
    this.write(slot, chunk, voxel)
    this.changed()
    return true
  }

  /** The ranges to upload since the last call, and resets them. */
  takeDirty(): SceneDirty {
    const full = this.full
    const ranges = full ? [] : mergeRanges(this.dirty)
    this.full = false
    this.dirty = []
    return { full, ranges }
  }

  /**
   * The point nearest the ray's origin among those within `radius` of the
   * ray (plus `spread` per metre along it, for the pixel a click covers).
   */
  pick(
    origin: readonly number[],
    dir: readonly number[],
    radius = this.cellSize * 1.5,
    spread = 0.004
  ): ScenePointHit | null {
    const len = Math.hypot(dir[0], dir[1], dir[2])
    if (!(len > 0)) return null
    const dx = dir[0] / len
    const dy = dir[1] / len
    const dz = dir[2] / len
    const p = this.positions
    let best = -1
    let bestT = Infinity
    for (let i = 0; i < this.used; i++) {
      const x = p[i * 3]
      if (x > PARK_LIMIT) continue
      const vx = x - origin[0]
      const vy = p[i * 3 + 1] - origin[1]
      const vz = p[i * 3 + 2] - origin[2]
      const t = vx * dx + vy * dy + vz * dz
      if (t <= 0 || t >= bestT) continue
      const r = radius + spread * t
      const d2 = vx * vx + vy * vy + vz * vz - t * t
      if (d2 <= r * r) {
        best = i
        bestT = t
      }
    }
    if (best < 0) return null
    return {
      index: best,
      point: [p[best * 3], p[best * 3 + 1], p[best * 3 + 2]],
      distance: bestT,
    }
  }

  /** Live points within `radius` of `center`, 3 floats each (for a normal estimate). */
  neighbours(center: readonly number[], radius: number, limit = 400): Float32Array {
    const out: number[] = []
    const r2 = radius * radius
    const p = this.positions
    for (let i = 0; i < this.used && out.length < limit * 3; i++) {
      const x = p[i * 3]
      if (x > PARK_LIMIT) continue
      const dx = x - center[0]
      const dy = p[i * 3 + 1] - center[1]
      const dz = p[i * 3 + 2] - center[2]
      if (dx * dx + dy * dy + dz * dz <= r2) out.push(x, p[i * 3 + 1], p[i * 3 + 2])
    }
    return Float32Array.from(out)
  }

  private changed() {
    this.version += 1
    for (const listener of this.listeners) listener()
  }

  private markDirty(start: number, end: number) {
    if (this.full || end <= start) return
    this.dirty.push([start, end])
    // Many small ranges cost more to upload than one big one.
    if (this.dirty.length > 256) this.full = true
  }

  private write(slot: Slot, chunk: SceneChunk, voxel: number) {
    const [ox, oy, oz] = chunkOrigin(chunk.cx, chunk.cy, chunk.cz, voxel, chunk.lod, chunk.sub)
    const s = sceneSide(chunk.lod)
    const cell = sceneCellSize(chunk.lod, voxel)
    const { positions: pos, colors: col, seen } = this
    this.levels.fill(levelCode(chunk.lod), slot.start, slot.start + chunk.count)
    let newest = 0
    for (let i = 0; i < chunk.count; i++) {
      const v = chunk.idx[i]
      const o = (slot.start + i) * 3
      pos[o] = ox + ((v % s) + 0.5) * cell
      pos[o + 1] = oy + ((Math.floor(v / s) % s) + 0.5) * cell
      pos[o + 2] = oz + (Math.floor(v / (s * s)) + 0.5) * cell
      col[o] = chunk.rgb[i * 3]
      col[o + 1] = chunk.rgb[i * 3 + 1]
      col[o + 2] = chunk.rgb[i * 3 + 2]
      const t = chunk.seen[i]
      seen[slot.start + i] = t
      if (t > newest) newest = t
    }
    // Park what the chunk no longer fills.
    if (slot.count > chunk.count)
      pos.fill(PARK, (slot.start + chunk.count) * 3, (slot.start + slot.count) * 3)
    this.markDirty(slot.start, slot.start + Math.max(slot.count, chunk.count))
    this.count += chunk.count - slot.count
    if (chunk.lod === SCENE_FINE_LOD) this.fineCount += chunk.count - slot.count
    slot.count = chunk.count
    slot.version = chunk.version
    slot.lod = chunk.lod
    if (chunk.lod !== SCENE_FINE_LOD) this.cellSize = cell
    if (newest >= this.latestSeen) {
      this.latestSeen = newest
      this.latestSeenAt = this.now()
    }
  }

  private release(slot: Slot) {
    this.positions.fill(PARK, slot.start * 3, (slot.start + slot.count) * 3)
    this.markDirty(slot.start, slot.start + slot.count)
    this.count -= slot.count
    if (slot.lod === SCENE_FINE_LOD) this.fineCount -= slot.count
    this.slots.delete(slot.key)
    if (slot.start + slot.capacity === this.used) {
      this.used = slot.start
      // Fold free ranges that now end at the top back into it.
      for (
        let last = this.free.at(-1);
        last && last[0] + last[1] === this.used;
        last = this.free.at(-1)
      ) {
        this.used = last[0]
        this.freeTotal -= last[1]
        this.free.pop()
      }
      return
    }
    this.addFree(slot.start, slot.capacity)
  }

  private addFree(start: number, length: number) {
    const free = this.free
    let i = 0
    while (i < free.length && free[i][0] < start) i++
    free.splice(i, 0, [start, length])
    this.freeTotal += length
    // Merge with the neighbours.
    if (i + 1 < free.length && free[i][0] + free[i][1] === free[i + 1][0]) {
      free[i][1] += free[i + 1][1]
      free.splice(i + 1, 1)
    }
    if (i > 0 && free[i - 1][0] + free[i - 1][1] === free[i][0]) {
      free[i - 1][1] += free[i][1]
      free.splice(i, 1)
    }
  }

  /** A start for `capacity` points, or -1 when even eviction can't make room. */
  private allocate(capacity: number, incoming: SceneChunk): number {
    for (;;) {
      const free = this.free
      for (let i = 0; i < free.length; i++) {
        const [start, length] = free[i]
        if (length < capacity) continue
        if (length === capacity) free.splice(i, 1)
        else free[i] = [start + capacity, length - capacity]
        this.freeTotal -= capacity
        return start
      }
      if (this.used + capacity <= this.capacity) {
        const start = this.used
        this.used += capacity
        return start
      }
      if (this.capacity - this.used + this.freeTotal >= capacity) {
        this.compact()
        continue
      }
      // Make room by dropping the chunk farthest from the focus, unless the
      // incoming one is farther still.
      const far = this.farthest()
      if (!far || this.distance(far) <= this.distance(incoming)) return -1
      this.dropped += far.count
      this.release(far)
    }
  }

  private distance(c: { cx: number; cy: number; cz: number }): number {
    // The centre of the whole chunk, so a chunk's coarse cells and its
    // octants go together.
    const [x, y, z] = chunkOrigin(c.cx, c.cy, c.cz, this.voxel)
    const half = (sceneSide(0) * this.voxel) / 2
    return Math.hypot(x + half - this.focus[0], y + half - this.focus[1], z + half - this.focus[2])
  }

  private farthest(): Slot | null {
    let worst: Slot | null = null
    let worstD = -1
    for (const slot of this.slots.values()) {
      const d = this.distance(slot)
      if (d > worstD) {
        worst = slot
        worstD = d
      }
    }
    return worst
  }

  /** Close every hole: slide the slots down in order and upload everything. */
  private compact() {
    const slots = [...this.slots.values()].sort((a, b) => a.start - b.start)
    let at = 0
    for (const slot of slots) {
      if (slot.start !== at) {
        this.positions.copyWithin(at * 3, slot.start * 3, (slot.start + slot.count) * 3)
        this.colors.copyWithin(at * 3, slot.start * 3, (slot.start + slot.count) * 3)
        this.seen.copyWithin(at, slot.start, slot.start + slot.count)
        this.levels.copyWithin(at, slot.start, slot.start + slot.count)
        slot.start = at
      }
      this.positions.fill(PARK, (at + slot.count) * 3, (at + slot.capacity) * 3)
      at += slot.capacity
    }
    this.positions.fill(PARK, at * 3, this.used * 3)
    this.used = at
    this.free = []
    this.freeTotal = 0
    this.full = true
    this.dirty = []
  }
}

/** Sort and merge `[start, end)` ranges that touch or overlap. */
export function mergeRanges(ranges: [number, number][]): [number, number][] {
  const sorted = ranges.filter(([a, b]) => b > a).sort((a, b) => a[0] - b[0])
  const out: [number, number][] = []
  for (const [a, b] of sorted) {
    const last = out.at(-1)
    if (last && a <= last[1]) last[1] = Math.max(last[1], b)
    else out.push([a, b])
  }
  return out
}

/** Which part of the scene's history to show. */
export type SceneAge = "live" | "minute" | "all"

/** The oldest a point may be (s) to show at each {@link SceneAge}. */
export const SCENE_AGE_LIMIT: Record<SceneAge, number> = {
  live: 5,
  minute: 60,
  all: Infinity,
}

/**
 * How bright a point of age `age` (s) is drawn: full for what the cameras
 * see now, fading to `floor` for what they saw minutes ago. Mirrors the
 * shader in `scene-layer.tsx`.
 */
export function ageShade(age: number, floor = 0.35, fresh = 3, old = 180): number {
  if (!(age > fresh)) return 1
  const t = Math.min(1, (age - fresh) / (old - fresh))
  const smooth = t * t * (3 - 2 * t)
  return 1 - (1 - floor) * smooth
}
