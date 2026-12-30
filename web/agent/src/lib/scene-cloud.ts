/**
 * The fused RGB-D scene as point buffers ready for the GPU, built from SCN1
 * chunks (`lib/scene-protocol.ts`). Kept free of three.js so it tests
 * without a renderer: the 3D layer wraps `positions`, `colors`, `seen`,
 * `levels`, `normals` and `gradients` in buffer attributes and uploads only
 * the ranges {@link SceneCloud.takeDirty} reports.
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
 *
 * Each point also gets a surface, fitted from the occupied cells around it
 * (`lib/scene-surface.ts`, in a worker where the browser has one): a normal,
 * a position on the fitted surface rather than at its cell's centre (at most
 * half a cell along the normal), and a color blended with its neighbours'.
 * The renderer draws it as a disc facing the normal (`lib/scene-splat.ts`).
 * With `mesh` on, each fitted chunk also gets triangles between its cells
 * (`lib/scene-mesh.ts`) in `indices`, six per point in a range parallel to
 * the points, and `meshed` marks the points inside a sheet, whose discs
 * the renderer hides.
 * A new chunk shows its raw cells until its fit arrives. A changed chunk
 * keeps showing its last fit until the new one arrives, so live chunks never
 * flash back to raw cells. The fit looks into the neighbouring chunks, so
 * when a chunk arrives or leaves, the chunks next to it are fitted again.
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
import { MAX_GRADIENT, type SurfaceFitter, type SurfaceResult } from "@/lib/scene-surface"
import { surfaceFitter } from "@/lib/scene-surface-worker"
import { MESH_INDICES_PER_CELL, meshCells } from "@/lib/scene-mesh"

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
  /** The cells as received. */
  idx: Uint16Array
  rgb: Uint8Array
  seenAt: Uint16Array
  /** Where its cell grid starts (m), its cell size (m) and cells per side. */
  origin: [number, number, number]
  cell: number
  side: number
  /** The write the fitter was last sent; only a result for it is shown. */
  seq: number
  /** Points in the buffers for it now: `count` once its newest write is shown. */
  shown: number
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

/**
 * The cube of cells a slot covers, in cubes of its level, so the fitter
 * finds the slots next to it. A coarse chunk is cube `(cx, cy, cz)`, a fine
 * octant is cube `2c + o`.
 */
function blockOf(
  cx: number,
  cy: number,
  cz: number,
  lod: SceneChunkLod,
  sub: number
): [number, number, number] {
  if (lod !== SCENE_FINE_LOD) return [cx, cy, cz]
  return [2 * cx + (sub & 1), 2 * cy + ((sub >> 1) & 1), 2 * cz + ((sub >> 2) & 1)]
}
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
  /** Each point's surface normal, 3 bytes scaled by 127 (zero: none, see `lib/scene-surface.ts`). */
  readonly normals: Int8Array
  /**
   * How fast each point's brightness changes across its surface, 3 bytes
   * scaled so 127 is `MAX_GRADIENT` (0-255 per cell), see `lib/scene-surface.ts`.
   */
  readonly gradients: Int8Array
  /**
   * Triangles between fitted points (with `mesh` on, else empty): each
   * slot's points `[start, start + capacity)` own indices
   * `[6 start, 6 (start + capacity))`, unused ones a degenerate triangle.
   */
  readonly indices: Uint32Array
  /** 1 for a point inside a triangle sheet (its disc hides), else 0. */
  readonly meshed: Uint8Array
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
  private readonly fitter: SurfaceFitter
  /** Numbers every write, so a late fit of an older write is dropped. */
  private writes = 0

  constructor(
    capacity = PANEL_POINT_BUDGET,
    now: () => number = () => performance.now(),
    fitter: SurfaceFitter = surfaceFitter(),
    options: { mesh?: boolean } = {}
  ) {
    this.capacity = capacity
    this.positions = new Float32Array(capacity * 3).fill(PARK)
    this.colors = new Uint8Array(capacity * 3)
    this.seen = new Float32Array(capacity)
    this.levels = new Uint8Array(capacity).fill(levelCode(0))
    this.normals = new Int8Array(capacity * 3)
    this.gradients = new Int8Array(capacity * 3)
    this.indices = new Uint32Array(options.mesh ? capacity * MESH_INDICES_PER_CELL : 0)
    this.meshed = new Uint8Array(capacity)
    this.now = now
    this.fitter = fitter
    fitter.onResults = (results) => {
      if (this.showSurfaces(results)) this.changed()
    }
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

  /** Drop everything and stop the background fit (it starts again with the next chunk). */
  dispose() {
    this.clear()
    this.fitter.dispose()
  }

  private reset() {
    this.slots.clear()
    this.fitter.clear()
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
        idx: chunk.idx,
        rgb: chunk.rgb,
        seenAt: chunk.seen,
        origin: [0, 0, 0],
        cell: 0,
        side: 0,
        seq: 0,
        shown: 0,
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
    const fresh = slot.shown === 0
    slot.origin = chunkOrigin(chunk.cx, chunk.cy, chunk.cz, voxel, chunk.lod, chunk.sub)
    slot.side = sceneSide(chunk.lod)
    slot.cell = sceneCellSize(chunk.lod, voxel)
    slot.idx = chunk.idx
    slot.rgb = chunk.rgb
    slot.seenAt = chunk.seen
    slot.seq = ++this.writes
    let newest = 0
    for (let i = 0; i < chunk.count; i++) if (chunk.seen[i] > newest) newest = chunk.seen[i]
    this.count += chunk.count - slot.count
    if (chunk.lod === SCENE_FINE_LOD) this.fineCount += chunk.count - slot.count
    slot.count = chunk.count
    slot.version = chunk.version
    slot.lod = chunk.lod
    if (chunk.lod !== SCENE_FINE_LOD) this.cellSize = slot.cell
    if (newest >= this.latestSeen) {
      this.latestSeen = newest
      this.latestSeenAt = this.now()
    }
    // Show a new chunk's raw cells at once; a changed one keeps its last fit.
    if (fresh) this.showRaw(slot)
    this.fitter.put({
      key: slot.key,
      seq: slot.seq,
      lod: chunk.lod,
      block: blockOf(chunk.cx, chunk.cy, chunk.cz, chunk.lod, chunk.sub),
      side: slot.side,
      idx: chunk.idx,
      rgb: chunk.rgb,
    })
    // A fitter in this thread fits it now (a worker answers later).
    this.showSurfaces(this.fitter.take(Infinity, false))
  }

  /** Write a slot's cells at their centres, with their colors as received and no surface. */
  private showRaw(slot: Slot) {
    const { positions: pos, colors: col, normals, gradients } = this
    const [ox, oy, oz] = slot.origin
    const { cell, side: s, idx, rgb, start, count } = slot
    for (let i = 0; i < count; i++) {
      const v = idx[i]
      const o = (start + i) * 3
      pos[o] = ox + ((v % s) + 0.5) * cell
      pos[o + 1] = oy + ((Math.floor(v / s) % s) + 0.5) * cell
      pos[o + 2] = oz + (Math.floor(v / (s * s)) + 0.5) * cell
      col[o] = rgb[i * 3]
      col[o + 1] = rgb[i * 3 + 1]
      col[o + 2] = rgb[i * 3 + 2]
    }
    normals.fill(0, start * 3, (start + count) * 3)
    gradients.fill(0, start * 3, (start + count) * 3)
    this.clearMesh(slot)
    this.showCommon(slot)
  }

  /** No triangles and no hidden discs for a slot. */
  private clearMesh(slot: Slot) {
    this.meshed.fill(0, slot.start, slot.start + slot.capacity)
    if (!this.indices.length) return
    const k = MESH_INDICES_PER_CELL
    this.indices.fill(slot.start, slot.start * k, (slot.start + slot.capacity) * k)
    this.markDirty(slot.start, slot.start + slot.capacity)
  }

  /** Triangulate a slot's fitted points (see `lib/scene-mesh.ts`). */
  private buildMesh(slot: Slot) {
    if (!this.indices.length) return
    const k = MESH_INDICES_PER_CELL
    const { start, count, capacity } = slot
    const out = this.indices
    const n = meshCells(
      slot.idx,
      count,
      slot.side,
      this.normals,
      start * 3,
      out,
      start * k,
      this.meshed,
      start
    )
    for (let i = start * k; i < start * k + n; i++) out[i] += start
    out.fill(start, start * k + n, (start + capacity) * k)
    this.meshed.fill(0, start + count, start + capacity)
    this.markDirty(start, start + capacity)
  }

  /** Write a slot's seen times and levels, park what it no longer fills, mark it for upload. */
  private showCommon(slot: Slot) {
    const { start, count, seenAt } = slot
    for (let i = 0; i < count; i++) this.seen[start + i] = seenAt[i]
    this.levels.fill(levelCode(slot.lod), start, start + count)
    if (slot.shown > count) this.positions.fill(PARK, (start + count) * 3, (start + slot.shown) * 3)
    this.markDirty(start, start + Math.max(slot.shown, count))
    slot.shown = count
  }

  /**
   * Write fitted surfaces into their slots: positions on the surface,
   * normals, blended colors and brightness gradients. Results for a write
   * that has since been replaced are dropped. Returns whether any showed.
   */
  private showSurfaces(results: SurfaceResult[]): boolean {
    const { positions: pos, colors: col, normals, gradients } = this
    const gs = 127 / MAX_GRADIENT
    let any = false
    for (const r of results) {
      const slot = this.slots.get(r.key)
      if (!slot || slot.seq !== r.seq || slot.count !== r.count) continue
      const [ox, oy, oz] = slot.origin
      const { cell, side: s, idx, start, count } = slot
      const fn = r.normals
      const fg = r.gradients
      const frgb = r.rgb
      for (let i = 0; i < count; i++) {
        const v = idx[i]
        const o = (start + i) * 3
        const nx = fn[i * 4]
        const ny = fn[i * 4 + 1]
        const nz = fn[i * 4 + 2]
        // Onto the fitted surface, along the normal.
        const snap = fn[i * 4 + 3] * cell
        pos[o] = ox + ((v % s) + 0.5) * cell + nx * snap
        pos[o + 1] = oy + ((Math.floor(v / s) % s) + 0.5) * cell + ny * snap
        pos[o + 2] = oz + (Math.floor(v / (s * s)) + 0.5) * cell + nz * snap
        normals[o] = Math.round(nx * 127)
        normals[o + 1] = Math.round(ny * 127)
        normals[o + 2] = Math.round(nz * 127)
        col[o] = frgb[i * 3]
        col[o + 1] = frgb[i * 3 + 1]
        col[o + 2] = frgb[i * 3 + 2]
        gradients[o] = Math.round(fg[i * 3] * gs)
        gradients[o + 1] = Math.round(fg[i * 3 + 1] * gs)
        gradients[o + 2] = Math.round(fg[i * 3 + 2] * gs)
      }
      this.buildMesh(slot)
      this.showCommon(slot)
      any = true
    }
    return any
  }

  /** Chunks this thread still has to fit again because a neighbouring chunk changed. */
  get pendingRefits(): number {
    return this.fitter.pending
  }

  /**
   * Fit again in this thread, for up to about `budgetMs`, the chunks whose
   * neighbours arrived, changed or left since their own fit. Only needed
   * where the fit can't run in a worker. Returns whether any are left.
   */
  settle(budgetMs = 4): boolean {
    if (this.showSurfaces(this.fitter.take(budgetMs, true))) this.changed()
    return this.fitter.pending > 0
  }

  private release(slot: Slot) {
    this.fitter.remove(slot.key)
    this.clearMesh(slot)
    this.positions.fill(PARK, slot.start * 3, (slot.start + slot.shown) * 3)
    this.markDirty(slot.start, slot.start + slot.shown)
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
        this.positions.copyWithin(at * 3, slot.start * 3, (slot.start + slot.shown) * 3)
        this.colors.copyWithin(at * 3, slot.start * 3, (slot.start + slot.shown) * 3)
        this.normals.copyWithin(at * 3, slot.start * 3, (slot.start + slot.shown) * 3)
        this.gradients.copyWithin(at * 3, slot.start * 3, (slot.start + slot.shown) * 3)
        this.seen.copyWithin(at, slot.start, slot.start + slot.shown)
        this.levels.copyWithin(at, slot.start, slot.start + slot.shown)
        this.meshed.copyWithin(at, slot.start, slot.start + slot.capacity)
        if (this.indices.length) {
          const k = MESH_INDICES_PER_CELL
          this.indices.copyWithin(at * k, slot.start * k, (slot.start + slot.capacity) * k)
          const shift = at - slot.start
          for (let i = at * k; i < (at + slot.capacity) * k; i++) this.indices[i] += shift
        }
        slot.start = at
      }
      this.positions.fill(PARK, (at + slot.shown) * 3, (at + slot.capacity) * 3)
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
 * The brightness of the oldest points: dim enough to tell from what the
 * cameras see now, bright enough that the room still reads.
 */
export const AGE_SHADE_FLOOR = 0.8

/**
 * How bright a point of age `age` (s) is drawn: full for what the cameras
 * see now, fading to `floor` for what they saw minutes ago. Mirrors the
 * shaders in `lib/scene-points.ts` and `components/vr/scene-xr.tsx`.
 */
export function ageShade(age: number, floor = AGE_SHADE_FLOOR, fresh = 3, old = 180): number {
  if (!(age > fresh)) return 1
  const t = Math.min(1, (age - fresh) / (old - fresh))
  const smooth = t * t * (3 - 2 * t)
  return 1 - (1 - floor) * smooth
}

/**
 * GLSL: `vec3 ageColor(vec3 rgb, float age, out float shade)`, a color faded
 * for its age as {@link ageShade} does, and a little greyer. Shared by the
 * scene's points (`lib/scene-points.ts`) and the captured views
 * (`lib/view-mesh.ts`).
 */
export const AGE_GLSL = /* glsl */ `
  vec3 ageColor(vec3 rgb, float age, out float shade) {
    float t = clamp((age - 3.0) / 177.0, 0.0, 1.0);
    shade = 1.0 - ${(1 - AGE_SHADE_FLOOR).toFixed(4)} * t * t * (3.0 - 2.0 * t);
    float grey = dot(rgb, vec3(0.299, 0.587, 0.114));
    return mix(vec3(grey), rgb, 0.3 + 0.7 * shade) * shade;
  }
`
