/**
 * Surfaces for the fused scene's cells, fitted on the client from which
 * cells are occupied (the server sends positions and colors only).
 *
 * For each cell of a chunk, one pass over the occupied cells around it (a
 * Gaussian of one cell over the cells within `sqrt(5)` cells, the cell
 * itself included) gives:
 *
 * - a normal: the direction the neighbourhood spreads least in, the smallest
 *   eigenvector of its weighted covariance;
 * - how far the cell's centre sits off that fitted plane, so the renderer
 *   can draw the cell on the surface instead of on the voxel staircase;
 * - a smoothed color: the weighted mean of the neighbours' colors, each also
 *   weighted by how close its color is (a bilateral filter), so a surface's
 *   cells blend into each other while the edge between two objects stays sharp;
 * - a brightness gradient along the surface, a least-squares fit over the
 *   same weights, so the renderer can shade across each splat and the splats
 *   of one surface run into each other without visible rims.
 *
 * A cell whose neighbourhood isn't a surface (too few neighbours, a line, or
 * a blob with no flat direction) gets no normal (0, 0, 0) and no gradient,
 * and is drawn as a round splat facing the viewer.
 *
 * The fit looks across chunk faces at the neighbouring chunks' cells near
 * the shared face ({@link SurfaceCells}), so a surface keeps its normal and
 * color where it crosses into the next chunk. A {@link SurfaceModel} holds
 * every chunk's cells and refits a chunk's neighbours when it changes.
 * `lib/scene-cloud.ts` feeds one, in a worker where it can
 * (`lib/scene-surface-worker.ts`), and `lib/scene-splat.ts` draws the
 * result. Kept free of three.js so it tests on its own.
 */

/** Cells within this squared distance (in cells) take part in a fit. */
const REACH2 = 5
/** ...so at most this many cells along an axis. */
export const FIT_REACH = 2
/** Gaussian weight of a neighbour: `exp(-d² / (2 σ²))`, σ in cells. */
const SIGMA = 1
/** Fewest occupied cells (the cell included) for a fit. */
const MIN_CELLS = 4
/**
 * A neighbourhood is a surface when its flattest spread is at most this
 * share of the middle one (eigenvalues λ3 ≤ k λ2). Fused surfaces are a few
 * cells thick where depth is noisy, so this is loose.
 */
const FLATNESS = 0.8
/** ...and its middle spread is at least this (cells²), so it isn't a line. */
const MIN_SPREAD = 0.12
/** A cell's centre moves onto the fitted plane by at most this (cells). */
export const MAX_SNAP = 0.5
/** Color difference (0-255 per channel, RMS) at which a neighbour's weight falls to 61 %. */
export const COLOR_SIGMA = 30
/** The steepest brightness gradient kept (0-255 per cell). */
export const MAX_GRADIENT = 48
/** Regularises the gradient fit where the cells spread little (cells²). */
const GRADIENT_EPS = 0.05

/** A chunk's cells as a neighbour's fit reads them. */
export interface SurfaceCells {
  idx: Uint16Array
  rgb: Uint8Array
  /** Which of them (indices into `idx`) are within reach of a face, from {@link borderCells}. */
  border: Uint32Array
}

/**
 * The chunk at offset `(dx, dy, dz)` from the one being fitted, each -1, 0
 * or 1. Undefined: no such chunk (or not at this level).
 */
export type Neighbours = (dx: number, dy: number, dz: number) => SurfaceCells | undefined

/** What one fit gives per cell. */
export interface SurfaceFit {
  /** 4 floats per cell: unit normal (zeros: none), then the offset (cells) along it onto the plane. */
  normals: Float32Array
  /** Smoothed sRGB, 3 bytes per cell. */
  rgb: Uint8Array
  /**
   * 3 floats per cell: how fast the brightness changes across the surface
   * (0-255 per cell, along the surface, zeros where there is no normal).
   */
  gradients: Float32Array
}

/** Room for `count` cells of fit results. */
export function surfaceFit(count: number): SurfaceFit {
  return {
    normals: new Float32Array(count * 4),
    rgb: new Uint8Array(count * 3),
    gradients: new Float32Array(count * 3),
  }
}

/**
 * A neighbour's color weight by its squared color difference (summed over
 * the channels) shifted right by {@link COLOR_SHIFT}: a Gaussian in the RMS
 * difference, falling to 61 % at {@link COLOR_SIGMA}.
 */
const COLOR_SHIFT = 6
const COLOR_WEIGHT = Float32Array.from({ length: ((3 * 255 * 255) >> COLOR_SHIFT) + 1 }, (_, i) =>
  Math.exp(-((i + 0.5) * (1 << COLOR_SHIFT)) / (2 * 3 * COLOR_SIGMA * COLOR_SIGMA))
)

interface Stencil {
  offsets: Int32Array
  dx: Float32Array
  dy: Float32Array
  dz: Float32Array
  w: Float32Array
}

interface Scratch {
  /** Padded grid: 0 empty, i + 1 this chunk's cell i, -(m + 1) neighbour cell m. */
  grid: Int32Array
  /** Grid cells set from neighbour chunks, to clear afterwards. */
  marks: Int32Array
  /** Neighbour cells' colors. */
  marginRgb: Uint8Array
  stencil: Stencil
}

const scratch = new Map<number, Scratch>()

function scratchFor(side: number): Scratch {
  let s = scratch.get(side)
  if (s) return s
  const p = side + 2 * FIT_REACH
  const offsets: number[] = []
  const dx: number[] = []
  const dy: number[] = []
  const dz: number[] = []
  const w: number[] = []
  for (let z = -FIT_REACH; z <= FIT_REACH; z++)
    for (let y = -FIT_REACH; y <= FIT_REACH; y++)
      for (let x = -FIT_REACH; x <= FIT_REACH; x++) {
        const d2 = x * x + y * y + z * z
        if (d2 > REACH2) continue
        offsets.push(x + p * y + p * p * z)
        dx.push(x)
        dy.push(y)
        dz.push(z)
        w.push(Math.exp(-d2 / (2 * SIGMA * SIGMA)))
      }
  s = {
    grid: new Int32Array(p * p * p),
    marks: new Int32Array(p * p * p - side * side * side),
    marginRgb: new Uint8Array((p * p * p - side * side * side) * 3),
    stencil: {
      offsets: Int32Array.from(offsets),
      dx: Float32Array.from(dx),
      dy: Float32Array.from(dy),
      dz: Float32Array.from(dz),
      w: Float32Array.from(w),
    },
  }
  scratch.set(side, s)
  return s
}

/** A chunk's occupied cells as a bit set over cell indices (`side³` bits). */
export function occupancyBits(idx: Uint16Array, side: number, count = idx.length): Uint32Array {
  const bits = new Uint32Array(Math.ceil((side * side * side) / 32))
  for (let i = 0; i < count; i++) bits[idx[i] >>> 5] |= 1 << (idx[i] & 31)
  return bits
}

/** Which cells (indices into `idx`) are within reach of one of the chunk's faces. */
export function borderCells(idx: Uint16Array, side: number, count = idx.length): Uint32Array {
  const out: number[] = []
  const hi = side - FIT_REACH
  for (let i = 0; i < count; i++) {
    const v = idx[i]
    const x = v % side
    const y = Math.floor(v / side) % side
    const z = Math.floor(v / (side * side))
    if (x < FIT_REACH || y < FIT_REACH || z < FIT_REACH || x >= hi || y >= hi || z >= hi)
      out.push(i)
  }
  return Uint32Array.from(out)
}

/**
 * Fit every cell of one chunk. `idx` holds cell indices `x + side*y +
 * side²*z` (no repeats) and `rgb` their colors. `neighbours` gives the
 * chunks around it at the same level (see {@link Neighbours}).
 */
export function fitSurfaces(
  idx: Uint16Array,
  rgb: Uint8Array,
  side: number,
  count = idx.length,
  neighbours?: Neighbours,
  out: SurfaceFit = surfaceFit(count)
): SurfaceFit {
  const { grid, marks, marginRgb, stencil } = scratchFor(side)
  const p = side + 2 * FIT_REACH
  const pp = p * p
  const s2 = side * side
  const pad = FIT_REACH * (1 + p + pp)
  const at = (v: number) =>
    pad + (v % side) + p * (Math.floor(v / side) % side) + pp * Math.floor(v / s2)
  for (let i = 0; i < count; i++) grid[at(idx[i])] = i + 1
  // Neighbouring chunks' cells within reach of this chunk's faces.
  let marked = 0
  if (neighbours)
    for (let dz = -1; dz <= 1; dz++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy && !dz) continue
          const next = neighbours(dx, dy, dz)
          if (!next) continue
          // Its cells, shifted into this chunk's padded grid; keep those inside.
          const ox = FIT_REACH + dx * side
          const oy = FIT_REACH + dy * side
          const oz = FIT_REACH + dz * side
          const { idx: nIdx, rgb: nRgb, border } = next
          for (let b = 0; b < border.length; b++) {
            const j = border[b]
            const v = nIdx[j]
            const x = (v % side) + ox
            const y = (Math.floor(v / side) % side) + oy
            const z = Math.floor(v / s2) + oz
            if (x < 0 || y < 0 || z < 0 || x >= p || y >= p || z >= p) continue
            const g = x + p * y + pp * z
            grid[g] = -(marked + 1)
            marginRgb[marked * 3] = nRgb[j * 3]
            marginRgb[marked * 3 + 1] = nRgb[j * 3 + 1]
            marginRgb[marked * 3 + 2] = nRgb[j * 3 + 2]
            marks[marked++] = g
          }
        }
  const { offsets, dx, dy, dz, w } = stencil
  const taps = offsets.length
  const normals = out.normals
  const outRgb = out.rgb
  const grads = out.gradients
  for (let i = 0; i < count; i++) {
    const c = at(idx[i])
    const r0 = rgb[i * 3]
    const g0 = rgb[i * 3 + 1]
    const b0 = rgb[i * 3 + 2]
    // Sums over the neighbours, each weighted by distance and color
    // likeness: weight, colors, position moments, brightness moments.
    let n = 0
    let sw = 0
    let sr = 0
    let sg = 0
    let sb = 0
    let sx = 0
    let sy = 0
    let sz = 0
    let sxx = 0
    let sxy = 0
    let sxz = 0
    let syy = 0
    let syz = 0
    let szz = 0
    let sl = 0
    let sxl = 0
    let syl = 0
    let szl = 0
    for (let t = 0; t < taps; t++) {
      const v = grid[c + offsets[t]]
      if (!v) continue
      const src = v > 0 ? rgb : marginRgb
      const j = v > 0 ? (v - 1) * 3 : (-v - 1) * 3
      const r = src[j]
      const g = src[j + 1]
      const b = src[j + 2]
      const d2 = (r - r0) * (r - r0) + (g - g0) * (g - g0) + (b - b0) * (b - b0)
      const wt = w[t] * COLOR_WEIGHT[d2 >> COLOR_SHIFT]
      const x = dx[t]
      const y = dy[t]
      const z = dz[t]
      const l = 0.299 * r + 0.587 * g + 0.114 * b
      n++
      sw += wt
      sr += wt * r
      sg += wt * g
      sb += wt * b
      const wx = wt * x
      const wy = wt * y
      const wz = wt * z
      sx += wx
      sy += wy
      sz += wz
      sxx += wx * x
      sxy += wx * y
      sxz += wx * z
      syy += wy * y
      syz += wy * z
      szz += wz * z
      sl += wt * l
      sxl += wx * l
      syl += wy * l
      szl += wz * l
    }
    const o = i * 4
    const og = i * 3
    const mx = sx / sw
    const my = sy / sw
    const mz = sz / sw
    const cxx = sxx / sw - mx * mx
    const cxy = sxy / sw - mx * my
    const cxz = sxz / sw - mx * mz
    const cyy = syy / sw - my * my
    const cyz = syz / sw - my * mz
    const czz = szz / sw - mz * mz
    let shift = 0
    if (n >= MIN_CELLS && planeNormal(cxx, cxy, cxz, cyy, cyz, czz, normals, o)) {
      const nx = normals[o]
      const ny = normals[o + 1]
      const nz = normals[o + 2]
      normals[o + 3] = Math.max(-MAX_SNAP, Math.min(MAX_SNAP, mx * nx + my * ny + mz * nz))
      // Brightness against position (least squares), kept along the surface.
      const lm = sl / sw
      const sloped = brightnessGradient(
        cxx,
        cxy,
        cxz,
        cyy,
        cyz,
        czz,
        sxl / sw - mx * lm,
        syl / sw - my * lm,
        szl / sw - mz * lm,
        nx,
        ny,
        nz,
        grads,
        og
      )
      // The mean color belongs at the cells' centroid: move it to this cell.
      if (sloped) shift = -(grads[og] * mx + grads[og + 1] * my + grads[og + 2] * mz)
    } else {
      normals[o] = normals[o + 1] = normals[o + 2] = normals[o + 3] = 0
      grads[og] = grads[og + 1] = grads[og + 2] = 0
    }
    outRgb[og] = clampByte(sr / sw + shift)
    outRgb[og + 1] = clampByte(sg / sw + shift)
    outRgb[og + 2] = clampByte(sb / sw + shift)
  }
  for (let i = 0; i < count; i++) grid[at(idx[i])] = 0
  for (let i = 0; i < marked; i++) grid[marks[i]] = 0
  return out
}

const clampByte = (v: number) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v))

/**
 * The brightness gradient `g` solving `(C + εI) g = b` for the covariance
 * `C = [[a, b, c], [b, d, e], [c, e, f]]` of the cells' positions and their
 * covariance `b = (bx, by, bz)` with brightness, with its part along the
 * normal `n` removed and its length capped at {@link MAX_GRADIENT}. Writes
 * it to `out[o..o+2]`; returns whether it is non-zero.
 */
export function brightnessGradient(
  a: number,
  b: number,
  c: number,
  d: number,
  e: number,
  f: number,
  bx: number,
  by: number,
  bz: number,
  nx: number,
  ny: number,
  nz: number,
  out: Float32Array | number[],
  o = 0
): boolean {
  a += GRADIENT_EPS
  d += GRADIENT_EPS
  f += GRADIENT_EPS
  // Inverse of a symmetric 3x3 by cofactors.
  const A = d * f - e * e
  const B = c * e - b * f
  const C = b * e - c * d
  const det = a * A + b * B + c * C
  if (!(Math.abs(det) > 1e-12)) {
    out[o] = out[o + 1] = out[o + 2] = 0
    return false
  }
  const D = a * f - c * c
  const E = b * c - a * e
  const F = a * d - b * b
  let gx = (A * bx + B * by + C * bz) / det
  let gy = (B * bx + D * by + E * bz) / det
  let gz = (C * bx + E * by + F * bz) / det
  const along = gx * nx + gy * ny + gz * nz
  gx -= along * nx
  gy -= along * ny
  gz -= along * nz
  const len = Math.hypot(gx, gy, gz)
  if (len > MAX_GRADIENT) {
    const s = MAX_GRADIENT / len
    gx *= s
    gy *= s
    gz *= s
  }
  out[o] = gx
  out[o + 1] = gy
  out[o + 2] = gz
  return len > 0
}

/**
 * The smallest eigenvector of the symmetric 3x3 covariance
 * `[[a, b, c], [b, d, e], [c, e, f]]` into `out[o..o+2]`, when the spread
 * is a surface (see {@link FLATNESS}, {@link MIN_SPREAD}). Returns whether it is.
 */
export function planeNormal(
  a: number,
  b: number,
  c: number,
  d: number,
  e: number,
  f: number,
  out: Float32Array | number[],
  o = 0
): boolean {
  // Eigenvalues in closed form (symmetric 3x3).
  const p1 = b * b + c * c + e * e
  const q = (a + d + f) / 3
  const p2 = (a - q) ** 2 + (d - q) ** 2 + (f - q) ** 2 + 2 * p1
  if (!(p2 > 1e-12)) return false
  const pp = Math.sqrt(p2 / 6)
  const ba = (a - q) / pp
  const bd = (d - q) / pp
  const bf = (f - q) / pp
  const bb = b / pp
  const bc = c / pp
  const be = e / pp
  const det = ba * (bd * bf - be * be) - bb * (bb * bf - be * bc) + bc * (bb * be - bd * bc)
  const r = Math.max(-1, Math.min(1, det / 2))
  const phi = Math.acos(r) / 3
  const l1 = q + 2 * pp * Math.cos(phi)
  const l3 = q + 2 * pp * Math.cos(phi + (2 * Math.PI) / 3)
  const l2 = 3 * q - l1 - l3
  if (l2 < MIN_SPREAD || l3 > FLATNESS * l2) return false
  // The eigenvector of l3: the largest cross product of two rows of A - l3 I.
  const r0x = a - l3
  const r1y = d - l3
  const r2z = f - l3
  // Rows: (r0x, b, c), (b, r1y, e), (c, e, r2z).
  const c01x = b * e - c * r1y
  const c01y = c * b - r0x * e
  const c01z = r0x * r1y - b * b
  const c02x = b * r2z - c * e
  const c02y = c * c - r0x * r2z
  const c02z = r0x * e - b * c
  const c12x = r1y * r2z - e * e
  const c12y = e * c - b * r2z
  const c12z = b * e - r1y * c
  const n01 = c01x * c01x + c01y * c01y + c01z * c01z
  const n02 = c02x * c02x + c02y * c02y + c02z * c02z
  const n12 = c12x * c12x + c12y * c12y + c12z * c12z
  let x = c01x
  let y = c01y
  let z = c01z
  let n2 = n01
  if (n02 > n2) {
    x = c02x
    y = c02y
    z = c02z
    n2 = n02
  }
  if (n12 > n2) {
    x = c12x
    y = c12y
    z = c12z
    n2 = n12
  }
  if (!(n2 > 1e-20)) return false
  const inv = 1 / Math.sqrt(n2)
  out[o] = x * inv
  out[o + 1] = y * inv
  out[o + 2] = z * inv
  return true
}

/**
 * Whether two occupancy bit sets of a cube with `side` cells per side differ
 * within reach of its neighbour at offset `(dx, dy, dz)`.
 */
export function borderDiffers(
  a: Uint32Array,
  b: Uint32Array,
  side: number,
  dx: number,
  dy: number,
  dz: number
): boolean {
  const range = (d: number): [number, number] =>
    d < 0 ? [0, FIT_REACH] : d > 0 ? [side - FIT_REACH, side] : [0, side]
  const [x0, x1] = range(dx)
  const [y0, y1] = range(dy)
  const [z0, z1] = range(dz)
  for (let z = z0; z < z1; z++)
    for (let y = y0; y < y1; y++)
      for (let x = x0; x < x1; x++) {
        const v = x + side * y + side * side * z
        if ((a[v >>> 5] ^ b[v >>> 5]) & (1 << (v & 31))) return true
      }
  return false
}

// ---------------------------------------------------------------- the model

/** One chunk's cells to fit, as the cloud holds them under `key`. */
export interface SurfaceJob {
  key: string
  /** The cloud's write number for this chunk: a result answers the write it was fitted from. */
  seq: number
  /** Its level (LOD) and its cube of cells at that level, so neighbours meet. */
  lod: number
  block: [number, number, number]
  side: number
  idx: Uint16Array
  rgb: Uint8Array
}

/** A chunk's fitted surfaces (see {@link SurfaceFit}). */
export interface SurfaceResult extends SurfaceFit {
  key: string
  seq: number
  count: number
}

/**
 * Fits chunks' surfaces as they arrive and fits their neighbours again
 * when they change. The cloud talks to one through this interface, either
 * here ({@link SurfaceModel}) or in a worker (`lib/scene-surface-worker.ts`).
 */
export interface SurfaceFitter {
  /** A chunk's cells, replacing what it held under the same key. */
  put(job: SurfaceJob): void
  remove(key: string): void
  clear(): void
  /**
   * Fit in this thread for up to about `budgetMs` and return the results:
   * new chunks first, then (with `refits`) chunks whose neighbours changed.
   * A worker returns nothing here.
   */
  take(budgetMs: number, refits: boolean): SurfaceResult[]
  /** Chunks waiting to be fitted again in this thread. */
  readonly pending: number
  /** Set by the cloud: receives results that arrive on their own (a worker). */
  onResults: ((results: SurfaceResult[]) => void) | null
  /** Stop any background work (a later `put` starts it again). */
  dispose(): void
}

interface Entry extends SurfaceCells {
  key: string
  seq: number
  lod: number
  block: [number, number, number]
  bkey: string
  side: number
  bits: Uint32Array
}

const blockKey = (lod: number, x: number, y: number, z: number) => `${lod}|${x},${y},${z}`

/** The surface fitter's state: every chunk's cells and which need a fit. */
export class SurfaceModel implements SurfaceFitter {
  onResults: ((results: SurfaceResult[]) => void) | null = null
  private entries = new Map<string, Entry>()
  private blocks = new Map<string, Entry>()
  /**
   * New or changed chunks by key, oldest first. A chunk that changes again
   * before its fit keeps its place, so a busy chunk can't be pushed back forever.
   */
  private due = new Map<string, Entry>()
  /** Chunks whose neighbours changed since their fit, by key. */
  private stale = new Map<string, Entry>()
  private readonly now: () => number

  constructor(now: () => number = () => performance.now()) {
    this.now = now
  }

  get pending(): number {
    return this.due.size + this.stale.size
  }

  put(job: SurfaceJob) {
    const held = this.entries.get(job.key)
    const bkey = blockKey(job.lod, job.block[0], job.block[1], job.block[2])
    let before: Uint32Array | null = null
    const wasDue = held !== undefined && this.due.has(job.key)
    if (held) {
      if (held.bkey === bkey) before = held.bits
      this.drop(held, wasDue)
    }
    const entry: Entry = {
      ...job,
      bkey,
      bits: occupancyBits(job.idx, job.side),
      border: borderCells(job.idx, job.side),
    }
    this.entries.set(job.key, entry)
    this.blocks.set(bkey, entry)
    this.due.set(job.key, entry)
    this.touch(entry, before)
  }

  remove(key: string) {
    const held = this.entries.get(key)
    if (!held) return
    this.drop(held)
    this.touch(held, null)
  }

  clear() {
    this.entries.clear()
    this.blocks.clear()
    this.due.clear()
    this.stale.clear()
  }

  dispose() {
    this.clear()
  }

  take(budgetMs: number, refits: boolean): SurfaceResult[] {
    const out: SurfaceResult[] = []
    const start = this.now()
    for (const queue of refits ? [this.due, this.stale] : [this.due]) {
      for (const [key, entry] of queue) {
        queue.delete(key)
        out.push(this.fit(entry))
        if (this.now() - start >= budgetMs) return out
      }
    }
    return out
  }

  private fit(e: Entry): SurfaceResult {
    const [bx, by, bz] = e.block
    const fit = fitSurfaces(e.idx, e.rgb, e.side, e.idx.length, (dx, dy, dz) =>
      this.blocks.get(blockKey(e.lod, bx + dx, by + dy, bz + dz))
    )
    return { key: e.key, seq: e.seq, count: e.idx.length, ...fit }
  }

  /** Forget a chunk (`keepPlace`: it is replaced at once, so leave its place in the queue). */
  private drop(entry: Entry, keepPlace = false) {
    this.entries.delete(entry.key)
    if (this.blocks.get(entry.bkey) === entry) this.blocks.delete(entry.bkey)
    if (!keepPlace) this.due.delete(entry.key)
    this.stale.delete(entry.key)
  }

  /**
   * Mark for a refit the chunks next to `entry` whose fit could see cells
   * that changed (`before` null: all of them, a new or removed chunk).
   */
  private touch(entry: Entry, before: Uint32Array | null) {
    const [bx, by, bz] = entry.block
    for (let dz = -1; dz <= 1; dz++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy && !dz) continue
          const next = this.blocks.get(blockKey(entry.lod, bx + dx, by + dy, bz + dz))
          if (!next || this.due.has(next.key)) continue
          if (before && !borderDiffers(before, entry.bits, entry.side, dx, dy, dz)) continue
          this.stale.set(next.key, next)
        }
  }
}
