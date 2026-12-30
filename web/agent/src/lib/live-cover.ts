/**
 * Where live data is: a coarse 3D grid of cells around the robot, filled
 * from the live lidar scan and the fused camera scene a few times a second.
 * The lidar map's points that fall in (or next to) a filled cell are not
 * drawn, so the map doesn't pile up on what the robot sees now.
 *
 * The grid is in the view's world frame. Cell `(x, y, z)` is byte
 * `x + nx * (y + ny * z)`, the layout of a three.js `Data3DTexture`.
 * Kept free of three.js so it tests without a renderer.
 */
import { PARK_LIMIT } from "@/lib/scene-cloud"

/** Cell size (m). */
export const COVER_CELL = 0.1
/** Cells across, along, and up: 12.8 m by 12.8 m by 4 m around the robot. */
export const COVER_DIMS: [number, number, number] = [128, 128, 40]
/** How far below the robot's floor the grid starts (m). */
export const COVER_BELOW = 1.0

export class CoverGrid {
  readonly dims: [number, number, number]
  readonly cell: number
  readonly data: Uint8Array
  /** The world position of the grid's low corner. */
  readonly origin: [number, number, number] = [0, 0, 0]
  /** Cells filled since the last reset. */
  filled = 0

  constructor(dims: [number, number, number] = COVER_DIMS, cell = COVER_CELL) {
    this.dims = dims
    this.cell = cell
    this.data = new Uint8Array(dims[0] * dims[1] * dims[2])
  }

  /** The grid's size (m) along each axis. */
  get size(): [number, number, number] {
    return [this.dims[0] * this.cell, this.dims[1] * this.cell, this.dims[2] * this.cell]
  }

  /** Empty the grid and centre it on `centre` (the robot on the floor). */
  reset(centre: [number, number, number]) {
    this.data.fill(0)
    this.filled = 0
    const [sx, sy] = this.size
    this.origin[0] = centre[0] - sx / 2
    this.origin[1] = centre[1] - sy / 2
    this.origin[2] = centre[2] - COVER_BELOW
  }

  /**
   * Fill the cells under `count` points of `positions` (xyz, parked points
   * skipped), placed in the world by `m`, a column-major 4x4.
   */
  add(positions: Float32Array, count: number, m: ArrayLike<number>) {
    const [nx, ny, nz] = this.dims
    const [ox, oy, oz] = this.origin
    const inv = 1 / this.cell
    const data = this.data
    for (let i = 0; i < count; i++) {
      const x = positions[i * 3]
      const y = positions[i * 3 + 1]
      const z = positions[i * 3 + 2]
      if (!(Math.abs(x) < PARK_LIMIT)) continue
      const wx = m[0] * x + m[4] * y + m[8] * z + m[12]
      const wy = m[1] * x + m[5] * y + m[9] * z + m[13]
      const wz = m[2] * x + m[6] * y + m[10] * z + m[14]
      const ix = Math.floor((wx - ox) * inv)
      const iy = Math.floor((wy - oy) * inv)
      const iz = Math.floor((wz - oz) * inv)
      if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) continue
      const k = ix + nx * (iy + ny * iz)
      if (data[k] === 0) {
        data[k] = 255
        this.filled++
      }
    }
  }

  /**
   * Whether a world point is covered as the map's shader sees it: the grid
   * is sampled with linear filtering, so a point counts when any of the
   * eight cell centres around it is filled.
   */
  covers(p: [number, number, number]): boolean {
    const [nx, ny, nz] = this.dims
    const u = (p[0] - this.origin[0]) / this.cell - 0.5
    const v = (p[1] - this.origin[1]) / this.cell - 0.5
    const w = (p[2] - this.origin[2]) / this.cell - 0.5
    if (u < -0.5 || v < -0.5 || w < -0.5 || u > nx - 0.5 || v > ny - 0.5 || w > nz - 0.5)
      return false
    const x0 = Math.floor(u)
    const y0 = Math.floor(v)
    const z0 = Math.floor(w)
    for (let dz = 0; dz < 2; dz++)
      for (let dy = 0; dy < 2; dy++)
        for (let dx = 0; dx < 2; dx++) {
          const x = Math.min(nx - 1, Math.max(0, x0 + dx))
          const y = Math.min(ny - 1, Math.max(0, y0 + dy))
          const z = Math.min(nz - 1, Math.max(0, z0 + dz))
          if (this.data[x + nx * (y + ny * z)]) return true
        }
    return false
  }
}
