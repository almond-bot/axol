/**
 * What the live lidar sees through: a range image of its last scans, as the
 * lidar sees them. Each 1-degree bin of direction (azimuth by elevation)
 * keeps the nearest return in it. A map point the lidar now sees past (its
 * range in its bin is clearly short of the bin's) is no longer there, so
 * the map's shader hides it. Bins with no return say nothing, and a map
 * point behind a live return stays, since the lidar can't see it.
 *
 * Each bin then takes the nearest return of its 3 x 3 neighbours, so a
 * map point next to the edge of something the lidar sees stays put.
 *
 * Bin `(a, e)` is float `a + RANGE_AZ * e`, the layout of a three.js
 * `DataTexture` RANGE_AZ wide. Kept free of three.js so it tests without a
 * renderer.
 */
import { PARK_LIMIT } from "@/lib/scene-cloud"

/** Azimuth bins (one per degree, all the way round). */
export const RANGE_AZ = 360
/** Elevation bins, one per degree from {@link RANGE_EL_MIN} to {@link RANGE_EL_MAX}. */
export const RANGE_EL = 120
export const RANGE_EL_MIN = (-45 * Math.PI) / 180
export const RANGE_EL_MAX = (75 * Math.PI) / 180
/** Returns closer than this (m) are the robot itself, and say nothing. */
export const RANGE_NEAR = 0.3
/** A map point is hidden when it is this much (m), plus {@link RANGE_SLACK}
 * of the range, short of what the lidar sees in its direction. */
export const RANGE_MARGIN = 0.25
export const RANGE_SLACK = 0.05

/** The bin of a point in the lidar's frame, or -1 out of the image. */
export function rangeBin(x: number, y: number, z: number): number {
  const az = Math.atan2(y, x)
  const el = Math.atan2(z, Math.hypot(x, y))
  const e = Math.floor(((el - RANGE_EL_MIN) / (RANGE_EL_MAX - RANGE_EL_MIN)) * RANGE_EL)
  if (e < 0 || e >= RANGE_EL) return -1
  const a = Math.min(RANGE_AZ - 1, Math.floor(((az + Math.PI) / (2 * Math.PI)) * RANGE_AZ))
  return a + RANGE_AZ * e
}

export class RangeImage {
  /** The nearest return per bin (m), 0 for none: what the shader samples. */
  readonly data = new Float32Array(RANGE_AZ * RANGE_EL)
  private readonly raw = new Float32Array(RANGE_AZ * RANGE_EL)
  /** Bins with a return since the last reset. */
  filled = 0

  reset() {
    this.raw.fill(0)
    this.data.fill(0)
    this.filled = 0
  }

  /**
   * Add `count` points of `positions` (xyz, parked points skipped), placed
   * in the lidar's frame by `m`, a column-major 4x4.
   */
  add(positions: Float32Array, count: number, m: ArrayLike<number>) {
    const raw = this.raw
    for (let i = 0; i < count; i++) {
      const px = positions[i * 3]
      const py = positions[i * 3 + 1]
      const pz = positions[i * 3 + 2]
      if (!(Math.abs(px) < PARK_LIMIT)) continue
      const x = m[0] * px + m[4] * py + m[8] * pz + m[12]
      const y = m[1] * px + m[5] * py + m[9] * pz + m[13]
      const z = m[2] * px + m[6] * py + m[10] * pz + m[14]
      const r = Math.hypot(x, y, z)
      if (!(r >= RANGE_NEAR)) continue
      const k = rangeBin(x, y, z)
      if (k < 0) continue
      if (raw[k] === 0) {
        raw[k] = r
        this.filled++
      } else if (r < raw[k]) raw[k] = r
    }
  }

  /** Finish the image: each filled bin takes its neighbours' nearest return. */
  finish() {
    const raw = this.raw
    const out = this.data
    for (let e = 0; e < RANGE_EL; e++) {
      for (let a = 0; a < RANGE_AZ; a++) {
        const k = a + RANGE_AZ * e
        let best = raw[k]
        if (best === 0) {
          out[k] = 0
          continue
        }
        for (let de = -1; de <= 1; de++) {
          const ee = e + de
          if (ee < 0 || ee >= RANGE_EL) continue
          for (let da = -1; da <= 1; da++) {
            const v = raw[((a + da + RANGE_AZ) % RANGE_AZ) + RANGE_AZ * ee]
            if (v > 0 && v < best) best = v
          }
        }
        out[k] = best
      }
    }
  }

  /** Whether a point in the lidar's frame is one the lidar sees past (as the shader decides). */
  seesPast(p: readonly number[]): boolean {
    const r = Math.hypot(p[0], p[1], p[2])
    if (r < RANGE_NEAR) return false
    const k = rangeBin(p[0], p[1], p[2])
    if (k < 0) return false
    const s = this.data[k]
    return s > 0 && r < s - (RANGE_MARGIN + RANGE_SLACK * s)
  }
}
