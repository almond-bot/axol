import { describe, expect, it } from "vitest"
import {
  SPLAT_MAX_POINT,
  SPLAT_RADIUS,
  SPLAT_ROUND,
  splatHit,
  splatRadius,
  splatSpritePx,
} from "./scene-splat"

describe("splatRadius", () => {
  it("grows on slanted planes so neighbouring discs still meet", () => {
    expect(splatRadius([0, 0, 1], 0.02)).toBeCloseTo(0.02 * SPLAT_RADIUS)
    const d = Math.SQRT1_2
    expect(splatRadius([d, d, 0], 0.02)).toBeCloseTo((0.02 * SPLAT_RADIUS) / Math.sqrt(d))
    // The largest slant (equal on all axes) still covers the cell spacing.
    const e = 1 / Math.sqrt(3)
    expect(splatRadius([e, e, e], 1)).toBeGreaterThanOrEqual(0.5 / Math.sqrt(e))
    expect(splatRadius([0, 0, 0], 0.04)).toBeCloseTo(0.04 * SPLAT_ROUND)
  })
})

describe("splatSpritePx", () => {
  it("covers the disc and stays within limits", () => {
    // 1 cm disc 1 m away at 1000 px per metre: a little over 20 px.
    const px = splatSpritePx(0.01, 1, 1000)
    expect(px).toBeGreaterThan(20)
    expect(px).toBeLessThan(21)
    expect(splatSpritePx(0.01, 0.001, 1000)).toBe(SPLAT_MAX_POINT)
    expect(splatSpritePx(0.01, 1000, 1000)).toBe(1)
  })
})

describe("splatHit", () => {
  const f = 1000
  const r = 0.01
  const center = [0, 0, -1]
  const size = splatSpritePx(r, 1, f)

  it("hits a facing disc inside its radius and misses outside it", () => {
    const hit = splatHit(center, [0, 0, 1], r, [0.5, 0.5], size, f)
    expect(hit).not.toBeNull()
    expect(hit![2]).toBeCloseTo(-1)
    // 9 mm right of centre is in, the sprite's corner is out.
    expect(splatHit(center, [0, 0, 1], r, [0.5 + 9 / size, 0.5], size, f)).not.toBeNull()
    expect(splatHit(center, [0, 0, 1], r, [0, 0], size, f)).toBeNull()
  })

  it("shrinks a tilted disc along its tilt, as the shader does", () => {
    const d = Math.SQRT1_2
    // Tilted 45 degrees about y: x extent shrinks to r cos 45, y stays r.
    const tilted = [d, 0, d]
    const px = (m: number) => 0.5 + m / size
    expect(splatHit(center, tilted, r, [px(9), 0.5], size, f)).toBeNull()
    expect(splatHit(center, tilted, r, [px(6), 0.5], size, f)).not.toBeNull()
    expect(splatHit(center, tilted, r, [0.5, px(9)], size, f)).not.toBeNull()
  })

  it("misses a disc seen edge on", () => {
    expect(splatHit([0, 0, -1], [0, 1, 0], r, [0.5, 0.5 + 0.2], size, f)).toBeNull()
  })
})
