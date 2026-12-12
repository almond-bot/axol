import { describe, expect, it } from "vitest"

import { gridExtent, gridSegments, growBounds } from "@/lib/map-grid"

describe("map grid", () => {
  it("covers every point, with a metre of room, out to whole metres", () => {
    const pts = new Float32Array([0.2, 0.3, 0, -4.6, 7.9, 1, 12.1, -2.5, 0.5])
    const b = growBounds(null, pts, 0, 3)
    expect(b).toEqual({
      minX: expect.closeTo(-4.6),
      minY: -2.5,
      maxX: expect.closeTo(12.1),
      maxY: expect.closeTo(7.9),
    })
    expect(gridExtent(b!)).toEqual({ minX: -6, minY: -4, maxX: 14, maxY: 9 })
  })

  it("grows with new points only", () => {
    const pts = new Float32Array([0, 0, 0, 1, 1, 0, 20, -3, 0])
    const first = growBounds(null, pts, 0, 2)
    expect(growBounds(first, pts, 2, 3)).toEqual({ minX: 0, minY: -3, maxX: 20, maxY: 1 })
    expect(growBounds(null, pts, 0, 0)).toBeNull()
  })

  it("draws a line every 0.25 m, brighter every metre", () => {
    const { minor, major } = gridSegments({ minX: 0, minY: 0, maxX: 2, maxY: 1 })
    // Across x: 9 lines (3 on whole metres). Across y: 5 lines (2 on whole metres).
    expect(major.length / 6).toBe(3 + 2)
    expect(minor.length / 6).toBe(6 + 3)
    // On the floor.
    for (let i = 2; i < major.length; i += 3) expect(major[i]).toBe(0)
  })
})
