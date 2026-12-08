import { describe, expect, it } from "vitest"
import {
  MAX_GRADIENT,
  MAX_SNAP,
  SurfaceModel,
  borderCells,
  borderDiffers,
  brightnessGradient,
  fitSurfaces,
  occupancyBits,
  planeNormal,
  type SurfaceCells,
  type SurfaceJob,
} from "./scene-surface"

const S = 32
const at = (x: number, y: number, z: number) => x + S * y + S * S * z

/** Cells from `[x, y, z, r, g, b]` rows. */
function cells(rows: number[][]): { idx: Uint16Array; rgb: Uint8Array } {
  return {
    idx: Uint16Array.from(rows.map(([x, y, z]) => at(x, y, z))),
    rgb: Uint8Array.from(rows.flatMap(([, , , r, g, b]) => [r, g, b])),
  }
}

/** The covariance of points, as planeNormal takes it. */
function covariance(points: number[][]): number[] {
  const n = points.length
  const m = [0, 1, 2].map((k) => points.reduce((s, p) => s + p[k], 0) / n)
  const c = (i: number, j: number) =>
    points.reduce((s, p) => s + (p[i] - m[i]) * (p[j] - m[j]), 0) / n
  return [c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2)]
}

const normalOf = (out: Float32Array, i: number) => [out[i * 4], out[i * 4 + 1], out[i * 4 + 2]]

describe("planeNormal", () => {
  it("finds a plane's normal and turns down lines and blobs", () => {
    const out = [0, 0, 0]
    const plane: number[][] = []
    for (let x = -2; x <= 2; x++) for (let y = -2; y <= 2; y++) plane.push([x, y, 0.5 * x])
    const [a, b, c, d, e, f] = covariance(plane)
    expect(planeNormal(a, b, c, d, e, f, out)).toBe(true)
    const k = Math.sign(out[2])
    expect(out[0] * k).toBeCloseTo(-0.5 / Math.hypot(1, 0.5), 4)
    expect(out[1]).toBeCloseTo(0, 4)
    expect(out[2] * k).toBeCloseTo(1 / Math.hypot(1, 0.5), 4)
    // A line has no plane, nor does an even blob.
    const line = [-2, -1, 0, 1, 2].map((x) => [x, 0, 0])
    expect(
      planeNormal(...(covariance(line) as [number, number, number, number, number, number]), out)
    ).toBe(false)
    expect(planeNormal(1, 0, 0, 1, 0, 1, out)).toBe(false)
  })
})

describe("brightnessGradient", () => {
  it("solves for the slope along the surface and caps it", () => {
    const out = [0, 0, 0]
    // Cells spread 2 along x and y on a z plane; brightness covaries 2 * 3 with x.
    expect(brightnessGradient(2, 0, 0, 2, 0, 0, 6, 0, 0, 0, 0, 1, out)).toBe(true)
    expect(out[0]).toBeCloseTo(6 / 2.05, 4)
    expect(out[1]).toBe(0)
    expect(out[2]).toBe(0)
    // Steeper than the cap: clamped to MAX_GRADIENT along the same direction.
    brightnessGradient(2, 0, 0, 2, 0, 0, 0, 1000, 0, 0, 0, 1, out)
    expect(Math.hypot(out[0], out[1], out[2])).toBeCloseTo(MAX_GRADIENT, 4)
    expect(out[1]).toBeGreaterThan(0)
    // Nothing along the normal survives.
    brightnessGradient(2, 0, 0, 2, 0, 0, 0, 0, 5, 0, 0, 1, out)
    expect(out[2]).toBeCloseTo(0, 6)
  })
})

describe("fitSurfaces", () => {
  it("fits a slanted floor and moves its cells onto it", () => {
    // z = round(x / 2): a staircase of steps two cells wide.
    const rows: number[][] = []
    for (let x = 0; x < 16; x++)
      for (let y = 0; y < 8; y++) rows.push([x, y, Math.round(x / 2), 128, 128, 128])
    const { idx, rgb } = cells(rows)
    const fit = fitSurfaces(idx, rgb, S)
    const expected = [-0.5 / Math.hypot(1, 0.5), 0, 1 / Math.hypot(1, 0.5)]
    let rawErr = 0
    let snapErr = 0
    let inner = 0
    rows.forEach(([x, y, z], i) => {
      if (x < 3 || x > 12 || y < 2 || y > 5) return
      const n = normalOf(fit.normals, i)
      const k = Math.sign(n[2])
      // Within a few degrees of the true plane.
      expect(
        n[0] * k * expected[0] + n[1] * k * expected[1] + n[2] * k * expected[2]
      ).toBeGreaterThan(0.99)
      const snap = fit.normals[i * 4 + 3]
      expect(Math.abs(snap)).toBeLessThanOrEqual(MAX_SNAP)
      // Distance to the plane z = x / 2 + 1/4 through the middle of the steps.
      const dist = (px: number, pz: number) => Math.abs(pz - px / 2 - 0.25) / Math.hypot(1, 0.5)
      rawErr += dist(x, z)
      snapErr += dist(x + n[0] * snap, z + n[2] * snap)
      inner++
    })
    expect(inner).toBeGreaterThan(0)
    expect(snapErr / inner).toBeLessThan((rawErr / inner) * 0.5)
  })

  it("smooths noise but keeps a sharp color edge", () => {
    const rows: number[][] = []
    for (let x = 0; x < 12; x++)
      for (let y = 0; y < 12; y++) {
        const base = x < 6 ? 20 : 230
        // A little noise in a checker.
        const v = base + ((x + y) % 2 ? 6 : -6)
        rows.push([x, y, 4, v, v, v])
      }
    const { idx, rgb } = cells(rows)
    const fit = fitSurfaces(idx, rgb, S)
    rows.forEach(([x, y], i) => {
      if (y < 2 || y > 9) return
      const out = fit.rgb[i * 3]
      const base = x < 6 ? 20 : 230
      // The checker is mostly gone, and nothing bleeds across the edge.
      if (x !== 5 && x !== 6 && x > 1 && x < 10) expect(Math.abs(out - base)).toBeLessThanOrEqual(3)
      expect(Math.abs(out - base)).toBeLessThan(15)
    })
  })

  it("keeps a brightness ramp as a gradient with the cell's own color", () => {
    const rows: number[][] = []
    for (let x = 0; x < 12; x++)
      for (let y = 0; y < 12; y++) rows.push([x, y, 4, 60 + 4 * x, 60 + 4 * x, 60 + 4 * x])
    const { idx, rgb } = cells(rows)
    const fit = fitSurfaces(idx, rgb, S)
    rows.forEach(([x, y], i) => {
      if (x < 2 || x > 9 || y < 2 || y > 9) return
      expect(fit.gradients[i * 3]).toBeCloseTo(4, 0)
      expect(fit.gradients[i * 3 + 1]).toBeCloseTo(0, 3)
      expect(fit.gradients[i * 3 + 2]).toBeCloseTo(0, 3)
      expect(Math.abs(fit.rgb[i * 3] - (60 + 4 * x))).toBeLessThanOrEqual(1)
    })
  })

  it("gives isolated cells no surface", () => {
    const { idx, rgb } = cells([
      [3, 3, 3, 10, 20, 30],
      [20, 20, 20, 40, 50, 60],
    ])
    const fit = fitSurfaces(idx, rgb, S)
    expect(Array.from(fit.normals)).toEqual(new Array(8).fill(0))
    expect(Array.from(fit.rgb)).toEqual([10, 20, 30, 40, 50, 60])
  })

  it("fits cells at a face against the chunk next to it", () => {
    // Two cells at this chunk's +x face; the floor goes on in the next chunk.
    const own = cells([
      [31, 0, 5, 100, 100, 100],
      [31, 1, 5, 100, 100, 100],
    ])
    const next = cells([
      [0, 0, 5, 100, 100, 100],
      [0, 1, 5, 100, 100, 100],
      [1, 0, 5, 100, 100, 100],
      [1, 1, 5, 100, 100, 100],
    ])
    const alone = fitSurfaces(own.idx, own.rgb, S)
    expect(normalOf(alone.normals, 0)).toEqual([0, 0, 0])
    const neighbour: SurfaceCells = { ...next, border: borderCells(next.idx, S) }
    const fit = fitSurfaces(own.idx, own.rgb, S, 2, (dx, dy, dz) =>
      dx === 1 && !dy && !dz ? neighbour : undefined
    )
    expect(Math.abs(fit.normals[2])).toBeCloseTo(1, 5)
  })
})

describe("chunk borders", () => {
  it("lists cells near a face and spots changes a neighbour can see", () => {
    const { idx } = cells([
      [0, 10, 10, 0, 0, 0],
      [10, 10, 10, 0, 0, 0],
      [30, 10, 10, 0, 0, 0],
      [10, 10, 31, 0, 0, 0],
    ])
    expect(Array.from(borderCells(idx, S))).toEqual([0, 2, 3])
    const a = occupancyBits(idx, S)
    const b = occupancyBits(idx.slice(1), S)
    // Only cell 0 (at the -x face) went.
    expect(borderDiffers(a, b, S, -1, 0, 0)).toBe(true)
    expect(borderDiffers(a, b, S, 1, 0, 0)).toBe(false)
    expect(borderDiffers(a, b, S, 0, 0, 1)).toBe(false)
    expect(borderDiffers(a, a, S, -1, 0, 0)).toBe(false)
  })
})

describe("SurfaceModel", () => {
  const floor = (key: string, cx: number, seq: number, rows = 4): SurfaceJob => {
    const r: number[][] = []
    for (let x = 0; x < S; x++) for (let y = 0; y < rows; y++) r.push([x, y, 0, 90, 90, 90])
    return { key, seq, lod: 0, block: [cx, 0, 0], side: S, ...cells(r) }
  }

  it("fits new chunks first, then the neighbours they changed", () => {
    const model = new SurfaceModel()
    model.put(floor("a", 0, 1))
    expect(model.take(Infinity, true).map((r) => [r.key, r.seq])).toEqual([["a", 1]])
    model.put(floor("b", 1, 2))
    expect(model.pending).toBe(2)
    // Without refits only the new chunk comes back.
    expect(model.take(Infinity, false).map((r) => r.key)).toEqual(["b"])
    const refit = model.take(Infinity, true)
    expect(refit.map((r) => [r.key, r.seq, r.count])).toEqual([["a", 1, 128]])
    expect(model.pending).toBe(0)
  })

  it("keeps a chunk's place in the queue when it changes before its fit", () => {
    const model = new SurfaceModel()
    model.put(floor("a", 0, 1))
    model.put(floor("b", 5, 2))
    model.put(floor("a", 0, 3))
    expect(model.take(Infinity, false).map((r) => [r.key, r.seq])).toEqual([
      ["a", 3],
      ["b", 2],
    ])
  })

  it("refits neighbours only when what they can see changes, and on removal", () => {
    const model = new SurfaceModel()
    model.put(floor("a", 0, 1))
    model.put(floor("b", 1, 2))
    model.take(Infinity, true)
    // Same cells near the shared face: the neighbour keeps its fit.
    model.put(floor("b", 1, 3))
    expect(model.take(Infinity, true).map((r) => r.key)).toEqual(["b"])
    // Removing b changes what a sees.
    model.remove("b")
    expect(model.take(Infinity, true).map((r) => r.key)).toEqual(["a"])
    model.clear()
    expect(model.pending).toBe(0)
  })

  it("stops when the time budget runs out", () => {
    let t = 0
    const model = new SurfaceModel(() => (t += 5))
    for (let i = 0; i < 4; i++) model.put(floor(`c${i}`, i * 3, i))
    // Each clock read moves 5 ms: two fits use up 8 ms.
    expect(model.take(8, true).length).toBe(2)
    expect(model.pending).toBe(2)
  })
})
