import { describe, expect, it } from "vitest"
import { COVER_BELOW, CoverGrid } from "./live-cover"
import { PARK } from "./scene-cloud"

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
// Column-major: a move of (10, 0, 0).
const MOVED = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 0, 0, 1]

describe("CoverGrid", () => {
  it("covers the map where live points are, and next to them", () => {
    const grid = new CoverGrid([20, 20, 20], 0.1)
    grid.reset([0, 0, 0])
    expect(grid.origin).toEqual([-1, -1, -COVER_BELOW])
    grid.add(new Float32Array([0.55, 0.25, 0.35, PARK, PARK, PARK]), 2, IDENTITY)
    expect(grid.filled).toBe(1)
    expect(grid.covers([0.55, 0.25, 0.35])).toBe(true)
    // Within a cell: still covered. Three cells off: not.
    expect(grid.covers([0.62, 0.25, 0.35])).toBe(true)
    expect(grid.covers([0.85, 0.25, 0.35])).toBe(false)
    // Out of the grid: never covered.
    expect(grid.covers([5, 0, 0])).toBe(false)
  })

  it("places points by their layer's frame, and starts over on reset", () => {
    const grid = new CoverGrid([20, 20, 20], 0.1)
    grid.reset([10, 0, 0])
    grid.add(new Float32Array([0.3, 0, 0]), 1, MOVED)
    expect(grid.covers([10.3, 0, 0])).toBe(true)
    expect(grid.covers([0.3, 0, 0])).toBe(false)
    grid.reset([10, 0, 0])
    expect(grid.filled).toBe(0)
    expect(grid.covers([10.3, 0, 0])).toBe(false)
  })
})
