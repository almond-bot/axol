import { describe, expect, it } from "vitest"
import { MESH_INDICES_PER_CELL, facingAxis, meshCells } from "./scene-mesh"

const SIDE = 8
const at = (x: number, y: number, z: number) => x + SIDE * (y + SIDE * z)

function mesh(cells: [number, number, number][], normal: [number, number, number]) {
  const idx = Uint16Array.from(cells.map(([x, y, z]) => at(x, y, z)))
  const normals = new Int8Array(cells.length * 3)
  for (let i = 0; i < cells.length; i++) normals.set(normal, i * 3)
  const out = new Uint32Array(cells.length * MESH_INDICES_PER_CELL)
  const covered = new Uint8Array(cells.length)
  const n = meshCells(idx, cells.length, SIDE, normals, 0, out, 0, covered, 0)
  return { tris: out.slice(0, n), covered }
}

describe("facingAxis", () => {
  it("picks the axis a normal faces most", () => {
    expect(facingAxis(0, 0, 127)).toBe(2)
    expect(facingAxis(-100, 20, 30)).toBe(0)
    expect(facingAxis(10, -90, 60)).toBe(1)
    expect(facingAxis(0, 0, 0)).toBe(-1)
  })
})

describe("meshCells", () => {
  it("joins a flat patch into two triangles per quad", () => {
    const cells: [number, number, number][] = []
    for (let y = 2; y < 5; y++) for (let x = 2; x < 5; x++) cells.push([x, y, 3])
    const { tris, covered } = mesh(cells, [0, 0, 127])
    // 3 x 3 cells: 2 x 2 quads.
    expect(tris.length / 3).toBe(8)
    expect(Math.max(...tris)).toBeLessThan(cells.length)
    expect([...covered].every((c) => c === 1)).toBe(true)
  })

  it("follows a slope a cell up or down", () => {
    const cells: [number, number, number][] = []
    for (let x = 1; x < 5; x++) for (let y = 1; y < 3; y++) cells.push([x, y, x])
    expect(mesh(cells, [-90, 0, 90]).tris.length / 3).toBe(6)
  })

  it("never joins cells facing different axes or without a normal", () => {
    const cells: [number, number, number][] = [
      [2, 2, 2],
      [3, 2, 2],
      [2, 3, 2],
      [3, 3, 2],
    ]
    expect(mesh(cells, [127, 0, 0]).tris.length).toBe(0) // facing x: u, v are y, z
    expect(mesh(cells, [0, 0, 0]).tris.length).toBe(0)
  })

  it("keeps the splats of cells on the chunk's face for the seam", () => {
    const cells: [number, number, number][] = []
    for (let y = 0; y < 2; y++) for (let x = 0; x < 2; x++) cells.push([x, y, 4])
    const { tris, covered } = mesh(cells, [0, 0, 127])
    expect(tris.length / 3).toBe(2)
    // (0, 0), (1, 0) and (0, 1) sit on a face; (1, 1) does not.
    expect([...covered]).toEqual([0, 0, 0, 1])
  })

  it("leaves a cell with no neighbour as a splat", () => {
    const { tris, covered } = mesh([[3, 3, 3]], [0, 0, 127])
    expect(tris.length).toBe(0)
    expect(covered[0]).toBe(0)
  })
})
