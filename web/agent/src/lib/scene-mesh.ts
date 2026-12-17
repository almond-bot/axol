/**
 * Triangles between the fused scene's fitted cells, so a surface draws as
 * one continuous sheet with its colors blended across it, instead of a
 * mosaic of discs (`lib/scene-splat.ts`).
 *
 * The scene is a grid of cells, and a fitted cell (`lib/scene-surface.ts`)
 * knows which way its surface faces. A surface that faces mostly along one
 * axis has at most a cell or two per column along that axis, so it is a
 * height field over the other two: each cell joins its neighbours one step
 * along those two axes (and up to one cell up or down the facing axis)
 * into a quad of two triangles, as a depth image is meshed. Only cells
 * facing the same axis join, so the sheet stops where the surface turns
 * past 45 degrees, at a wall's corner or a cylinder's side. Each cell
 * starts at most one quad (the one on its +u, +v side), so it is in at most
 * two triangles of its own and the index buffer needs at most six indices
 * per cell.
 *
 * The renderer hides the splat of a cell the sheet covers: one in a
 * triangle, unless it sits on its chunk's face across the sheet (the sheet
 * of the next chunk starts a cell away, so the splats there fill the seam).
 * Cells in no triangle keep their splats.
 *
 * Triangles join cells of one chunk (one slot of `lib/scene-cloud.ts`)
 * only, so each chunk's triangles change with it. Kept free of three.js so
 * it tests on its own.
 */

/** Indices a cell needs at most: two triangles. */
export const MESH_INDICES_PER_CELL = 6
/** Steps along the facing axis a neighbour may be at, nearest first. */
const STEPS = [0, -1, 1]

const grids = new Map<number, Int32Array>()

function gridFor(side: number): Int32Array {
  let g = grids.get(side)
  if (!g) {
    g = new Int32Array(side * side * side).fill(-1)
    grids.set(side, g)
  }
  return g
}

/** The axis (0 x, 1 y, 2 z) a normal faces most, or -1 for no normal. */
export function facingAxis(nx: number, ny: number, nz: number): number {
  const ax = Math.abs(nx)
  const ay = Math.abs(ny)
  const az = Math.abs(nz)
  if (ax + ay + az === 0) return -1
  return ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2
}

/**
 * Triangulate one chunk's cells. `idx` are the cells' grid indices
 * (`x + side * (y + side * z)`), `normals` 3 values per cell (any scale;
 * zeros: no normal) read from `normalsAt` on. Writes triangles as indices
 * into the cells (0 to count - 1) into `out`, and into `covered` 1 for each
 * cell the sheet covers (its splat hides), else 0. Returns the number of
 * indices written.
 */
export function meshCells(
  idx: ArrayLike<number>,
  count: number,
  side: number,
  normals: ArrayLike<number>,
  normalsAt: number,
  out: Uint32Array,
  outAt: number,
  covered: Uint8Array,
  coveredAt: number
): number {
  const grid = gridFor(side)
  const axis = new Int8Array(count)
  for (let i = 0; i < count; i++) {
    const o = normalsAt + i * 3
    axis[i] = facingAxis(normals[o], normals[o + 1], normals[o + 2])
    if (axis[i] >= 0) grid[idx[i]] = i
    covered[coveredAt + i] = 0
  }
  const stride = [1, side, side * side]
  const c = [0, 0, 0]
  // The cell of facing axis `a` one step along u and v from c, or -1.
  const find = (a: number, u: number, v: number, du: number, dv: number): number => {
    const cu = c[u] + du
    const cv = c[v] + dv
    if (cu >= side || cv >= side) return -1
    for (const k of STEPS) {
      const ca = c[a] + k
      if (ca < 0 || ca >= side) continue
      const j = grid[cu * stride[u] + cv * stride[v] + ca * stride[a]]
      if (j >= 0 && axis[j] === a) return j
    }
    return -1
  }
  let n = outAt
  const tri = (p: number, q: number, r: number) => {
    out[n++] = p
    out[n++] = q
    out[n++] = r
    covered[coveredAt + p] = 1
    covered[coveredAt + q] = 1
    covered[coveredAt + r] = 1
  }
  for (let i = 0; i < count; i++) {
    const a = axis[i]
    if (a < 0) continue
    const v0 = idx[i]
    c[0] = v0 % side
    c[1] = Math.floor(v0 / side) % side
    c[2] = Math.floor(v0 / (side * side))
    const u = (a + 1) % 3
    const v = (a + 2) % 3
    const pu = find(a, u, v, 1, 0)
    const pv = find(a, u, v, 0, 1)
    const puv = find(a, u, v, 1, 1)
    if (pu >= 0 && pv >= 0) {
      tri(i, pu, pv)
      if (puv >= 0) tri(pu, puv, pv)
    } else if (puv >= 0 && pu >= 0) tri(i, pu, puv)
    else if (puv >= 0 && pv >= 0) tri(i, puv, pv)
  }
  // Cells on a chunk face across their sheet keep their splats for the seam.
  const last = side - 1
  for (let i = 0; i < count; i++) {
    const a = axis[i]
    if (a < 0) continue
    grid[idx[i]] = -1
    const v0 = idx[i]
    c[0] = v0 % side
    c[1] = Math.floor(v0 / side) % side
    c[2] = Math.floor(v0 / (side * side))
    const cu = c[(a + 1) % 3]
    const cv = c[(a + 2) % 3]
    if (cu === 0 || cv === 0 || cu === last || cv === last) covered[coveredAt + i] = 0
  }
  return n - outAt
}
