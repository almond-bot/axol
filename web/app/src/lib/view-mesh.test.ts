import { describe, expect, it } from "vitest"
import { CapturedViews, VIEW_TILE_HIDDEN, type CapturedView } from "./scene-views"
import {
  buildViewMesh,
  MAX_VIEWS,
  VIEW_HIDE_GLSL,
  VIEW_LAYER_W,
  ViewMeshes,
  viewHideUniforms,
} from "./view-mesh"

const K: [number, number, number, number] = [100, 100, 2, 2]

function grid(w: number, h: number, z: (x: number, y: number) => number) {
  const depth = new Float32Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) depth[y * w + x] = z(x, y)
  return { width: w, height: h, depth, K }
}

function triangles(index: ArrayLike<number>) {
  return index.length / 3
}

describe("buildViewMesh", () => {
  it("covers a flat surface with two triangles per cell", () => {
    const mesh = buildViewMesh(grid(5, 4, () => 1))
    expect(triangles(mesh.index)).toBe(4 * 3 * 2)
    // Each vertex keeps its grid cell and depth.
    expect([...mesh.vertices.subarray(3 * 7, 3 * 7 + 3)]).toEqual([2, 1, 1])
    expect(mesh.center[2]).toBeCloseTo(1)
    expect(mesh.radius).toBeGreaterThan(0)
  })

  it("leaves holes where there is no depth", () => {
    const full = buildViewMesh(grid(5, 4, () => 1))
    const holed = buildViewMesh(grid(5, 4, (x, y) => (x === 2 && y === 1 ? 0 : 1)))
    // The cell corner touches up to six triangles of the four cells around it.
    expect(triangles(full.index) - triangles(holed.index)).toBeGreaterThanOrEqual(4)
    for (const i of holed.index) expect(i).not.toBe(1 * 5 + 2)
    // Only cells a triangle draws hide the scene's points.
    expect([...full.used].every((u) => u === 1)).toBe(true)
    expect(holed.used[1 * 5 + 2]).toBe(0)
  })

  it("lets the points show where a face is seen edge-on", () => {
    // A wall seen almost edge-on draws nothing, so it hides nothing.
    // 8 cm deeper per 1 cm cell: about 83° off facing the camera.
    const steep = buildViewMesh(
      grid(5, 4, (x) => 1 + 0.08 * x),
      0.2
    )
    expect(triangles(steep.index)).toBe(0)
    expect([...steep.used].every((u) => u === 0)).toBe(true)
  })

  it("cuts at a depth step instead of drawing a curtain", () => {
    // Left half at 1 m, right half at 2 m.
    const mesh = buildViewMesh(grid(6, 3, (x) => (x < 3 ? 1 : 2)))
    // Only the cells within each half survive: 2 x 2 cells per side.
    expect(triangles(mesh.index)).toBe(2 * 2 * 2 * 2)
    for (let t = 0; t < mesh.index.length; t += 3) {
      const zs = [0, 1, 2].map((k) => mesh.vertices[mesh.index[t + k] * 3 + 2])
      expect(Math.max(...zs) - Math.min(...zs)).toBeLessThan(0.01)
    }
  })

  it("keeps a gentle slope but drops a grazing one", () => {
    const gentle = buildViewMesh(grid(5, 4, (x) => 1 + 0.001 * x))
    expect(triangles(gentle.index)).toBe(24)
    // A wall seen almost edge-on: 4 cm per grid cell at 1 m, where one
    // cell spans 1 cm, so the surface is about 76° off facing the camera;
    // the jump test lets it through but the grazing one doesn't.
    const steep = buildViewMesh(
      grid(5, 4, (x) => 1 + 0.04 * x),
      0.2,
      0.5
    )
    expect(triangles(steep.index)).toBe(0)
  })

  it("splits each cell along the diagonal whose ends agree", () => {
    // One corner sticks out: only the triangle away from it survives.
    const mesh = buildViewMesh(grid(2, 2, (x, y) => (x === 1 && y === 1 ? 3 : 1)))
    expect(triangles(mesh.index)).toBe(1)
    expect([...mesh.index].sort()).toEqual([0, 1, 2])
  })
})

function makeView(id: number, overrides: Partial<CapturedView> = {}): CapturedView {
  const g = grid(8, 6, () => 1)
  return {
    id,
    epoch: 1,
    t: 5,
    slot: "overhead",
    ...g,
    m: [1, 0, 0, 0.5, 0, 1, 0, 0, 0, 0, 1, 1],
    image: new Blob([new Uint8Array(4)], { type: "image/jpeg" }),
    imageWidth: 16,
    imageHeight: 12,
    tile: 4,
    tilesX: 2,
    tilesY: 2,
    tiles: Uint16Array.from([5, VIEW_TILE_HIDDEN, 6, 7]),
    tilesVersion: 0,
    ...overrides,
  }
}

/** A store holding `views`, without the wire. */
function storeOf(views: CapturedView[]): CapturedViews {
  const store = new CapturedViews()
  for (const v of views) store.views.set(v.id, v)
  ;(store as unknown as { version: number }).version += 1
  return store
}

const decode = async () => ({ width: 16, height: 12 }) as unknown as HTMLCanvasElement
const flush = () => new Promise((r) => setTimeout(r, 0))

describe("ViewMeshes", () => {
  it("draws each view once its image decodes and feeds the point hide", async () => {
    const meshes = new ViewMeshes(viewHideUniforms(), { decode })
    let ready = 0
    meshes.onReady = () => ready++
    const store = storeOf([makeView(1), makeView(2)])
    meshes.sync(store)
    expect(meshes.size).toBe(2)
    expect(meshes.group.children.every((m) => !m.visible)).toBe(true)
    await flush()
    expect(ready).toBe(2)
    expect(meshes.group.children.every((m) => m.visible)).toBe(true)
    expect(meshes.hide.uViewCount.value).toBe(2)
    // The hide layer holds depth and, per texel, its tile's last-seen time.
    const data = meshes.hide.uViewLayers.value.image.data as unknown as Float32Array
    expect(data[0]).toBeCloseTo(1)
    expect(data[1]).toBe(5)
    expect(data[(0 * VIEW_LAYER_W + 4) * 2 + 1]).toBe(-1)
    // The view's pose places the mesh.
    expect(meshes.group.children[0].matrix.elements[12]).toBeCloseTo(0.5)
    expect(meshes.hide.uViewFromScene.value[0].elements[12]).toBeCloseTo(-0.5)
  })

  it("follows tile updates and drops", async () => {
    const hide = viewHideUniforms()
    const meshes = new ViewMeshes(hide, { decode })
    const a = makeView(1)
    const store = storeOf([a, makeView(2)])
    meshes.sync(store)
    await flush()
    a.tiles = Uint16Array.from([VIEW_TILE_HIDDEN, 9, 9, 9])
    a.tilesVersion += 1
    store.views.delete(2)
    ;(store as unknown as { version: number }).version += 1
    meshes.sync(store)
    expect(meshes.size).toBe(1)
    const data = hide.uViewLayers.value.image.data as unknown as Float32Array
    expect(data[1]).toBe(-1)
    expect(data[(0 * VIEW_LAYER_W + 4) * 2 + 1]).toBe(9)
    // Only the first layer is in use now.
    expect(hide.uViewCount.value).toBe(1)
    meshes.clear()
    expect(meshes.size).toBe(0)
    expect(meshes.group.children.length).toBe(0)
    expect(hide.uViewCount.value).toBe(0)
  })

  it("gives up a view whose image arrives after it was dropped", async () => {
    let release: () => void = () => {}
    const slow = () =>
      new Promise<HTMLCanvasElement>((r) => {
        release = () => r({} as HTMLCanvasElement)
      })
    const meshes = new ViewMeshes(viewHideUniforms(), { decode: slow })
    const store = storeOf([makeView(1)])
    meshes.sync(store)
    meshes.clear()
    release()
    await flush()
    expect(meshes.hide.uViewCount.value).toBe(0)
  })

  it("sizes the shader for the most views the server keeps", () => {
    expect(VIEW_HIDE_GLSL).toContain(`uViewFromScene[${MAX_VIEWS}]`)
  })
})
