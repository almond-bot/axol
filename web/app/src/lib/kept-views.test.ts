import { describe, expect, it } from "vitest"
import { cloudViewUniforms } from "./cloud-points"
import {
  KeptViews,
  MAX_VIEWS,
  VIEW_HIDE_GLSL,
  VIEW_LAYER_W,
  layerStep,
  viewHideUniforms,
} from "./kept-views"
import { CapturedViews, VIEW_TILE_HIDDEN, type CapturedView } from "./scene-views"

const K: [number, number, number, number] = [100, 100, 2, 2]

function makeView(id: number, overrides: Partial<CapturedView> = {}): CapturedView {
  const width = 8
  const height = 6
  return {
    id,
    epoch: 1,
    t: 5,
    slot: "left_arm",
    width,
    height,
    K,
    depth: new Float32Array(width * height).fill(1),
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

describe("KeptViews", () => {
  it("draws each view as points once its image decodes, and feeds the voxel hide", async () => {
    const kept = new KeptViews(cloudViewUniforms(), viewHideUniforms(), { decode })
    let ready = 0
    kept.onReady = () => ready++
    kept.sync(storeOf([makeView(1), makeView(2)]))
    expect(kept.size).toBe(2)
    expect(kept.group.children.every((m) => !m.visible)).toBe(true)
    await flush()
    expect(ready).toBe(2)
    expect(kept.group.children.every((m) => m.visible)).toBe(true)
    expect(kept.hide.uViewCount.value).toBe(2)
    // The hide layer holds depth and, per texel, its tile's last-seen time.
    const data = kept.hide.uViewLayers.value.image.data as unknown as Float32Array
    expect(data[0]).toBeCloseTo(1)
    expect(data[1]).toBe(5)
    expect(data[(0 * VIEW_LAYER_W + 4) * 2 + 1]).toBe(-1)
    // The view's pose places the points.
    expect(kept.group.children[0].matrix.elements[12]).toBeCloseTo(0.5)
    expect(kept.hide.uViewFromScene.value[0].elements[12]).toBeCloseTo(-0.5)
    // The scene clock reaches the points' age filter.
    kept.setClock(30, 60)
    const points = kept.group.children[0] as unknown as {
      material: { uniforms: Record<string, { value: unknown }> }
    }
    expect(points.material.uniforms.uNow.value).toBe(30)
    expect(points.material.uniforms.uMaxAge.value).toBe(60)
  })

  it("follows tile updates and drops", async () => {
    const hide = viewHideUniforms()
    const kept = new KeptViews(cloudViewUniforms(), hide, { decode })
    const a = makeView(1)
    const store = storeOf([a, makeView(2)])
    kept.sync(store)
    await flush()
    a.tiles = Uint16Array.from([VIEW_TILE_HIDDEN, 9, 9, 9])
    a.tilesVersion += 1
    store.views.delete(2)
    ;(store as unknown as { version: number }).version += 1
    kept.sync(store)
    expect(kept.size).toBe(1)
    const data = hide.uViewLayers.value.image.data as unknown as Float32Array
    expect(data[1]).toBe(-1)
    expect(data[(0 * VIEW_LAYER_W + 4) * 2 + 1]).toBe(9)
    expect(hide.uViewCount.value).toBe(1)
    kept.clear()
    expect(kept.size).toBe(0)
    expect(kept.group.children.length).toBe(0)
    expect(hide.uViewCount.value).toBe(0)
  })

  it("samples a large grid into the hide layer", async () => {
    const width = 480
    const height = 300
    expect(layerStep(width, height)).toBe(2)
    const depth = new Float32Array(width * height)
    for (let i = 0; i < depth.length; i++) depth[i] = 1 + (i % width) / 1000
    const view = makeView(1, {
      width,
      height,
      depth,
      K: [400, 400, 239.5, 149.5],
      tile: 16,
      tilesX: 30,
      tilesY: 19,
      tiles: new Uint16Array(30 * 19).fill(4),
    })
    const hide = viewHideUniforms()
    const kept = new KeptViews(cloudViewUniforms(), hide, { decode })
    kept.sync(storeOf([view]))
    await flush()
    // Layer cell q stands for grid cell 2q, with the intrinsics to match.
    expect(hide.uViewSize.value[0].toArray()).toEqual([240, 150])
    expect(hide.uViewK.value[0].toArray()).toEqual([200, 200, 119.75, 74.75])
    const data = hide.uViewLayers.value.image.data as unknown as Float32Array
    expect(data[(0 * VIEW_LAYER_W + 10) * 2]).toBeCloseTo(1.02)
  })

  it("gives up a view whose image arrives after it was dropped", async () => {
    let release: () => void = () => {}
    const slow = () =>
      new Promise<HTMLCanvasElement>((r) => {
        release = () => r({} as HTMLCanvasElement)
      })
    const kept = new KeptViews(cloudViewUniforms(), viewHideUniforms(), { decode: slow })
    kept.sync(storeOf([makeView(1)]))
    kept.clear()
    release()
    await flush()
    expect(kept.hide.uViewCount.value).toBe(0)
  })

  it("sizes the shader for the most views the server keeps", () => {
    expect(VIEW_HIDE_GLSL).toContain(`uViewFromScene[${MAX_VIEWS}]`)
  })
})
