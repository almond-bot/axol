import { inflateSync } from "node:zlib"
import { describe, expect, it } from "vitest"
import {
  CapturedViews,
  parseView,
  parseViewUpdate,
  VIEW_FLAG_CLEAR,
  VIEW_FLAG_DROP,
  VIEW_TILE_HIDDEN,
  viewMessageKind,
} from "./scene-views"

// From almond_axol.scene.views.encode_view: view 9, epoch 3, t 12.5, slot
// left_wrist, a 6 x 4 grid at 1 m with K = (5, 5, 2.5, 1.5), no depth at
// (x 2, y 1), 1.002 m at (1, 2) and 1.5 m at (5, 3), the camera at
// (0.1, -0.2, 1.25), an 8-byte stand-in JPEG of 12 x 8, tile 4, tiles
// [7, hidden].
const VIEW_B64 =
  "Q1ZXMQkAAAADAAAAAABIQQYABAAEAAwACAAAAAAAoEAAAKBAAAAgQAAAwD8AAIA/AAAAAAAAAADNzMw9AAAAAAAAgD8AAAAAzcxMvgAAAAAAAAAAAACAPwAAoD9sZWZ0X3dyaXN0AAAAAAAAIQAAAAgAAAACAAAAeAF7wcyAAiT+vICKMDE8Y5b4A5H8958JzPjCCACi7Qfe/9hKUEVH/9kHAP//"
// encode_update(9, 3, [8, 9]), a drop of 9, and a clear at epoch 4.
const UPDATE_B64 = "Q1ZVMQkAAAADAAAAAAAAAAIAAAAIAAkA"
const DROP_B64 = "Q1ZVMQkAAAADAAAAAQAAAAAAAAA="
const CLEAR_B64 = "Q1ZVMQAAAAAEAAAAAgAAAAAAAAA="

function bytes(b64: string): ArrayBuffer {
  const raw = Buffer.from(b64, "base64")
  return raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer
}

const unzip = async (data: Uint8Array) => new Uint8Array(inflateSync(data))

/** The same view with another id and epoch. */
function variant(id: number, epoch: number): ArrayBuffer {
  const buf = bytes(VIEW_B64)
  const v = new DataView(buf)
  v.setUint32(4, id, true)
  v.setUint32(8, epoch, true)
  return buf
}

describe("captured view protocol", () => {
  it("tells views and updates from other messages", () => {
    expect(viewMessageKind(bytes(VIEW_B64))).toBe("view")
    expect(viewMessageKind(bytes(UPDATE_B64))).toBe("update")
    expect(viewMessageKind(new TextEncoder().encode("LVF1....").buffer)).toBeNull()
    expect(viewMessageKind(new ArrayBuffer(2))).toBeNull()
  })

  it("decodes a view as the server wrote it", async () => {
    const view = await parseView(bytes(VIEW_B64), unzip)
    expect(view).not.toBeNull()
    if (!view) return
    expect(view.id).toBe(9)
    expect(view.epoch).toBe(3)
    expect(view.t).toBe(12.5)
    expect(view.slot).toBe("left_wrist")
    expect([view.width, view.height, view.tile]).toEqual([6, 4, 4])
    expect([view.tilesX, view.tilesY]).toEqual([2, 1])
    expect([view.imageWidth, view.imageHeight]).toEqual([12, 8])
    expect(view.K).toEqual([5, 5, 2.5, 1.5])
    expect(view.m[3]).toBeCloseTo(0.1)
    expect(view.m[7]).toBeCloseTo(-0.2)
    expect(view.m[11]).toBeCloseTo(1.25)
    expect(view.depth[0]).toBeCloseTo(1)
    expect(view.depth[1 * 6 + 2]).toBe(0)
    expect(view.depth[2 * 6 + 1]).toBeCloseTo(1.002)
    expect(view.depth[3 * 6 + 5]).toBeCloseTo(1.5)
    expect([...view.tiles]).toEqual([7, VIEW_TILE_HIDDEN])
    expect(view.image.size).toBe(8)
    expect(view.image.type).toBe("image/jpeg")
  })

  it("rejects a truncated view", async () => {
    expect(await parseView(bytes(VIEW_B64).slice(0, 140), unzip)).toBeNull()
    expect(await parseView(bytes(UPDATE_B64), unzip)).toBeNull()
  })

  it("decodes updates, drops and clears", () => {
    const update = parseViewUpdate(bytes(UPDATE_B64))
    expect(update && [update.id, update.epoch, update.flags, [...update.tiles]]).toEqual([
      9,
      3,
      0,
      [8, 9],
    ])
    expect(parseViewUpdate(bytes(DROP_B64))?.flags).toBe(VIEW_FLAG_DROP)
    expect(parseViewUpdate(bytes(CLEAR_B64))?.flags).toBe(VIEW_FLAG_CLEAR)
    expect(parseViewUpdate(bytes(UPDATE_B64).slice(0, 22))).toBeNull()
  })
})

describe("CapturedViews", () => {
  it("keeps views, applies tile updates and drops", async () => {
    const store = new CapturedViews({ inflate: unzip })
    let ticks = 0
    store.subscribe(() => ticks++)
    await store.accept(bytes(VIEW_B64))
    expect(store.views.size).toBe(1)
    expect(store.epoch).toBe(3)
    const view = store.views.get(9)!
    await store.accept(bytes(UPDATE_B64))
    expect([...view.tiles]).toEqual([8, 9])
    expect(view.tilesVersion).toBe(1)
    await store.accept(bytes(DROP_B64))
    expect(store.views.size).toBe(0)
    expect(ticks).toBe(3)
  })

  it("starts over on a new epoch or a clear", async () => {
    const store = new CapturedViews({ inflate: unzip })
    await store.accept(variant(1, 3))
    await store.accept(variant(2, 3))
    expect(store.views.size).toBe(2)
    await store.accept(variant(5, 4))
    expect([...store.views.keys()]).toEqual([5])
    store.setEpoch(6)
    expect(store.views.size).toBe(0)
    await store.accept(variant(7, 6))
    await store.accept(bytes(CLEAR_B64))
    expect(store.views.size).toBe(0)
    expect(store.epoch).toBe(4)
  })

  it("drops a decode that a clear overtook", async () => {
    const store = new CapturedViews({ inflate: unzip })
    const pending = store.accept(bytes(VIEW_B64))
    store.clear()
    await pending
    expect(store.views.size).toBe(0)
  })

  it("ignores an update for a view it doesn't hold", async () => {
    const store = new CapturedViews({ inflate: unzip })
    await store.accept(bytes(UPDATE_B64))
    expect(store.views.size).toBe(0)
  })
})
