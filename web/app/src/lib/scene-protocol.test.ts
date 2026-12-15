import { describe, expect, it } from "vitest"
import {
  cameraDown,
  chunkOrigin,
  idxToXyz,
  isSceneChunk,
  parsePickReply,
  parseSceneCameras,
  parseSceneChunk,
  parseSceneMessage,
  parseSceneStatus,
  SCENE_FINE_LOD,
  SCENE_FLAG_DELETE_CHUNK,
  SCENE_FLAG_REPLACE_ALL,
  sceneChunkPositions,
  xyzToIdx,
  type SceneClientMessage,
} from "./scene-protocol"

interface ChunkInput {
  epoch?: number
  flags?: number
  key?: [number, number, number]
  lod?: number
  sub?: number
  version?: number
  idx?: number[]
  rgb?: number[]
  seen?: number[]
  /** Override the cell count in the header. */
  n?: number
}

/** The server's "SCN1" chunk, built by hand like `scene/protocol.py` does. */
function chunk(c: ChunkInput = {}): ArrayBuffer {
  const idx = c.idx ?? []
  const n = c.n ?? idx.length
  const buf = new ArrayBuffer(28 + idx.length * 7)
  const view = new DataView(buf)
  ;[0x53, 0x43, 0x4e, 0x31].forEach((b, i) => view.setUint8(i, b))
  view.setUint32(4, c.epoch ?? 1, true)
  view.setUint32(8, c.flags ?? 0, true)
  const [cx, cy, cz] = c.key ?? [0, 0, 0]
  view.setInt16(12, cx, true)
  view.setInt16(14, cy, true)
  view.setInt16(16, cz, true)
  view.setInt8(18, c.lod ?? 0)
  view.setUint8(19, c.sub ?? 0)
  view.setUint32(20, c.version ?? 1, true)
  view.setUint32(24, n, true)
  idx.forEach((v, i) => view.setUint16(28 + i * 2, v, true))
  ;(c.rgb ?? []).forEach((v, i) => view.setUint8(28 + idx.length * 2 + i, v))
  ;(c.seen ?? []).forEach((v, i) => view.setUint16(28 + idx.length * 5 + i * 2, v, true))
  return buf
}

describe("parseSceneChunk", () => {
  it("round trips header and cells, odd count (unaligned seen)", () => {
    const buf = chunk({
      epoch: 0xffffffff,
      key: [-3, 4, -32768],
      lod: 0,
      version: 77,
      idx: [0, 32767, 1234],
      rgb: [1, 2, 3, 4, 5, 6, 7, 8, 9],
      seen: [0, 65535, 300],
    })
    expect(isSceneChunk(buf)).toBe(true)
    const c = parseSceneChunk(buf)!
    expect(c).not.toBeNull()
    expect(c.epoch).toBe(0xffffffff)
    expect([c.cx, c.cy, c.cz]).toEqual([-3, 4, -32768])
    expect(c.lod).toBe(0)
    expect(c.version).toBe(77)
    expect(c.count).toBe(3)
    expect(Array.from(c.idx)).toEqual([0, 32767, 1234])
    expect(Array.from(c.rgb)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9])
    expect(Array.from(c.seen)).toEqual([0, 65535, 300])
    expect(c.replaceAll).toBe(false)
    expect(c.deleteChunk).toBe(false)
  })

  it("reads lod 1 and flags", () => {
    const c = parseSceneChunk(
      chunk({ lod: 1, idx: [4095], rgb: [9, 9, 9], seen: [5], flags: SCENE_FLAG_REPLACE_ALL })
    )!
    expect(c.lod).toBe(1)
    expect(c.replaceAll).toBe(true)
    const d = parseSceneChunk(chunk({ flags: SCENE_FLAG_DELETE_CHUNK, key: [1, 2, 3] }))!
    expect(d.deleteChunk).toBe(true)
    expect(d.count).toBe(0)
    const clear = parseSceneChunk(chunk({ flags: 3 }))!
    expect(clear.replaceAll && clear.deleteChunk).toBe(true)
  })

  it("reads a fine octant", () => {
    const c = parseSceneChunk(
      chunk({ key: [1, -1, 0], lod: -1, sub: 5, idx: [1], rgb: [1, 2, 3], seen: [4] })
    )!
    expect(c.lod).toBe(SCENE_FINE_LOD)
    expect(c.sub).toBe(5)
    // Octant 5 is +x and +z: half a chunk (0.32 m) along each.
    const [ox, oy, oz] = chunkOrigin(1, -1, 0, 0.02, -1, 5)
    expect([ox, oy, oz].map((v) => Math.round(v * 100) / 100)).toEqual([0.96, -0.64, 0.32])
    const p = Array.from(sceneChunkPositions(c))
    const expected = [0.96 + 0.015, -0.64 + 0.005, 0.32 + 0.005]
    p.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 5))
    // A coarse chunk has no octant.
    expect(parseSceneChunk(chunk({ lod: 0, sub: 1 }))).toBeNull()
    expect(parseSceneChunk(chunk({ lod: -1, sub: 8 }))).toBeNull()
    expect(parseSceneChunk(chunk({ lod: -2 }))).toBeNull()
  })

  it("accepts an empty chunk", () => {
    const c = parseSceneChunk(chunk({ key: [5, 5, 5] }))!
    expect(c.count).toBe(0)
    expect(sceneChunkPositions(c).length).toBe(0)
  })

  it("returns null on bad input", () => {
    const good = chunk({ idx: [1, 2], rgb: [0, 0, 0, 0, 0, 0], seen: [0, 0] })
    expect(parseSceneChunk(good)).not.toBeNull()
    expect(parseSceneChunk(good.slice(0, 10))).toBeNull()
    expect(parseSceneChunk(good.slice(0, good.byteLength - 1))).toBeNull()
    const longer = new Uint8Array(good.byteLength + 1)
    longer.set(new Uint8Array(good))
    expect(parseSceneChunk(longer.buffer)).toBeNull()
    const magic = good.slice(0)
    new DataView(magic).setUint8(3, 0x32)
    expect(isSceneChunk(magic)).toBe(false)
    expect(parseSceneChunk(magic)).toBeNull()
    expect(parseSceneChunk(chunk({ lod: 2 }))).toBeNull()
    expect(parseSceneChunk(chunk({ lod: 1, idx: [4096], rgb: [0, 0, 0], seen: [0] }))).toBeNull()
    expect(
      parseSceneChunk(
        chunk({ flags: SCENE_FLAG_DELETE_CHUNK, idx: [1], rgb: [0, 0, 0], seen: [0] })
      )
    ).toBeNull()
    expect(parseSceneChunk(chunk({ idx: [1], rgb: [0, 0, 0], seen: [0], n: 2 }))).toBeNull()
    expect(isSceneChunk(new ArrayBuffer(2))).toBe(false)
  })
})

describe("chunk geometry", () => {
  it("indexes cells and places centres", () => {
    expect(xyzToIdx(3, 5, 7, 0)).toBe(3 + 5 * 32 + 7 * 1024)
    expect(idxToXyz(3 + 5 * 32 + 7 * 1024, 0)).toEqual([3, 5, 7])
    expect(xyzToIdx(15, 15, 15, 1)).toBe(4095)
    expect(idxToXyz(1 + 2 * 16 + 3 * 256, 1)).toEqual([1, 2, 3])
    const [ox, oy, oz] = chunkOrigin(1, -2, 3)
    expect(ox).toBeCloseTo(0.64)
    expect(oy).toBeCloseTo(-1.28)
    expect(oz).toBeCloseTo(1.92)

    const c = parseSceneChunk(
      chunk({
        key: [1, 0, -1],
        lod: 1,
        idx: [0, xyzToIdx(15, 1, 2, 1)],
        rgb: [0, 0, 0, 0, 0, 0],
        seen: [0, 0],
      })
    )!
    const p = Array.from(sceneChunkPositions(c))
    const expected = [0.66, 0.02, -0.62, 0.64 + 15.5 * 0.04, 0.06, -0.64 + 0.1]
    p.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 5))
  })
})

describe("scene JSON", () => {
  it("parses status with defaults for missing fields", () => {
    const s = parseSceneStatus({
      type: "status",
      state: "live",
      message: "",
      frame: "map",
      epoch: 3,
      mapEpoch: 3,
      voxel: 0.02,
      fineVoxel: 0.01,
      chunk: 32,
      voxels: 1000,
      memoryMB: 1.5,
      pose: { source: "lidar", quality: "moving" },
      cameras: [
        {
          slot: "head",
          name: "ZED X Mini",
          depth: true,
          state: "live",
          message: null,
          fps: 3,
          skipped: { moving: 2, stale: 1 },
        },
        { name: "no slot" },
      ],
      sessionS: 61.5,
    })!
    expect(s.state).toBe("live")
    expect(s.sessionS).toBe(61.5)
    expect(s.fineVoxel).toBe(0.01)
    expect(parseSceneStatus({ type: "status" })!.fineVoxel).toBeNull()
    expect(parseSceneStatus({ type: "status" })!.sessionS).toBeNull()
    // The floor fit comes through whole, or not at all.
    expect(s.floor).toBeNull()
    const fix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.05]
    const fitted = parseSceneStatus({ type: "status", floor: { offsetM: 0.05, tiltDeg: 1.2, fix } })
    expect(fitted!.floor).toEqual({ offsetM: 0.05, tiltDeg: 1.2, fix })
    const short = parseSceneStatus({ type: "status", floor: { offsetM: 0.05, fix: [1, 0, 0] } })
    expect(short!.floor).toBeNull()
    expect(s.message).toBeNull()
    expect(s.frame).toBe("map")
    expect(s.pose).toEqual({ source: "lidar", quality: "moving" })
    expect(s.cameras).toHaveLength(1)
    expect(s.cameras[0].skipped).toEqual({ moving: 2, stale: 1 })

    const cams = (state: string) =>
      parseSceneStatus({ type: "status", cameras: [{ slot: "left_arm", state }] })!.cameras[0]
    expect(cams("reconnecting").state).toBe("reconnecting")
    expect(cams("stalled").state).toBe("stalled")
    expect(cams("failed").state).toBe("failed")
    expect(cams("weird").state).toBe("unavailable")
    expect(cameraDown(cams("reconnecting"))).toBe(true)
    expect(cameraDown(cams("live"))).toBe(false)

    const bare = parseSceneStatus({ type: "status", state: "weird" })!
    expect(bare.state).toBe("off")
    expect(bare.frame).toBe("base")
    expect(bare.mapEpoch).toBeNull()
    expect(bare.voxel).toBe(0.02)
    expect(bare.cameras).toEqual([])
    expect(parseSceneStatus({ type: "cameras" })).toBeNull()
    expect(parseSceneStatus(null)).toBeNull()
  })

  it("parses camera poses, dropping malformed items", () => {
    const m = Array.from({ length: 12 }, (_, i) => i)
    const c = parseSceneCameras({
      type: "cameras",
      items: [
        { slot: "head", m, fov: [90, 60] },
        { slot: "bad", m: [1, 2], fov: [1, 1] },
      ],
    })!
    expect(c.items).toEqual([{ slot: "head", m, fov: [90, 60] }])
  })

  it("parses pick replies", () => {
    const T = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
    expect(parsePickReply({ type: "pick", seq: 4, hit: null, T_torso_scene: T })).toEqual({
      type: "pick",
      seq: 4,
      hit: null,
      T_torso_scene: T,
    })
    const r = parsePickReply({
      type: "pick",
      seq: 5,
      hit: { point: [1, 2, 3], normal: [0, 0, 1] },
      T_torso_scene: T,
    })!
    expect(r.hit).toEqual({ point: [1, 2, 3], normal: [0, 0, 1] })
    expect(
      parsePickReply({ type: "pick", seq: 5, hit: { point: [1] }, T_torso_scene: T })
    ).toBeNull()
    expect(parsePickReply({ type: "pick", seq: 5, hit: null })).toBeNull()
  })

  it("dispatches by type", () => {
    expect(parseSceneMessage({ type: "status" })?.type).toBe("status")
    expect(parseSceneMessage({ type: "cameras", items: [] })?.type).toBe("cameras")
    expect(parseSceneMessage({ type: "other" })).toBeNull()
  })

  it("client messages serialize to the documented shape", () => {
    const msgs: SceneClientMessage[] = [
      { type: "view", lod: 1, budget: 300000, focus: [0, 0, 1], fine: true },
      { type: "pick", seq: 1, origin: [0, 0, 1], dir: [1, 0, 0] },
      { type: "reset" },
      { type: "pause", on: true },
    ]
    expect(msgs.map((m) => JSON.parse(JSON.stringify(m)).type)).toEqual([
      "view",
      "pick",
      "reset",
      "pause",
    ])
  })
})
