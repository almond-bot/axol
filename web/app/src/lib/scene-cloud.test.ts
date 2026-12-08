import { describe, expect, it } from "vitest"
import {
  PARK,
  PARK_LIMIT,
  SceneCloud,
  ageShade,
  levelCellSize,
  levelCode,
  mergeRanges,
} from "./scene-cloud"
import {
  SCENE_FINE_LOD,
  SCENE_FLAG_DELETE_CHUNK,
  SCENE_FLAG_REPLACE_ALL,
  parseSceneChunk,
  type SceneChunk,
  type SceneChunkLod,
} from "./scene-protocol"

function mk({
  key = [0, 0, 0] as [number, number, number],
  n = 0,
  version = 1,
  epoch = 1,
  flags = 0,
  lod = 0 as SceneChunkLod,
  sub = 0,
  seen = 10,
  start = 0,
}: {
  key?: [number, number, number]
  n?: number
  version?: number
  epoch?: number
  flags?: number
  lod?: SceneChunkLod
  sub?: number
  seen?: number
  start?: number
} = {}): SceneChunk {
  const idx = new Uint16Array(n)
  const rgb = new Uint8Array(n * 3)
  for (let i = 0; i < n; i++) {
    idx[i] = start + i
    rgb[i * 3] = 200
    rgb[i * 3 + 1] = 100
    rgb[i * 3 + 2] = 50
  }
  return {
    epoch,
    flags,
    replaceAll: (flags & SCENE_FLAG_REPLACE_ALL) !== 0,
    deleteChunk: (flags & SCENE_FLAG_DELETE_CHUNK) !== 0,
    cx: key[0],
    cy: key[1],
    cz: key[2],
    lod,
    sub,
    version,
    count: n,
    idx,
    rgb,
    seen: new Uint16Array(n).fill(seen),
  }
}

/** Live points in the draw range. */
function live(cloud: SceneCloud): number {
  let count = 0
  for (let i = 0; i < cloud.used; i++) if (cloud.positions[i * 3] < PARK_LIMIT) count++
  return count
}

describe("SceneCloud", () => {
  it("places cells at their voxel centres with colors and seen times", () => {
    const cloud = new SceneCloud(1000)
    // idx 1 is x=1; idx 32 is y=1; idx 1024 is z=1 at LOD 0.
    const c = mk({ key: [1, -1, 0], n: 0 })
    const idx = Uint16Array.from([1, 32, 1024])
    const chunk = {
      ...c,
      count: 3,
      idx,
      rgb: Uint8Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9]),
      seen: Uint16Array.from([4, 5, 6]),
    }
    expect(cloud.apply(chunk)).toBe(true)
    expect(cloud.count).toBe(3)
    const p = Array.from(cloud.positions.slice(0, 9))
    const expected = [
      0.64 + 0.03,
      -0.64 + 0.01,
      0.01,
      0.64 + 0.01,
      -0.64 + 0.03,
      0.01,
      0.64 + 0.01,
      -0.64 + 0.01,
      0.03,
    ]
    p.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 5))
    expect(Array.from(cloud.colors.slice(0, 9))).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9])
    expect(Array.from(cloud.seen.slice(0, 3))).toEqual([4, 5, 6])
    expect(cloud.latestSeen).toBe(6)
  })

  it("reads LOD 1 cells as 4 cm and decodes straight from the wire", () => {
    const buf = new ArrayBuffer(28 + 7)
    const v = new DataView(buf)
    ;[0x53, 0x43, 0x4e, 0x31].forEach((b, i) => v.setUint8(i, b))
    v.setUint32(4, 3, true)
    v.setUint8(18, 1)
    v.setUint32(20, 1, true)
    v.setUint32(24, 1, true)
    v.setUint16(28, 1 + 16, true) // x=1, y=1 at 16 cells a side
    const cloud = new SceneCloud(100)
    cloud.apply(parseSceneChunk(buf)!)
    expect(cloud.cellSize).toBeCloseTo(0.04)
    expect(cloud.positions[0]).toBeCloseTo(0.06)
    expect(cloud.positions[1]).toBeCloseTo(0.06)
    expect(cloud.positions[2]).toBeCloseTo(0.02)
  })

  it("rewrites a chunk in place and parks the cells it lost", () => {
    const cloud = new SceneCloud(1000)
    cloud.apply(mk({ n: 50 }))
    cloud.takeDirty()
    const used = cloud.used
    cloud.apply(mk({ n: 20, version: 2 }))
    expect(cloud.used).toBe(used)
    expect(cloud.count).toBe(20)
    expect(live(cloud)).toBe(20)
    expect(cloud.positions[20 * 3]).toBe(PARK)
    expect(cloud.takeDirty()).toEqual({ full: false, ranges: [[0, 50]] })
  })

  it("ignores repeated and older versions of the same chunk", () => {
    const cloud = new SceneCloud(1000)
    cloud.apply(mk({ n: 5, version: 3 }))
    expect(cloud.apply(mk({ n: 9, version: 3 }))).toBe(false)
    expect(cloud.apply(mk({ n: 9, version: 2 }))).toBe(false)
    expect(cloud.count).toBe(5)
    // Another LOD of the same chunk always replaces it.
    expect(cloud.apply(mk({ n: 9, version: 1, lod: 1 }))).toBe(true)
    expect(cloud.count).toBe(9)
  })

  it("moves a chunk that outgrows its slot and reuses the hole", () => {
    const cloud = new SceneCloud(10_000)
    cloud.apply(mk({ key: [0, 0, 0], n: 10 }))
    cloud.apply(mk({ key: [1, 0, 0], n: 10 }))
    const usedBefore = cloud.used
    cloud.apply(mk({ key: [0, 0, 0], n: 500, version: 2 }))
    expect(cloud.used).toBeGreaterThan(usedBefore)
    expect(live(cloud)).toBe(510)
    // A small new chunk lands in the hole the first one left.
    const usedNow = cloud.used
    cloud.apply(mk({ key: [2, 0, 0], n: 10 }))
    expect(cloud.used).toBe(usedNow)
    expect(live(cloud)).toBe(520)
  })

  it("deletes chunks, and an empty chunk means the chunk is now empty", () => {
    const cloud = new SceneCloud(1000)
    cloud.apply(mk({ key: [0, 0, 0], n: 10 }))
    cloud.apply(mk({ key: [1, 0, 0], n: 10 }))
    cloud.apply(mk({ key: [0, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 2 }))
    expect(cloud.chunkCount).toBe(1)
    expect(live(cloud)).toBe(10)
    cloud.apply(mk({ key: [1, 0, 0], n: 0, version: 2 }))
    expect(cloud.chunkCount).toBe(0)
    expect(cloud.count).toBe(0)
    expect(cloud.used).toBe(0)
  })

  it("applies deletes whatever their version", () => {
    const cloud = new SceneCloud(1000)
    cloud.apply(mk({ key: [0, 0, 0], n: 10, version: 9 }))
    const del = mk({ key: [0, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 0 })
    expect(cloud.apply(del)).toBe(true)
    expect(cloud.count).toBe(0)
  })

  it("holds fine octants beside their chunk's coarse cells", () => {
    const cloud = new SceneCloud(10_000)
    cloud.apply(mk({ key: [1, 0, 0], n: 10 }))
    // Octant 3 (+x, +y) of chunk (1, 0, 0): 1 cm cells, 0.32 m on a side.
    expect(cloud.apply(mk({ key: [1, 0, 0], lod: SCENE_FINE_LOD, sub: 3, n: 4 }))).toBe(true)
    expect(cloud.apply(mk({ key: [1, 0, 0], lod: SCENE_FINE_LOD, sub: 4, n: 2 }))).toBe(true)
    expect(cloud.count).toBe(16)
    expect(cloud.fineCount).toBe(6)
    expect(cloud.chunkCount).toBe(3)
    // A fine point sits in its octant, at 1 cm cells.
    const i = Array.from(cloud.levels.slice(0, cloud.used)).indexOf(levelCode(SCENE_FINE_LOD))
    expect(i).toBeGreaterThanOrEqual(0)
    const at = Array.from(cloud.positions.slice(i * 3, i * 3 + 3))
    const expected = [0.64 + 0.32 + 0.005, 0.32 + 0.005, 0.005]
    at.forEach((v, k) => expect(v).toBeCloseTo(expected[k], 5))
    // The coarse cells keep their 2 cm size.
    expect(cloud.cellSize).toBeCloseTo(0.02)
    expect(levelCellSize(levelCode(SCENE_FINE_LOD))).toBeCloseTo(0.01)
    expect(levelCellSize(levelCode(0))).toBeCloseTo(0.02)
    expect(levelCellSize(levelCode(1))).toBeCloseTo(0.04)
    // A new coarse version keeps the octants.
    cloud.apply(mk({ key: [1, 0, 0], n: 8, version: 2 }))
    expect(cloud.fineCount).toBe(6)
    // An empty octant drops that octant only.
    cloud.apply(mk({ key: [1, 0, 0], lod: SCENE_FINE_LOD, sub: 4, n: 0, version: 2 }))
    expect(cloud.fineCount).toBe(4)
    expect(cloud.count).toBe(12)
    // A coarse delete drops the whole chunk, octants included.
    cloud.apply(mk({ key: [1, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 3 }))
    expect(cloud.count).toBe(0)
    expect(cloud.fineCount).toBe(0)
    expect(cloud.chunkCount).toBe(0)
  })

  it("clears on replace-all, on the clear message and on a new epoch", () => {
    const cloud = new SceneCloud(1000)
    cloud.apply(mk({ key: [0, 0, 0], n: 10 }))
    cloud.apply(mk({ key: [1, 0, 0], n: 10, flags: SCENE_FLAG_REPLACE_ALL }))
    expect(cloud.chunkCount).toBe(1)
    cloud.apply(mk({ flags: SCENE_FLAG_REPLACE_ALL | SCENE_FLAG_DELETE_CHUNK }))
    expect(cloud.chunkCount).toBe(0)
    cloud.apply(mk({ key: [0, 0, 0], n: 10 }))
    cloud.apply(mk({ key: [5, 0, 0], n: 4, epoch: 2 }))
    expect(cloud.epoch).toBe(2)
    expect(cloud.chunkCount).toBe(1)
    expect(cloud.count).toBe(4)
    expect(cloud.takeDirty().full).toBe(true)
  })

  it("compacts holes instead of growing past the budget", () => {
    const cloud = new SceneCloud(512)
    for (let i = 0; i < 4; i++) cloud.apply(mk({ key: [i, 0, 0], n: 100 }))
    expect(cloud.used).toBe(512) // 4 slots of 128
    cloud.apply(mk({ key: [0, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 2 }))
    cloud.apply(mk({ key: [2, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 2 }))
    cloud.takeDirty()
    // 256 free in two holes of 128: a 200-point chunk (a 256 slot) needs a compaction.
    expect(cloud.apply(mk({ key: [9, 0, 0], n: 200 }))).toBe(true)
    expect(cloud.takeDirty().full).toBe(true)
    expect(live(cloud)).toBe(400)
    expect(cloud.dropped).toBe(0)
  })

  it("drops the chunks farthest from the focus when the budget is full", () => {
    const cloud = new SceneCloud(320)
    cloud.setFocus([0, 0, 0])
    cloud.apply(mk({ key: [0, 0, 0], n: 100 }))
    cloud.apply(mk({ key: [10, 0, 0], n: 100 }))
    // Near the focus: the far chunk makes way.
    expect(cloud.apply(mk({ key: [1, 0, 0], n: 100 }))).toBe(true)
    expect(cloud.chunkCount).toBe(2)
    expect(cloud.dropped).toBe(100)
    // Farther than everything held: the new chunk is the one dropped.
    expect(cloud.apply(mk({ key: [50, 0, 0], n: 100 }))).toBe(false)
    expect(cloud.dropped).toBe(200)
    expect(cloud.count).toBe(200)
  })

  it("picks the nearest point along a ray", () => {
    const cloud = new SceneCloud(100)
    // Two cells on the x axis line at y=z=0.01: x=0.01 and x=0.21.
    const c = mk({})
    cloud.apply({
      ...c,
      count: 2,
      idx: Uint16Array.from([0, 10]),
      rgb: new Uint8Array(6),
      seen: new Uint16Array(2),
    })
    const hit = cloud.pick([-1, 0.01, 0.01], [1, 0, 0])
    expect(hit?.index).toBe(0)
    expect(hit?.distance).toBeCloseTo(1.01)
    expect(cloud.pick([-1, 0.5, 0.01], [1, 0, 0])).toBeNull()
    expect(cloud.pick([1, 0.01, 0.01], [1, 0, 0])).toBeNull()
    expect(cloud.neighbours([0.01, 0.01, 0.01], 0.05).length).toBe(3)
  })

  it("tells listeners about changes and estimates the session clock", () => {
    let now = 1000
    const cloud = new SceneCloud(100, () => now)
    let calls = 0
    cloud.subscribe(() => calls++)
    cloud.apply(mk({ n: 3, seen: 40 }))
    expect(calls).toBe(1)
    now += 2500
    expect(cloud.sessionNow()).toBeCloseTo(42.5)
  })

  it("follows the server's session clock once it reports one", () => {
    let now = 1000
    const cloud = new SceneCloud(100, () => now)
    cloud.apply(mk({ n: 3, seen: 40 }))
    // Nothing new is fused for a while: the server's clock keeps going.
    cloud.syncSession(100)
    now += 1500
    expect(cloud.sessionNow()).toBeCloseTo(101.5)
    cloud.syncSession(null)
    expect(cloud.sessionNow()).toBeCloseTo(101.5)
    cloud.clear()
    expect(cloud.sessionNow()).toBe(0)
  })
})

describe("mergeRanges", () => {
  it("sorts, merges touching ranges and drops empty ones", () => {
    expect(
      mergeRanges([
        [10, 20],
        [0, 5],
        [5, 8],
        [15, 30],
        [40, 40],
      ])
    ).toEqual([
      [0, 8],
      [10, 30],
    ])
  })
})

describe("ageShade", () => {
  it("keeps fresh points bright and dims old ones to the floor", () => {
    expect(ageShade(0)).toBe(1)
    expect(ageShade(3)).toBe(1)
    expect(ageShade(90)).toBeLessThan(1)
    expect(ageShade(90)).toBeGreaterThan(0.35)
    expect(ageShade(1000)).toBeCloseTo(0.35)
  })
})
