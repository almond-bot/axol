import { describe, expect, it } from "vitest"
import {
  PARK,
  PARK_LIMIT,
  SceneCloud,
  ageShade,
  AGE_SHADE_FLOOR,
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
import {
  MAX_GRADIENT,
  SurfaceModel,
  surfaceFit,
  type SurfaceFitter,
  type SurfaceJob,
  type SurfaceResult,
} from "./scene-surface"

/** A fitter that answers only when the test says, like a worker. */
class LaterFitter implements SurfaceFitter {
  onResults: ((results: SurfaceResult[]) => void) | null = null
  jobs: SurfaceJob[] = []
  removed: string[] = []
  cleared = 0
  disposed = 0
  readonly pending = 0
  put(job: SurfaceJob) {
    this.jobs.push(job)
  }
  remove(key: string) {
    this.removed.push(key)
  }
  clear() {
    this.cleared += 1
  }
  take(): SurfaceResult[] {
    return []
  }
  dispose() {
    this.disposed += 1
  }
  /** Answer `job` with one normal, snap (cells), color and gradient for every cell. */
  answer(
    job: SurfaceJob,
    normal: [number, number, number],
    snap: number,
    rgb: [number, number, number],
    gradient: [number, number, number] = [0, 0, 0]
  ) {
    const count = job.idx.length
    const fit = surfaceFit(count)
    for (let i = 0; i < count; i++) {
      fit.normals.set([...normal, snap], i * 4)
      fit.rgb.set(rgb, i * 3)
      fit.gradients.set(gradient, i * 3)
    }
    this.onResults?.([{ key: job.key, seq: job.seq, count, ...fit }])
  }
}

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
    const cloud = new SceneCloud(1000, undefined, new LaterFitter())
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

  it("shows a new chunk's raw cells until its surfaces arrive", () => {
    const fitter = new LaterFitter()
    const cloud = new SceneCloud(1000, undefined, fitter)
    let changes = 0
    cloud.subscribe(() => changes++)
    cloud.apply(mk({ key: [1, 0, 0], n: 3 }))
    const [job] = fitter.jobs
    expect(job).toMatchObject({ key: "1,0,0", lod: 0, block: [1, 0, 0], side: 32 })
    expect(cloud.positions[2]).toBeCloseTo(0.01)
    expect(Array.from(cloud.normals.slice(0, 3))).toEqual([0, 0, 0])
    cloud.takeDirty()
    const before = changes
    fitter.answer(job, [0, 0, 1], 0.25, [9, 8, 7], [0, MAX_GRADIENT, 0])
    expect(changes).toBe(before + 1)
    // A quarter cell along +z, the normal at full scale, colors and gradients.
    expect(cloud.positions[2]).toBeCloseTo(0.015)
    expect(Array.from(cloud.normals.slice(0, 3))).toEqual([0, 0, 127])
    expect(Array.from(cloud.colors.slice(0, 3))).toEqual([9, 8, 7])
    expect(Array.from(cloud.gradients.slice(0, 3))).toEqual([0, 127, 0])
    expect(cloud.takeDirty()).toEqual({ full: false, ranges: [[0, 3]] })
  })

  it("keeps a changed chunk's last surfaces until the new ones arrive", () => {
    const fitter = new LaterFitter()
    const cloud = new SceneCloud(1000, undefined, fitter)
    cloud.apply(mk({ n: 10 }))
    fitter.answer(fitter.jobs[0], [1, 0, 0], 0, [1, 1, 1])
    cloud.apply(mk({ n: 4, version: 2, seen: 20 }))
    cloud.apply(mk({ n: 6, version: 3, seen: 30 }))
    // Still the first fit, all ten cells.
    expect(live(cloud)).toBe(10)
    expect(cloud.count).toBe(6)
    expect(cloud.normals[0]).toBe(127)
    expect(cloud.seen[0]).toBe(10)
    // A late answer for version 2 is dropped; version 3's shows and parks the rest.
    fitter.answer(fitter.jobs[1], [0, 1, 0], 0, [2, 2, 2])
    expect(cloud.normals[1]).toBe(0)
    fitter.answer(fitter.jobs[2], [0, 1, 0], 0, [3, 3, 3])
    expect(live(cloud)).toBe(6)
    expect(cloud.normals[1]).toBe(127)
    expect(cloud.seen[0]).toBe(30)
  })

  it("tells the fitter about removed chunks, clears and stops it", () => {
    const fitter = new LaterFitter()
    const cloud = new SceneCloud(1000, undefined, fitter)
    cloud.apply(mk({ key: [0, 0, 0], n: 10 }))
    cloud.apply(mk({ key: [0, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 2 }))
    expect(fitter.removed).toEqual(["0,0,0"])
    cloud.apply(mk({ key: [1, 0, 0], n: 10 }))
    const job = fitter.jobs.at(-1)!
    cloud.dispose()
    expect(fitter.cleared).toBeGreaterThan(0)
    expect(fitter.disposed).toBe(1)
    // An answer for a chunk from before the clear shows nothing.
    fitter.answer(job, [0, 0, 1], 0, [5, 5, 5])
    expect(live(cloud)).toBe(0)
  })

  it("carries surfaces through a compaction", () => {
    const fitter = new LaterFitter()
    const cloud = new SceneCloud(512, undefined, fitter)
    for (let i = 0; i < 4; i++) cloud.apply(mk({ key: [i, 0, 0], n: 100 }))
    fitter.answer(fitter.jobs[3], [0, 0, -1], 0, [4, 4, 4], [MAX_GRADIENT, 0, 0])
    cloud.apply(mk({ key: [0, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 2 }))
    cloud.apply(mk({ key: [2, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 2 }))
    cloud.apply(mk({ key: [9, 0, 0], n: 200 }))
    // Chunk 3 slid down from 384 to 128.
    expect(cloud.normals[128 * 3 + 2]).toBe(-127)
    expect(cloud.gradients[128 * 3]).toBe(127)
    expect(cloud.colors[128 * 3]).toBe(4)
    // An answer after the move lands at the new start.
    fitter.answer(fitter.jobs[3], [0, 1, 0], 0, [6, 6, 6])
    expect(cloud.normals[128 * 3 + 1]).toBe(127)
  })

  it("meshes fitted chunks and keeps the triangles with their points", () => {
    const fitter = new LaterFitter()
    const cloud = new SceneCloud(512, undefined, fitter, { mesh: true })
    // Triangles (not degenerate) among the indices of points [start, start + n).
    const tris = (start: number, n: number) => {
      let count = 0
      for (let i = start * 6; i < (start + n) * 6; i += 3)
        if (cloud.indices[i] !== cloud.indices[i + 1]) count++
      return count
    }
    const within = (start: number, n: number, lo: number, hi: number) =>
      cloud.indices.slice(start * 6, (start + n) * 6).every((v) => v >= lo && v < hi)
    for (let i = 0; i < 4; i++) cloud.apply(mk({ key: [i, 0, 0], n: 100 }))
    // Raw cells: no triangles, every disc shows.
    expect(tris(0, 512)).toBe(0)
    expect(cloud.meshed.every((v) => v === 0)).toBe(true)
    // A floor's fit: rows of 32 cells, joined into quads.
    fitter.answer(fitter.jobs[3], [0, 0, 1], 0, [4, 4, 4])
    const n3 = tris(384, 128)
    expect(n3).toBeGreaterThan(100)
    expect(within(384, 128, 384, 484)).toBe(true)
    expect(cloud.meshed.slice(384, 484).some((v) => v === 1)).toBe(true)
    // A compaction slides them down with their points (chunk 3: 384 to 128).
    cloud.apply(mk({ key: [0, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 2 }))
    cloud.apply(mk({ key: [2, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 2 }))
    cloud.apply(mk({ key: [9, 0, 0], n: 200 }))
    expect(tris(128, 128)).toBe(n3)
    expect(within(128, 128, 128, 228)).toBe(true)
    // A deleted chunk's triangles and hidden discs go with it.
    cloud.apply(mk({ key: [3, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK, version: 3 }))
    expect(tris(128, 128)).toBe(0)
    expect(cloud.meshed.slice(128, 256).every((v) => v === 0)).toBe(true)
    // Without mesh, no index buffer at all.
    expect(new SceneCloud(64).indices.length).toBe(0)
  })

  it("fits in this thread without a worker, and refits neighbours on settle", () => {
    const cloud = new SceneCloud(20_000, undefined, new SurfaceModel())
    // A floor at z = 0 across two chunks: 32 x 32 cells each.
    const floor = (cx: number) => {
      const c = mk({ key: [cx, 0, 0], n: 1024 })
      c.idx.forEach((_, i) => (c.idx[i] = i))
      return c
    }
    cloud.apply(floor(0))
    for (let i = 0; i < 1024; i++) expect(cloud.normals[i * 3 + 2]).not.toBe(0)
    cloud.apply(floor(1))
    // Chunk 0's edge cells were fitted without chunk 1; it waits for a refit.
    expect(cloud.pendingRefits).toBe(1)
    let rounds = 0
    while (cloud.settle(1e9)) rounds++
    expect(rounds).toBe(0)
    expect(cloud.pendingRefits).toBe(0)
    expect(Math.abs(cloud.normals[31 * 3 + 2])).toBe(127)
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
    expect(ageShade(90)).toBeGreaterThan(AGE_SHADE_FLOOR)
    expect(ageShade(1000)).toBeCloseTo(AGE_SHADE_FLOOR)
  })
})
