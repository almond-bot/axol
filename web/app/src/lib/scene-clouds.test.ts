import { inflateSync } from "node:zlib"
import { describe, expect, it } from "vitest"
import type { CloudVideo, VideoImage } from "./cloud-video"
import {
  CLOUD_STALE_MS,
  decodeCloudDepth,
  isCloudMessage,
  LiveClouds,
  parseCloud,
} from "./scene-clouds"

// From almond_axol.scene.clouds.encode_cloud: epoch 3, seq 7, t 12.5, slot
// left_arm, a 6 x 4 grid at 1 m with K = (5, 5, 2.5, 1.5), no depth at
// (x 2, y 1), 1.002 m at (1, 2), 1.5 m at (5, 3) and 4 m at (0, 3), the
// camera at (0.1, -0.2, 1.25), an 8-byte stand-in JPEG of 12 x 8.
const CLOUD_B64 =
  "TFBDMgMAAAAHAAAAAAAAAAAAAAAAAClABgAEAAwACAAAAKBAAACgQAAAIEAAAMA/AACAPwAAAAAAAAAAzczMPQAAAAAAAIA/AAAAAM3MTL4AAAAAAAAAAAAAgD8AAKA/bGVmdF9hcm0AAAAAAAAAACcAAAAIAAAAeAG7wAAB5y8AaZYz5xkY7txnYWCYxQ4VZwczQCQrK1CICQDiTwaX/9hKUEVH/9k="
// The same depth from slot overhead (seq 8, t 12.6) with no image and the
// lens block of the ZED X Mini in tests/test_scene_live.py (left eye at
// HD1200), as the hub sends it to a page that colors it from the video.
const VIDEO_B64 =
  "TFBDMgMAAAAIAAAAAQAAADMzMzMzMylABgAEAAAAAAAAAKBAAACgQAAAIEAAAMA/AACAPwAAAAAAAAAAzczMPQAAAAAAAIA/AAAAAM3MTL4AAAAAAAAAAAAAgD8AAKA/b3ZlcmhlYWQAAAAAAAAAACcAAAAAAAAAAADwRAAAlkTNvDdESLE3RI/CbESkwBdEnwLgPUZfgT1yM1y5rMUnuZzEIL3izO89sHLoPRlzV72h/38/QtToOvbAOrv0aui62/9/PzWhkDq+4To7c/ePurL/fz+1bXxAeAG7wAAB5y8AaZYz5xkY7txnYWCYxQ4VZwczQCQrK1CICQDiTwaX"

function bytes(b64: string): ArrayBuffer {
  const raw = Buffer.from(b64, "base64")
  return raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer
}

const unzip = async (data: Uint8Array) => new Uint8Array(inflateSync(data))

/** The same cloud with another seq, epoch and slot. */
function variant(seq: number, epoch = 3, slot = "left_arm"): ArrayBuffer {
  const buf = bytes(CLOUD_B64)
  const v = new DataView(buf)
  v.setUint32(4, epoch, true)
  v.setUint32(8, seq, true)
  const name = new Uint8Array(buf, 96, 16)
  name.fill(0)
  name.set(new TextEncoder().encode(slot))
  return buf
}

describe("live point cloud protocol", () => {
  it("tells clouds from other messages", () => {
    expect(isCloudMessage(bytes(CLOUD_B64))).toBe(true)
    expect(isCloudMessage(new TextEncoder().encode("LVF1....").buffer)).toBe(false)
    expect(isCloudMessage(new ArrayBuffer(2))).toBe(false)
  })

  it("decodes a cloud as the server wrote it", async () => {
    const frame = await parseCloud(bytes(CLOUD_B64), unzip)
    expect(frame).not.toBeNull()
    if (!frame) return
    expect([frame.epoch, frame.seq, frame.t, frame.slot]).toEqual([3, 7, 12.5, "left_arm"])
    expect([frame.width, frame.height, frame.imageWidth, frame.imageHeight]).toEqual([6, 4, 12, 8])
    expect(frame.K).toEqual([5, 5, 2.5, 1.5])
    expect(frame.m[3]).toBeCloseTo(0.1)
    expect(frame.m[7]).toBeCloseTo(-0.2)
    expect(frame.m[11]).toBeCloseTo(1.25)
    expect(frame.depth[0]).toBeCloseTo(1)
    expect(frame.depth[1 * 6 + 2]).toBe(0)
    expect(frame.depth[2 * 6 + 1]).toBeCloseTo(1.002)
    expect(frame.depth[3 * 6 + 5]).toBeCloseTo(1.5, 2)
    expect(frame.depth[3 * 6 + 0]).toBeCloseTo(4, 3)
    expect(frame.image!.size).toBe(8)
    expect(frame.image!.type).toBe("image/jpeg")
    expect(frame.lens).toBeNull()
  })

  it("decodes a cloud without an image, with its lens", async () => {
    const frame = await parseCloud(bytes(VIDEO_B64), unzip)
    expect(frame).not.toBeNull()
    if (!frame) return
    expect([frame.seq, frame.slot, frame.image]).toEqual([8, "overhead", null])
    expect([frame.imageWidth, frame.imageHeight]).toEqual([0, 0])
    const lens = frame.lens!
    expect([lens.width, lens.height]).toEqual([1920, 1200])
    expect(lens.K[0]).toBeCloseTo(734.95, 2)
    expect(lens.K[3]).toBeCloseTo(607.01, 2)
    expect(lens.dist[0]).toBeCloseTo(0.10938, 5)
    expect(lens.dist[7]).toBeCloseTo(-0.0526, 5)
    expect(lens.R[0]).toBeCloseTo(0.999994, 6)
    expect(lens.R[1]).toBeCloseTo(0.001776, 6)
    expect(lens.maxR2).toBeCloseTo(3.9442, 4)
    expect(frame.depth[1 * 6 + 2]).toBe(0)
    expect(frame.depth[3 * 6 + 0]).toBeCloseTo(4, 3)
  })

  it("undoes the depth code: zigzag, running sums and the far steps", () => {
    // Steps 1000 (1 m) everywhere, 1750 (4 m) at the last cell, 0 (none) at
    // the first: residuals before zigzag 0, 1000 (first row) ...
    const w = 3
    const h = 2
    const q = [0, 1000, 1000, 1000, 1000, 1750]
    const res = new Int32Array(w * h)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const at = (yy: number, xx: number) => (yy < 0 || xx < 0 ? 0 : q[yy * w + xx])
        res[y * w + x] = at(y, x) - at(y, x - 1) - at(y - 1, x) + at(y - 1, x - 1)
      }
    const bytes = new Uint8Array(2 * w * h)
    res.forEach((r, i) => {
      const z = ((r << 1) ^ (r >> 31)) & 0xffff
      bytes[i] = z & 0xff
      bytes[w * h + i] = z >> 8
    })
    const depth = decodeCloudDepth(bytes, w, h)
    expect(Array.from(depth.slice(0, 5))).toEqual([0, 1, 1, 1, 1])
    expect(depth[5]).toBeCloseTo(4, 6)
    expect(() => decodeCloudDepth(bytes.subarray(1), w, h)).toThrow()
  })

  it("rejects a truncated cloud", async () => {
    expect(await parseCloud(bytes(CLOUD_B64).slice(0, 130), unzip)).toBeNull()
    expect(await parseCloud(bytes(VIDEO_B64).slice(0, 180), unzip)).toBeNull()
  })

  it("rejects a cloud with neither an image nor a lens", async () => {
    const buf = bytes(VIDEO_B64)
    new DataView(buf).setUint32(12, 0, true)
    expect(await parseCloud(buf, unzip)).toBeNull()
  })
})

describe("LiveClouds", () => {
  function store(now = { t: 0 }) {
    const closed: number[] = []
    let n = 0
    const clouds = new LiveClouds({
      inflate: unzip,
      video: null,
      now: () => now.t,
      decode: async () => {
        const id = ++n
        return { close: () => closed.push(id), id } as unknown as ImageBitmap
      },
    })
    return { clouds, closed, now }
  }

  it("keeps each camera's newest cloud and frees the images it replaces", async () => {
    const { clouds, closed } = store()
    await clouds.accept(variant(1))
    await clouds.accept(variant(2, 3, "overhead"))
    await clouds.accept(variant(3))
    expect([...clouds.clouds.keys()].sort()).toEqual(["left_arm", "overhead"])
    expect(clouds.clouds.get("left_arm")!.frame.seq).toBe(3)
    expect(closed).toEqual([1])
    // An older frame arriving late is dropped.
    await clouds.accept(variant(2))
    expect(clouds.clouds.get("left_arm")!.frame.seq).toBe(3)
    expect(closed).toEqual([1, 4])
  })

  it("starts over on another epoch and on a clear", async () => {
    const { clouds } = store()
    await clouds.accept(variant(5))
    clouds.setEpoch(3)
    expect(clouds.clouds.size).toBe(1)
    clouds.setEpoch(4)
    expect(clouds.clouds.size).toBe(0)
    await clouds.accept(variant(1, 4))
    expect(clouds.clouds.size).toBe(1)
    // A cloud still decoding when the clear comes is dropped.
    const late = clouds.accept(variant(2, 4, "overhead"))
    clouds.clear()
    await late
    expect(clouds.clouds.size).toBe(0)
  })

  it("calls a camera stale a while after its last cloud", async () => {
    const { clouds, now } = store()
    await clouds.accept(variant(1))
    expect(clouds.fresh("left_arm")).toBe(true)
    now.t = CLOUD_STALE_MS + 1
    expect(clouds.fresh("left_arm")).toBe(false)
    expect(clouds.fresh("overhead")).toBe(false)
  })
})

describe("LiveClouds colored from the video", () => {
  function fakeVideo(frames: Map<number, VideoImage | null>) {
    const seen: [string, number][] = []
    const asked: [string, number][] = []
    const video = {
      saw: (slot: string, t: number) => seen.push([slot, t]),
      match: async (slot: string, t: number) => {
        asked.push([slot, t])
        return frames.get(Math.round(t * 10)) ?? null
      },
      subscribe: () => () => {},
      slots: () => ["overhead"],
    } as unknown as CloudVideo
    return { video, seen, asked }
  }

  it("draws a cloud without an image with the video frame of its exposure", async () => {
    const frame = { close: () => {}, width: 1920, height: 1200 }
    const { video, seen, asked } = fakeVideo(new Map([[126, frame]]))
    const clouds = new LiveClouds({ inflate: unzip, video, decode: async () => image() })
    await clouds.accept(bytes(VIDEO_B64))
    expect(seen).toEqual([["overhead", 12.6]])
    expect(asked).toEqual([["overhead", 12.6]])
    const held = clouds.clouds.get("overhead")!
    expect(held.fromVideo).toBe(true)
    expect(held.image).toBe(frame)
    // A cloud with its JPEG is drawn from the JPEG; it has no lens.
    await clouds.accept(bytes(CLOUD_B64))
    expect(clouds.clouds.get("left_arm")!.fromVideo).toBe(false)
    expect(seen.length).toBe(1)
  })

  it("never draws a cloud it couldn't color", async () => {
    const { video } = fakeVideo(new Map())
    const clouds = new LiveClouds({ inflate: unzip, video })
    await clouds.accept(bytes(VIDEO_B64))
    expect(clouds.clouds.size).toBe(0)
    // Without the video at all, the same.
    const none = new LiveClouds({ inflate: unzip, video: null })
    await none.accept(bytes(VIDEO_B64))
    expect(none.clouds.size).toBe(0)
  })

  it("doesn't let one camera's wait hold up another's", async () => {
    let release: (img: VideoImage | null) => void = () => {}
    const video = {
      saw: () => {},
      match: () => new Promise<VideoImage | null>((r) => (release = r)),
      subscribe: () => () => {},
      slots: () => [],
    } as unknown as CloudVideo
    const clouds = new LiveClouds({ inflate: unzip, video, decode: async () => image() })
    const waiting = clouds.accept(bytes(VIDEO_B64))
    await clouds.accept(bytes(CLOUD_B64))
    expect([...clouds.clouds.keys()]).toEqual(["left_arm"])
    release({ close: () => {}, width: 1, height: 1 })
    await waiting
    expect([...clouds.clouds.keys()].sort()).toEqual(["left_arm", "overhead"])
  })
})

function image(): ImageBitmap {
  return { close: () => {} } as unknown as ImageBitmap
}
