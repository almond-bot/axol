import { inflateSync } from "node:zlib"
import { describe, expect, it } from "vitest"
import { CLOUD_STALE_MS, isCloudMessage, LiveClouds, parseCloud } from "./scene-clouds"

// From almond_axol.scene.clouds.encode_cloud: epoch 3, seq 7, t 12.5, slot
// left_arm, a 6 x 4 grid at 1 m with K = (5, 5, 2.5, 1.5), no depth at
// (x 2, y 1), 1.002 m at (1, 2) and 1.5 m at (5, 3), the camera at
// (0.1, -0.2, 1.25), an 8-byte stand-in JPEG of 12 x 8.
const CLOUD_B64 =
  "TFBDMQMAAAAHAAAAAAAAAAAAAAAAAClABgAEAAwACAAAAKBAAACgQAAAIEAAAMA/AACAPwAAAAAAAAAAzczMPQAAAAAAAIA/AAAAAM3MTL4AAAAAAAAAAAAAgD8AAKA/bGVmdF9hcm0AAAAAAAAAACEAAAAIAAAAeAF7wcyAAiT+vICKMDE8Y5b4A5H8958JzPjCCACi7Qfe/9hKUEVH/9k="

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
    expect(frame.depth[3 * 6 + 5]).toBeCloseTo(1.5)
    expect(frame.image.size).toBe(8)
    expect(frame.image.type).toBe("image/jpeg")
  })

  it("rejects a truncated cloud", async () => {
    expect(await parseCloud(bytes(CLOUD_B64).slice(0, 130), unzip)).toBeNull()
  })
})

describe("LiveClouds", () => {
  function store(now = { t: 0 }) {
    const closed: number[] = []
    let n = 0
    const clouds = new LiveClouds({
      inflate: unzip,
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
