import { describe, expect, it } from "vitest"
import {
  cameraColorLine,
  DEFAULT_LIDAR_SETTINGS,
  LidarCloud,
  parseLidarFrame,
  parseLidarStatus,
  sanitizeLidarSettings,
} from "./lidar"

type Point = [number, number, number]

/** The server's plain scan: "LDR1" | seq | n | int16 mm xyz | reflectivity. */
function plainFrame(seq: number, points: Point[], refl: number[]) {
  const n = points.length
  const buf = new ArrayBuffer(12 + n * 7)
  const view = new DataView(buf)
  view.setUint32(0, 0x3152444c, true)
  view.setUint32(4, seq, true)
  view.setUint32(8, n, true)
  points.forEach((p, i) =>
    p.forEach((v, k) => view.setInt16(12 + i * 6 + k * 2, Math.round(v * 1000), true))
  )
  refl.forEach((r, i) => view.setUint8(12 + n * 6 + i, r))
  return buf
}

/** A colored scan: "LDC1" | seq | n | nc | xyz | reflectivity | rgb[nc]. */
function colorFrame(seq: number, points: Point[], colors: Point[]) {
  const n = points.length
  const nc = colors.length
  const buf = new ArrayBuffer(16 + n * 7 + nc * 3)
  const view = new DataView(buf)
  view.setUint32(0, 0x3143444c, true)
  view.setUint32(4, seq, true)
  view.setUint32(8, n, true)
  view.setUint32(12, nc, true)
  points.forEach((p, i) =>
    p.forEach((v, k) => view.setInt16(16 + i * 6 + k * 2, Math.round(v * 1000), true))
  )
  points.forEach((_, i) => view.setUint8(16 + n * 6 + i, 50))
  colors.forEach((c, i) => c.forEach((v, k) => view.setUint8(16 + n * 7 + i * 3 + k, v)))
  return buf
}

const POINTS: Point[] = [
  [1.5, -2, 0.25],
  [-3, 0.01, 1],
  [0, 0, 0.5],
]

describe("lidar frames", () => {
  it("decodes a plain scan in metres", () => {
    const f = parseLidarFrame(plainFrame(4, POINTS, [10, 20, 30]), 123)!
    expect(f.seq).toBe(4)
    expect(f.count).toBe(3)
    expect(Array.from(f.positions.slice(0, 3))).toEqual([1.5, -2, 0.25].map(Math.fround))
    expect(Array.from(f.reflectivity)).toEqual([10, 20, 30])
    expect(f.colors).toBeNull()
    expect(f.colored).toBe(0)
    expect(f.receivedAt).toBe(123)
  })

  it("decodes a colored scan: the first points carry the camera colors", () => {
    const f = parseLidarFrame(
      colorFrame(9, POINTS, [
        [255, 0, 0],
        [0, 128, 255],
      ])
    )!
    expect(f.seq).toBe(9)
    expect(f.count).toBe(3)
    expect(f.colored).toBe(2)
    expect(Array.from(f.colors!)).toEqual([255, 0, 0, 0, 128, 255])
    expect(Array.from(f.positions.slice(3, 6))).toEqual([-3, 0.01, 1].map(Math.fround))
    expect(Array.from(f.reflectivity)).toEqual([50, 50, 50])
  })

  it("rejects short or foreign messages", () => {
    const buf = colorFrame(1, POINTS, [[1, 2, 3]])
    expect(parseLidarFrame(buf.slice(0, buf.byteLength - 1))).toBeNull()
    expect(parseLidarFrame(new ArrayBuffer(8))).toBeNull()
    const map = new ArrayBuffer(16)
    new DataView(map).setUint32(0, 0x314d444c, true) // "LDM1"
    expect(parseLidarFrame(map)).toBeNull()
    // More colors than points.
    const bad = colorFrame(1, POINTS, [[1, 2, 3]])
    new DataView(bad).setUint32(12, 9, true)
    expect(parseLidarFrame(bad)).toBeNull()
  })

  it("draws camera colors only while they are switched on", () => {
    const cloud = new LidarCloud()
    cloud.add(
      parseLidarFrame(
        colorFrame(1, POINTS, [
          [255, 255, 255],
          [0, 0, 0],
        ]),
        1000
      )!
    )
    const on = { ...DEFAULT_LIDAR_SETTINGS, cameraColor: true }
    const lit = cloud.fill(on, new Float32Array(0), new Float32Array(0))
    expect(lit.count).toBe(3)
    expect(Array.from(lit.colors.slice(0, 6))).toEqual([1, 1, 1, 0, 0, 0])
    // The third point has no camera color: it keeps the height color.
    const plain = cloud.fill(DEFAULT_LIDAR_SETTINGS, new Float32Array(0), new Float32Array(0))
    expect(Array.from(lit.colors.slice(6, 9))).toEqual(Array.from(plain.colors.slice(6, 9)))
    expect(Array.from(plain.colors.slice(0, 3))).not.toEqual([1, 1, 1])
  })
})

describe("camera color status", () => {
  it("reads the color status and keeps it off for viewers who didn't ask", () => {
    const base = { type: "status", state: "streaming", pointsPerSecond: 1000 }
    expect(parseLidarStatus(base)!.color).toBeNull()
    expect(
      parseLidarStatus({ ...base, color: { state: "unavailable", message: "Start Teleop." } })!
        .color
    ).toEqual({ state: "unavailable", message: "Start Teleop." })
    expect(parseLidarStatus({ ...base, color: { state: "odd" } })!.color).toEqual({
      state: "waiting",
      message: null,
    })
  })

  it("says how coloring is going in one line", () => {
    expect(cameraColorLine(null).tone).toBe("wait")
    expect(cameraColorLine({ state: "live", message: null })).toEqual({ text: "Live", tone: "ok" })
    expect(cameraColorLine({ state: "unavailable", message: "No overhead camera." })).toEqual({
      text: "No overhead camera.",
      tone: "bad",
    })
  })

  it("keeps the switch off unless saved on", () => {
    expect(sanitizeLidarSettings({}).cameraColor).toBe(false)
    expect(sanitizeLidarSettings({ cameraColor: true }).cameraColor).toBe(true)
  })
})
