import { describe, expect, it } from "vitest"
import {
  DEFAULT_LIDAR_SETTINGS,
  floorAboveBase,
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
    expect(f.receivedAt).toBe(123)
  })

  it("rejects short or foreign messages", () => {
    const buf = plainFrame(1, POINTS, [1, 2, 3])
    expect(parseLidarFrame(buf.slice(0, buf.byteLength - 1))).toBeNull()
    expect(parseLidarFrame(new ArrayBuffer(8))).toBeNull()
    const map = new ArrayBuffer(16)
    new DataView(map).setUint32(0, 0x314d444c, true) // "LDM1"
    expect(parseLidarFrame(map)).toBeNull()
  })

  it("colors points by height or reflectivity", () => {
    const cloud = new LidarCloud()
    cloud.add(parseLidarFrame(plainFrame(1, POINTS, [0, 0, 200]), 1000)!)
    const empty = () => new Float32Array(0)
    const byHeight = cloud.fill(DEFAULT_LIDAR_SETTINGS, empty(), empty())
    expect(byHeight.count).toBe(3)
    const byRefl = cloud.fill(
      { ...DEFAULT_LIDAR_SETTINGS, colorBy: "reflectivity" },
      empty(),
      empty()
    )
    // Dull points are grey; the shiny one is brighter.
    expect(byRefl.colors[0]).toBe(byRefl.colors[3])
    expect(byRefl.colors[6]).toBeGreaterThan(byRefl.colors[0])
    expect(Array.from(byHeight.colors.slice(0, 3))).not.toEqual(
      Array.from(byRefl.colors.slice(0, 3))
    )
  })
})

describe("lidar status and settings", () => {
  it("reads the status message", () => {
    const status = parseLidarStatus({ type: "status", state: "streaming", pointsPerSecond: 1000 })!
    expect(status.state).toBe("streaming")
    expect(status.pointsPerSecond).toBe(1000)
    expect(status.mount).toBeNull()
    expect(parseLidarStatus({ type: "pose" })).toBeNull()
  })

  it("ignores settings it doesn't know", () => {
    const saved = { ...DEFAULT_LIDAR_SETTINGS, cameraColor: true } as typeof DEFAULT_LIDAR_SETTINGS
    expect(sanitizeLidarSettings(saved)).toEqual(DEFAULT_LIDAR_SETTINGS)
  })
})

describe("floorAboveBase", () => {
  it("measures the floor along the base's up axis", () => {
    // A base turned 90 degrees about z at (1, 2, -0.46), the floor 1 cm above it.
    const base = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 1, 2, -0.46, 1]
    const floor = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2, -0.45, 1]
    expect(floorAboveBase(base, floor)).toBeCloseTo(0.01, 9)
  })

  it("ignores where the floor sits along the floor itself", () => {
    const base = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    const floor = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.3, -0.2, 0.01, 1]
    expect(floorAboveBase(base, floor)).toBeCloseTo(0.01, 9)
  })
})
