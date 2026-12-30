import { describe, expect, it } from "vitest"
import { RANGE_AZ, RangeImage, rangeBin } from "./live-range"
import { PARK } from "./scene-cloud"

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
// Column-major: points moved by (-1, 0, 0), as when the lidar sits at x = 1.
const SHIFTED = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 1]

describe("RangeImage", () => {
  it("hides a map point the lidar sees past, and keeps one behind a return", () => {
    const image = new RangeImage()
    image.reset()
    // A wall 5 m ahead.
    image.add(new Float32Array([5, 0, 0, PARK, PARK, PARK]), 2, IDENTITY)
    image.finish()
    expect(image.filled).toBe(1)
    // Something the map had 2 m ahead: gone now.
    expect(image.seesPast([2, 0, 0])).toBe(true)
    // On the wall, or behind it: kept.
    expect(image.seesPast([4.9, 0, 0])).toBe(false)
    expect(image.seesPast([7, 0, 0])).toBe(false)
    // A direction with no return says nothing.
    expect(image.seesPast([0, 2, 0])).toBe(false)
  })

  it("keeps the nearest return of a bin and its neighbours", () => {
    const image = new RangeImage()
    image.reset()
    const step = (2 * Math.PI) / RANGE_AZ
    // A far wall, and an edge 1 m away one bin over.
    const a = 0.5 * step
    const b = 1.5 * step
    image.add(
      new Float32Array([8 * Math.cos(a), 8 * Math.sin(a), 0, Math.cos(b), Math.sin(b), 0]),
      2,
      IDENTITY
    )
    image.finish()
    expect(rangeBin(Math.cos(a), Math.sin(a), 0)).not.toBe(rangeBin(Math.cos(b), Math.sin(b), 0))
    // A map point 3 m out next to the edge stays.
    expect(image.seesPast([3 * Math.cos(a), 3 * Math.sin(a), 0])).toBe(false)
  })

  it("places points in the lidar's frame, and skips the robot itself", () => {
    const image = new RangeImage()
    image.reset()
    image.add(new Float32Array([6, 0, 0, 1.1, 0, 0]), 2, SHIFTED)
    image.finish()
    expect(image.seesPast([2, 0, 0])).toBe(true)
    image.reset()
    expect(image.filled).toBe(0)
    expect(image.seesPast([2, 0, 0])).toBe(false)
  })
})
