import { describe, expect, it } from "vitest"
import { directionOf, followHead, wrapAngle } from "./head-view"

describe("directionOf", () => {
  it("is zero straight ahead, and positive to the left and up", () => {
    expect(directionOf(0, 0, -1).yaw).toBeCloseTo(0)
    expect(directionOf(-1, 0, -1).yaw).toBeCloseTo(Math.PI / 4)
    expect(directionOf(0, 1, -1).pitch).toBeCloseTo(Math.PI / 4)
  })
})

describe("wrapAngle", () => {
  it("keeps angles within half a turn", () => {
    expect(wrapAngle(1.5 * Math.PI)).toBeCloseTo(-0.5 * Math.PI)
    expect(wrapAngle(0.3)).toBeCloseTo(0.3)
  })
})

describe("followHead", () => {
  it("closes in on the reading and never passes it", () => {
    let shown = { pan: 0, tilt: 0 }
    for (let i = 0; i < 60; i++) {
      shown = followHead(shown, { pan: 0.5, tilt: -0.2 }, 1 / 72)
      expect(shown.pan).toBeLessThanOrEqual(0.5)
    }
    expect(shown.pan).toBeCloseTo(0.5, 3)
    expect(shown.tilt).toBeCloseTo(-0.2, 3)
  })

  it("returns to straight ahead without a head", () => {
    expect(followHead({ pan: 1, tilt: 1 }, null, 10)).toEqual({ pan: 0, tilt: 0 })
  })
})
