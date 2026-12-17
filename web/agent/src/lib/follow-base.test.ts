import { Matrix4, Vector3 } from "three"
import { describe, expect, it } from "vitest"

import { carryWithBase, planarPose } from "@/lib/follow-base"

describe("follow base", () => {
  it("reads where the base is and which way it faces", () => {
    const m = new Matrix4().makeRotationY(0.7).setPosition(2, 0.3, -1)
    const pose = planarPose(m)
    expect(pose.x).toBeCloseTo(2)
    expect(pose.z).toBeCloseTo(-1)
    expect(pose.yaw).toBeCloseTo(0.7)
  })

  it("keeps a point at the same spot and angle from the base", () => {
    // A camera 2 m behind the base and 1.5 m up.
    const from = { x: 0, z: 0, yaw: 0 }
    const camera = new Vector3(-2, 1.5, 0)
    // The base drives 1 m forward and turns 90 degrees left.
    const to = { x: 1, z: 0, yaw: Math.PI / 2 }
    carryWithBase(camera, from, to)
    // Still 2 m behind it: forward is now -z, so behind is +z.
    expect(camera.x).toBeCloseTo(1)
    expect(camera.z).toBeCloseTo(2)
    expect(camera.y).toBeCloseTo(1.5)
    // In the base's own frame, nothing changed.
    const base = new Matrix4().makeRotationY(to.yaw).setPosition(to.x, 0, to.z)
    const local = camera.clone().applyMatrix4(base.invert())
    expect(local.x).toBeCloseTo(-2)
    expect(local.z).toBeCloseTo(0)
  })

  it("turns the short way across a half turn", () => {
    const p = new Vector3(1, 0, 0)
    carryWithBase(p, { x: 0, z: 0, yaw: 3.1 }, { x: 0, z: 0, yaw: -3.1 })
    const turned = new Vector3(1, 0, 0).applyAxisAngle(new Vector3(0, 1, 0), 2 * Math.PI - 6.2)
    expect(p.x).toBeCloseTo(turned.x)
    expect(p.z).toBeCloseTo(turned.z)
  })
})
