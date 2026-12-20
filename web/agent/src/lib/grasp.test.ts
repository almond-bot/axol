import { describe, expect, it } from "vitest"
import { Matrix4, Quaternion, Vector3 } from "three"
import {
  closestArm,
  axesQuat,
  estimateNormal,
  graspFromHit,
  orientAlong,
  quatAxes,
  relativePose12,
  transformPoint,
  type Pose12,
} from "./grasp"
import type { Quat, Vec3 } from "./jog"

const close = (a: readonly number[], b: readonly number[], digits = 6) =>
  a.forEach((v, i) => expect(v).toBeCloseTo(b[i], digits))

// The identity: the fingers (tip -Z) point straight down, X forward.
const DOWN: Quat = [0, 0, 0, 1]

/** A pose of rotation `yaw` about Z and translation `t`. */
function yawPose(yaw: number, t: Vec3): Pose12 {
  const c = Math.cos(yaw)
  const s = Math.sin(yaw)
  return [c, -s, 0, t[0], s, c, 0, t[1], 0, 0, 1, t[2]]
}

describe("quaternions", () => {
  it("round trips through axes, matching three.js", () => {
    const q = new Quaternion().setFromAxisAngle(new Vector3(1, 2, 3).normalize(), 2.1)
    const ours: Quat = [q.x, q.y, q.z, q.w]
    const axes = quatAxes(ours)
    const m = new Matrix4().makeRotationFromQuaternion(q)
    const x = new Vector3().setFromMatrixColumn(m, 0)
    close(axes[0], [x.x, x.y, x.z])
    const back = axesQuat(...axes)
    const sign = Math.sign(back[3]) * Math.sign(ours[3])
    close(
      back,
      ours.map((v) => v * sign)
    )
  })
})

describe("graspFromHit", () => {
  it("comes straight down onto a table top, keeping the gripper's turn", () => {
    // Current tip turned 30° about Z: a top-down pick keeps that turn.
    const turned: Quat = [0, 0, Math.sin(Math.PI / 12), Math.cos(Math.PI / 12)]
    const g = graspFromHit([0.4, 0.1, 0.0], [0, 0, 1], turned)
    close(g.point, [0.4, 0.1, 0])
    close(g.axis, [0, 0, 1])
    close(g.grasp.position, [0.4, 0.1, 0])
    close(g.approach.position, [0.4, 0.1, 0.1])
    close(g.grasp.quaternion, turned)
  })

  it("points the fingers into a wall and stays upright", () => {
    // A wall facing the robot: its normal points back along -X.
    const g = graspFromHit([0.6, 0, 0.2], [-1, 0, 0], DOWN, undefined, { standoff: 0.05 })
    const [x, , z] = quatAxes(g.grasp.quaternion)
    close(z, [-1, 0, 0])
    // The current X (forward) lines up with the approach, so the Y is kept.
    close(quatAxes(g.grasp.quaternion)[1], [0, 1, 0])
    expect(Math.abs(x[2])).toBeCloseTo(1)
    close(g.approach.position, [0.55, 0, 0.2])
  })

  it("picks the closer of the two symmetric turns", () => {
    // Current X points backward: the grasp keeps it backward, not forward.
    const back: Quat = [0, 0, 1, 0]
    const g = graspFromHit([0, 0, 0], [0, 0, 1], back)
    close(quatAxes(g.grasp.quaternion)[0], [-1, 0, 0])
  })

  it("maps the scene into the torso frame first", () => {
    // Scene rotated 90° and moved 1 m along X from the torso.
    const T = yawPose(Math.PI / 2, [1, 0, 0])
    const g = graspFromHit([0.2, 0, 0], [1, 0, 0], DOWN, T)
    close(g.point, [1, 0.2, 0])
    close(g.axis, [0, 1, 0])
  })

  it("comes from above when asked, whatever the surface", () => {
    const g = graspFromHit([0.5, 0, 0.1], [0.6, 0, 0.8], DOWN, undefined, {
      approach: "above",
      depth: 0.01,
    })
    close(g.axis, [0, 0, 1])
    close(g.grasp.position, [0.5, 0, 0.09])
    close(g.grasp.quaternion, DOWN)
  })

  it("stops the chosen distance before the point", () => {
    const g = graspFromHit([0.5, 0, 0.1], [0, 0, 1], DOWN, undefined, {
      approach: "above",
      standoff: 0.05,
    })
    close(g.approach.position, [0.5, 0, 0.15])
    close(g.grasp.position, [0.5, 0, 0.1])
  })

  it("turns the gripper to a set angle about the approach", () => {
    const at = (angle: number, current: Quat = DOWN) =>
      quatAxes(
        graspFromHit([0.5, 0, 0.1], [0, 0, 1], current, undefined, { approach: "above", angle })
          .grasp.quaternion
      )
    // 0 lines X up with forward, a quarter turn puts it on the torso's left.
    close(at(0)[0], [1, 0, 0])
    close(at(Math.PI / 2)[0], [0, 1, 0])
    close(at(Math.PI / 2)[2], [0, 0, 1])
    // A gripper turned half a turn already keeps that side, not a full spin back.
    const flipped = axesQuat([-1, 0, 0], [0, -1, 0], [0, 0, 1])
    close(at(0, flipped)[0], [-1, 0, 0])
  })

  it("sets the angle along a wall from the wall's up axis", () => {
    const g = graspFromHit([0.6, 0, 0.2], [-1, 0, 0], DOWN, undefined, { angle: 0 })
    const [x, , z] = quatAxes(g.grasp.quaternion)
    close(z, [-1, 0, 0])
    expect(Math.abs(x[2])).toBeCloseTo(1, 6)
  })
})

describe("orientAlong", () => {
  it("always gives a unit quaternion with +Z on the axis", () => {
    for (const axis of [
      [1, 1, 0],
      [0, 0, -1],
      [-0.2, 0.3, 0.9],
    ] as Vec3[]) {
      const q = orientAlong(axis, [0.1, 0.7, -0.2, 0.68])
      expect(Math.hypot(...q)).toBeCloseTo(1)
      const n = Math.hypot(...axis)
      close(
        quatAxes(q)[2],
        axis.map((v) => v / n)
      )
    }
  })
})

describe("estimateNormal", () => {
  it("finds a plane's normal and turns it toward the viewer", () => {
    const pts: number[] = []
    for (let i = -3; i <= 3; i++) for (let j = -3; j <= 3; j++) pts.push(i * 0.01, j * 0.01, 0.3)
    close(estimateNormal(pts, [0.2, 0, 1]), [0, 0, 1], 4)
    close(estimateNormal(pts, [0, 0, -1]), [0, 0, -1], 4)
  })

  it("falls back to facing the viewer without a plane", () => {
    close(estimateNormal([0, 0, 0, 1, 0, 0], [0, 0, 2]), [0, 0, 1])
    close(estimateNormal([0, 0, 0, 0.1, 0, 0, 0.2, 0, 0, 0.3, 0, 0], [0, 1, 0]), [0, 1, 0])
  })
})

describe("relativePose12", () => {
  it("is inverse(torso) * scene, like three.js", () => {
    const torso = new Matrix4().compose(
      new Vector3(0.3, -0.2, 1.1),
      new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), 0.7),
      new Vector3(1, 1, 1)
    )
    const scene = new Matrix4().compose(
      new Vector3(2, 1, 0),
      new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), -0.4),
      new Vector3(1, 1, 1)
    )
    const T = relativePose12(torso.elements, scene.elements)
    const p = new Vector3(0.1, 0.2, 0.3)
    const expected = p.clone().applyMatrix4(scene).applyMatrix4(torso.clone().invert())
    close(transformPoint(T, [0.1, 0.2, 0.3]), [expected.x, expected.y, expected.z])
  })
})

describe("closestArm", () => {
  it("picks the arm on the point's side of the torso", () => {
    expect(closestArm([0.5, 0.1, 0.2])).toBe("left")
    expect(closestArm([0.5, -0.1, 0.2])).toBe("right")
    // In a scene frame turned half a turn about z, left and right swap.
    const turned = [-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0]
    expect(closestArm([0.5, 0.1, 0.2], turned)).toBe("right")
  })
})
