import { readFileSync } from "node:fs"
import { resolve } from "node:path"
import { Matrix4, Mesh, Vector3, type Object3D } from "three"
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js"
import URDFLoader, { type URDFRobot } from "urdf-loader"
import { describe, expect, it } from "vitest"
import { applyTorsoFix } from "@/lib/torso-fix"

/** A URDF's kinematic tree only: no visuals, no meshes to fetch. */
function parseKinematics(urdf: string): URDFRobot {
  const loader = new URDFLoader()
  loader.parseVisual = false
  loader.parseCollision = false
  const robot = loader.parse(urdf)
  for (const joint of Object.values(robot.joints)) joint.ignoreLimits = true
  return robot
}

const URDFS = resolve(process.cwd(), "../almond_axol/kinematics/urdf")

// The Host Computer's own numbers (scene/posing.py, a RobotPoser with
// body_fix set): the left arm bent, the lift partly lowered, and a floor fit
// that lifts the torso 4 cm and leans it 2 degrees. Each link's pose is in
// the base's floor frame.
const JOINTS: Record<string, number> = {
  left_s1_0: 0.3,
  left_s2_0: -0.5,
  left_s3_0: 0.2,
  left_e1_0: 0.9,
  left_e2_0: -0.1,
  left_w1_0: 0.4,
  left_w2_0: 0.2,
  left_finger_1_joint: 0.0475,
  left_finger_2_joint: 0.0475,
  lift: 0.2001,
}
const FIX = [
  0.999610129, -0.000292403, -0.027919597, -0.001220601, -0.000292403, 0.999780698, -0.020939698,
  -0.00091545, 0.027919597, 0.020939698, 0.999390827, 0.040410198,
]
const POSED: Record<string, number[]> = {
  root: [
    0.999610129, -0.000292403, -0.027919597, 0.109672622, -0.000292403, 0.999780698, -0.020939698,
    -0.00192426, 0.027919597, 0.020939698, 0.999390827, 0.089899315,
  ],
  left_gripper: [
    -0.622406947, -0.224064635, -0.749936418, 0.479957028, 0.583454967, 0.505847804, -0.635372569,
    0.53562286, 0.521718213, -0.833014429, -0.184111563, 0.613449139,
  ],
  lift_stage: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.173126],
  jelly: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.010026],
}

/** The same with its meshes, read from disk. */
function robotWithMeshes(file = "axol_jelly_v2_nano.urdf"): URDFRobot {
  const loader = new URDFLoader()
  loader.parseCollision = false
  loader.loadMeshCb = (path, _manager, _material, done) => {
    const data = readFileSync(resolve(URDFS, path))
    const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)
    done(new Mesh(new STLLoader().parse(bytes as ArrayBuffer)))
  }
  return loader.parse(readFileSync(resolve(URDFS, file), "utf8"))
}

const robotOf = (file = "axol_jelly_v2_nano.urdf") =>
  parseKinematics(readFileSync(resolve(URDFS, file), "utf8"))

function pose(robot: URDFRobot, values: Record<string, number>) {
  for (const [name, value] of Object.entries(values)) robot.joints[name]?.setJointValue(value)
}

const link = (robot: URDFRobot, name: string) => robot.links[name] as unknown as Object3D

// The floor frame on the base: where `floor` is from `jelly` before the base drives.
const FLOOR_ON_BASE = (() => {
  const rest = robotOf()
  ;(rest as unknown as Object3D).updateMatrixWorld(true)
  return link(rest, "jelly").matrixWorld.clone().invert().multiply(link(rest, "floor").matrixWorld)
})()

/** `name`'s pose (12 numbers, row-major) in the floor frame the base carries. */
function inFloor(robot: URDFRobot, name: string): number[] {
  ;(robot as unknown as Object3D).updateMatrixWorld(true)
  const floor = link(robot, "jelly").matrixWorld.clone().multiply(FLOOR_ON_BASE)
  const m = floor.invert().multiply(link(robot, name).matrixWorld)
  return Array.from(new Matrix4().copy(m).transpose().elements.slice(0, 12))
}

function expectPose(got: number[], want: number[]) {
  got.forEach((v, i) => expect(v).toBeCloseTo(want[i], 6))
}

describe("applyTorsoFix", () => {
  it("puts the torso and the arms where the Host Computer's model has them", () => {
    const robot = robotOf()
    pose(robot, JOINTS)
    expect(applyTorsoFix(robot, FIX)).toBe(true)
    for (const name of Object.keys(POSED)) expectPose(inFloor(robot, name), POSED[name])
    // The same again changes nothing.
    expect(applyTorsoFix(robot, FIX)).toBe(false)
  })

  it("rides along when the base drives and turns", () => {
    const robot = robotOf()
    pose(robot, { ...JOINTS, base_x: 1.2, base_y: -0.4, base_yaw: 0.7 })
    applyTorsoFix(robot, FIX)
    for (const name of Object.keys(POSED)) expectPose(inFloor(robot, name), POSED[name])
  })

  it("follows the lift", () => {
    const robot = robotOf()
    pose(robot, JOINTS)
    applyTorsoFix(robot, FIX)
    const before = inFloor(robot, "root")
    pose(robot, { lift: JOINTS.lift - 0.05 })
    expect(applyTorsoFix(robot, FIX)).toBe(true)
    const after = inFloor(robot, "root")
    const moved = [after[3] - before[3], after[7] - before[7], after[11] - before[11]]
    expect(Math.hypot(...moved)).toBeGreaterThan(0.04)
    // The fit pivots on the floor, so a torso that moved keeps its lean.
    expectPose(
      after.filter((_, i) => i % 4 !== 3),
      before.filter((_, i) => i % 4 !== 3)
    )
  })

  it("leaves the base and the lift where the model has them", () => {
    const plain = robotOf()
    pose(plain, JOINTS)
    const robot = robotOf()
    pose(robot, JOINTS)
    applyTorsoFix(robot, FIX)
    for (const name of ["jelly", "lift_stage"]) {
      expectPose(inFloor(robot, name), inFloor(plain, name))
    }
  })

  it("puts the torso back when the fit is gone", () => {
    const plain = robotOf()
    pose(plain, JOINTS)
    const robot = robotOf()
    pose(robot, JOINTS)
    expect(applyTorsoFix(robot, null)).toBe(false)
    applyTorsoFix(robot, FIX)
    expect(applyTorsoFix(robot, null)).toBe(true)
    expectPose(inFloor(robot, "left_gripper"), inFloor(plain, "left_gripper"))
    // A fit that isn't twelve numbers counts as none.
    applyTorsoFix(robot, FIX)
    expect(applyTorsoFix(robot, [1, 0, 0])).toBe(true)
    expectPose(inFloor(robot, "root"), inFloor(plain, "root"))
  })

  it("does nothing on a robot with no floor frame", () => {
    expect(applyTorsoFix(robotOf("axol.urdf"), FIX)).toBe(false)
  })
})

const TRAVEL = 0.3335

/** Where `name`'s visuals are drawn: their vertices in the `jelly` link's frame. */
function drawn(robot: URDFRobot, name: string): Vector3[] {
  const base = robot as unknown as Object3D
  base.updateMatrixWorld(true)
  const back = link(robot, "jelly").matrixWorld.clone().invert()
  const out: Vector3[] = []
  for (const visual of link(robot, name).children) {
    if (!(visual as { isURDFVisual?: boolean }).isURDFVisual) continue
    visual.traverse((o) => {
      if (!(o as Mesh).isMesh) return
      const at = (o as Mesh).geometry.getAttribute("position")
      const m = back.clone().multiply(o.matrixWorld)
      for (let i = 0; i < at.count; i++)
        out.push(new Vector3().fromBufferAttribute(at, i).applyMatrix4(m))
    })
  }
  return out
}

/** The furthest any vertex of `a` is from the same vertex of `b` (m). */
const furthest = (a: Vector3[], b: Vector3[]) =>
  a.reduce((most, v, i) => Math.max(most, v.distanceTo(b[i])), 0)

/** The middle of the vertices within 1 mm of the `end` of a section. */
function endOf(points: Vector3[], end: "top" | "bottom"): Vector3 {
  const z = points.map((p) => p.z)
  const at = end === "top" ? Math.max(...z) : Math.min(...z)
  const on = points.filter((p) => Math.abs(p.z - at) < 1e-3)
  const mid = (k: "x" | "y") =>
    (Math.max(...on.map((p) => p[k])) + Math.min(...on.map((p) => p[k]))) / 2
  return new Vector3(mid("x"), mid("y"), at)
}

describe("the drawn lift column", () => {
  const plain = robotWithMeshes()
  const robot = robotWithMeshes()

  /** Both robots at a lift height, `robot` with the fit. */
  function place(lift: number, fix: number[] | null) {
    pose(plain, { ...JOINTS, lift })
    pose(robot, { ...JOINTS, lift })
    return applyTorsoFix(robot, fix)
  }

  /** The torso's move, for a point in the `jelly` link's frame. */
  function torsoMove(): Matrix4 {
    const at = (r: URDFRobot) => {
      ;(r as unknown as Object3D).updateMatrixWorld(true)
      return link(r, "jelly").matrixWorld.clone().invert().multiply(link(r, "root").matrixWorld)
    }
    return at(robot).multiply(at(plain).invert())
  }

  it.each([0, 0.05, 0.1, 0.2, TRAVEL])("joins the base to the torso with the lift at %f", (q) => {
    place(q, FIX)
    const was = drawn(plain, "lift_stage")
    const now = drawn(robot, "lift_stage")
    // The lower end stays in the base's column.
    expect(endOf(now, "bottom").distanceTo(endOf(was, "bottom"))).toBeLessThan(1e-6)
    // The upper end is where the torso's column went.
    const top = endOf(was, "top").applyMatrix4(torsoMove())
    expect(endOf(now, "top").distanceTo(top)).toBeLessThan(1e-6)
    expect(top.distanceTo(endOf(was, "top"))).toBeGreaterThan(0.03)
    // The torso's column still reaches into it.
    expect(endOf(drawn(robot, "base"), "bottom").z).toBeLessThan(top.z - 0.02)
    // The base is drawn where it was.
    expect(furthest(drawn(robot, "jelly"), drawn(plain, "jelly"))).toBe(0)
  })

  it("moves no frame but the torso's", () => {
    place(0.1, FIX)
    const bare = robotOf()
    pose(bare, { ...JOINTS, lift: 0.1 })
    applyTorsoFix(bare, FIX)
    for (const name of Object.keys(robot.links)) {
      expectPose(inFloor(robot, name), inFloor(bare, name))
    }
  })

  it("follows a fit that changes, and goes straight again without one", () => {
    place(0.1, FIX)
    const first = drawn(robot, "lift_stage")
    expect(applyTorsoFix(robot, FIX)).toBe(false)
    const other = [...FIX]
    other[3] += 0.02
    expect(applyTorsoFix(robot, other)).toBe(true)
    const second = drawn(robot, "lift_stage")
    expect(endOf(second, "top").x - endOf(first, "top").x).toBeCloseTo(0.02, 6)
    expect(endOf(second, "bottom").distanceTo(endOf(first, "bottom"))).toBeLessThan(1e-6)
    expect(applyTorsoFix(robot, null)).toBe(true)
    expect(furthest(drawn(robot, "lift_stage"), drawn(plain, "lift_stage"))).toBeLessThan(1e-9)
    expect(applyTorsoFix(robot, null)).toBe(false)
  })

  it("leans once the meshes are there", () => {
    const late = robotWithMeshes()
    const visuals = link(late, "lift_stage").children.filter(
      (c) => (c as { isURDFVisual?: boolean }).isURDFVisual
    )
    const meshes = visuals.map((v) => v.children[0])
    visuals.forEach((v) => v.clear())
    pose(late, JOINTS)
    expect(applyTorsoFix(late, FIX)).toBe(true)
    expect(applyTorsoFix(late, FIX)).toBe(false)
    visuals.forEach((v, i) => v.add(meshes[i]))
    expect(applyTorsoFix(late, FIX)).toBe(true)
    place(JOINTS.lift, FIX)
    expect(furthest(drawn(late, "lift_stage"), drawn(robot, "lift_stage"))).toBeLessThan(1e-9)
  })
})
