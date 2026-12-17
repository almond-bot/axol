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
// that lifts the column and the torso 4 cm and leans them 2 degrees. Each
// link's pose is in the base's floor frame.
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
  lift_stage: [
    0.999610129, -0.000292403, -0.027919597, 0.00361300715, -0.000292403, 0.999780698, -0.020939698,
    0.00270975616, 0.027919597, 0.020939698, 0.999390827, -0.132610338,
  ],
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
    // The correction sits above the lift: moving the lift leaves it be.
    expect(applyTorsoFix(robot, FIX)).toBe(false)
    const after = inFloor(robot, "root")
    const moved = new Vector3(after[3] - before[3], after[7] - before[7], after[11] - before[11])
    // Twice the lift (both stages), along the leaning column.
    expect(moved.length()).toBeCloseTo(0.1, 6)
    expect(moved.normalize().dot(new Vector3(FIX[2], FIX[6], FIX[10]))).toBeCloseTo(1, 6)
    // ... and the torso keeps its lean.
    expectPose(
      after.filter((_, i) => i % 4 !== 3),
      before.filter((_, i) => i % 4 !== 3)
    )
  })

  it("leaves the base where the model has it", () => {
    const plain = robotOf()
    pose(plain, JOINTS)
    const robot = robotOf()
    pose(robot, JOINTS)
    applyTorsoFix(robot, FIX)
    for (const name of ["jelly", "deck", "lidar", "wheel_1_link"]) {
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

/** A floor fit that leans `deg` forward about `pivot` (floor frame) and lifts `up`. */
function leanAbout(pivot: Vector3, deg: number, up: number): number[] {
  const a = (deg * Math.PI) / 180
  const m = new Matrix4().makeRotationY(a)
  const p = pivot.clone().sub(pivot.clone().applyMatrix4(m))
  m.setPosition(p.x, p.y, p.z + up)
  return Array.from(new Matrix4().copy(m).transpose().elements.slice(0, 12))
}

// Where the lift column leaves the base (the top of the base's column).
const COLUMN_TOP = new Vector3(0, 0, 0.48897419)
// The Host Computer's fit on Axol on Jelly: the lifted part 3.4 cm higher, straight up.
const RAISE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.034]
// Any rigid fit is drawn as one piece: one that also leans, for the tests below.
const LEAN = leanAbout(COLUMN_TOP, 2.84, 0.034)

describe("the drawn lift column", () => {
  const plain = robotWithMeshes()
  const robot = robotWithMeshes()

  /** Both robots at a lift height, `robot` with the fit. */
  function place(lift: number, fix: number[] | null) {
    pose(plain, { ...JOINTS, lift })
    pose(robot, { ...JOINTS, lift })
    return applyTorsoFix(robot, fix)
  }

  /** The lifted part's move, for a point in the `jelly` link's frame. */
  function liftedMove(): Matrix4 {
    const at = (r: URDFRobot) => {
      ;(r as unknown as Object3D).updateMatrixWorld(true)
      return link(r, "jelly").matrixWorld.clone().invert().multiply(link(r, "root").matrixWorld)
    }
    return at(robot).multiply(at(plain).invert())
  }

  it.each([0, 0.05, 0.1, 0.2, TRAVEL])("leans as one rigid piece with the lift at %f", (q) => {
    place(q, LEAN)
    const move = liftedMove()
    // The column's sections, the torso and the arm all take the same move ...
    for (const name of ["lift_stage", "base", "s1", "head", "left_e1", "left_gripper"]) {
      const want = drawn(plain, name).map((v) => v.applyMatrix4(move))
      expect(furthest(drawn(robot, name), want)).toBeLessThan(1e-9)
    }
    // ... and the base none.
    expect(furthest(drawn(robot, "jelly"), drawn(plain, "jelly"))).toBe(0)
    expect(furthest(drawn(robot, "deck"), drawn(plain, "deck"))).toBe(0)
  })

  it.each([0, 0.1, TRAVEL])("keeps the column straight on the base with the lift at %f", (q) => {
    place(q, RAISE)
    // The lift's section, along its axis (its ends' middles, as moved).
    const move = liftedMove()
    const stage = drawn(plain, "lift_stage")
    const low = endOf(stage, "bottom").applyMatrix4(move)
    const high = endOf(stage, "top").applyMatrix4(move)
    // Centred on the base's column, and upright ...
    const top = endOf(drawn(robot, "jelly"), "top")
    expect(Math.abs(high.x - top.x)).toBeLessThan(0.002)
    expect(Math.abs(high.y - top.y)).toBeLessThan(0.002)
    expect(Math.hypot(high.x - low.x, high.y - low.y)).toBeLessThan(1e-9)
    // ... and 3.4 cm higher.
    expect(high.z - endOf(stage, "top").z).toBeCloseTo(0.034, 9)
  })

  it("agrees with a bare model frame by frame", () => {
    place(0.1, LEAN)
    const bare = robotOf()
    pose(bare, { ...JOINTS, lift: 0.1 })
    applyTorsoFix(bare, LEAN)
    for (const name of Object.keys(robot.links)) {
      expectPose(inFloor(robot, name), inFloor(bare, name))
    }
  })

  it("follows a fit that changes, and goes straight again without one", () => {
    place(0.1, LEAN)
    const first = drawn(robot, "lift_stage")
    expect(applyTorsoFix(robot, LEAN)).toBe(false)
    const other = [...LEAN]
    other[3] += 0.02
    expect(applyTorsoFix(robot, other)).toBe(true)
    const second = drawn(robot, "lift_stage")
    expect(second[0].x - first[0].x).toBeCloseTo(0.02, 6)
    expect(applyTorsoFix(robot, null)).toBe(true)
    expect(furthest(drawn(robot, "lift_stage"), drawn(plain, "lift_stage"))).toBeLessThan(1e-9)
    expect(applyTorsoFix(robot, null)).toBe(false)
  })
})
