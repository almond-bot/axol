import { readFileSync } from "node:fs"
import { resolve } from "node:path"
import { Matrix4, type Object3D } from "three"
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
