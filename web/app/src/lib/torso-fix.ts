/**
 * The scene's floor fit, on the drawn robot.
 *
 * On Axol on Jelly the scene fits the floor the head camera sees and works
 * out where the part that rides the lift really is over the base
 * (`scene/floor.py` on the Host Computer): a 4x4 in the base's `floor` frame
 * that moves the lift's sections, the torso and everything on it (the head
 * camera, the arms, the wrist cameras). The scene's points and the picks on
 * them are placed with it, so the drawn robot takes it too. Without it the
 * arms are drawn a few centimetres off the things they touch.
 *
 * The correction goes into a group between the base and the lift joint, so
 * the column, the torso and the arms move as one rigid piece and the base
 * keeps its URDF pose. The Host Computer tilts it about where the column
 * leaves the base, so the column stays on the base. A robot without a lift
 * joint takes it on the torso link (`root`). Every joint value applies as
 * before, and the lift slides along the column as it leans.
 */

import { Group, Matrix4, Vector3, type Object3D, type Quaternion } from "three"
import type { URDFRobot } from "urdf-loader"
import type { ScenePose12 } from "@/lib/scene-protocol"

const HOLDER = "torso_fix"
const TORSO = "root"
const FLOOR = "floor"
const LIFT = "lift"
// The joints that drive the base across the floor. The URDF's `floor` link
// stays at the origin, so the frame the correction is given in is `floor`
// with these at zero, carried along with the base.
const BASE_JOINTS = new Set(["base_x", "base_y", "base_yaw"])

type Joint = Object3D & { origPosition?: Vector3 | null; origQuaternion?: Quaternion | null }

const ONE = new Vector3(1, 1, 1)
const s = {
  step: new Matrix4(),
  floor: new Matrix4(),
  parent: new Matrix4(),
  inFloor: new Matrix4(),
  back: new Matrix4(),
  next: new Matrix4(),
}

/** `node`'s pose in the robot's frame, with the base joints at zero. */
function poseOnBase(robot: Object3D, node: Object3D, out: Matrix4): Matrix4 {
  out.identity()
  for (let n: Object3D | null = node; n && n !== robot; n = n.parent) {
    if (BASE_JOINTS.has(n.name)) {
      const joint = n as Joint
      s.step.compose(
        joint.origPosition ?? joint.position,
        joint.origQuaternion ?? joint.quaternion,
        ONE
      )
    } else {
      if (n.matrixAutoUpdate) n.updateMatrix()
      s.step.copy(n.matrix)
    }
    out.premultiply(s.step)
  }
  return out
}

/** What the correction moves: the lift joint (and all it carries), else the torso. */
function leaning(robot: URDFRobot): Object3D | undefined {
  const lift = robot.joints[LIFT] as unknown as Object3D | undefined
  return lift ?? (robot.links[TORSO] as unknown as Object3D | undefined)
}

function valid(fix: ScenePose12 | null | undefined): fix is ScenePose12 {
  return Array.isArray(fix) && fix.length === 12 && fix.every((v) => Number.isFinite(v))
}

/**
 * Draw `robot`'s lifted part where the floor fit puts it: `fix` is the scene
 * status's `floor.fix` (null for none, which puts it back on its URDF pose).
 * Returns true when the drawn pose changed, and the robot's world matrices
 * then need an update.
 */
export function applyTorsoFix(robot: URDFRobot, fix: ScenePose12 | null | undefined): boolean {
  const base = robot as unknown as Object3D
  const node = leaning(robot)
  const floor = robot.links[FLOOR] as unknown as Object3D | undefined
  if (!node || !floor || node === base || !node.parent) return false
  let holder = node.parent
  if (holder.name !== HOLDER) {
    if (!valid(fix)) return false
    const parent = holder
    holder = new Group()
    holder.name = HOLDER
    holder.matrixAutoUpdate = false
    parent.add(holder)
    holder.add(node)
  }
  const parent = holder.parent
  if (valid(fix) && parent) {
    // The holder's parent in the floor frame: the correction is given in
    // that frame. Above the lift joint, that is a link of the base, so this
    // doesn't change as the lift moves.
    poseOnBase(base, floor, s.floor).invert()
    s.inFloor.multiplyMatrices(s.floor, poseOnBase(base, parent, s.parent))
    s.back.copy(s.inFloor).invert()
    s.next
      .set(
        fix[0],
        fix[1],
        fix[2],
        fix[3],
        fix[4],
        fix[5],
        fix[6],
        fix[7],
        fix[8],
        fix[9],
        fix[10],
        fix[11],
        0,
        0,
        0,
        1
      )
      .multiply(s.inFloor)
      .premultiply(s.back)
  } else {
    s.next.identity()
  }
  if (holder.matrix.equals(s.next)) return false
  holder.matrix.copy(s.next)
  holder.matrixWorldNeedsUpdate = true
  return true
}
