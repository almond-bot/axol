/**
 * The scene's floor fit, on the drawn robot.
 *
 * On Axol on Jelly the scene fits the floor the head camera sees and works
 * out where the torso really is over the base (`scene/floor.py` on the Host
 * Computer): a 4x4 in the base's `floor` frame that moves the torso and
 * everything on it (the head camera, the arms, the wrist cameras). The
 * scene's points and the picks on them are placed with it, so the drawn
 * robot takes it too. Without it the arms are drawn a few centimetres off
 * the things they touch.
 *
 * The correction goes into a group between the torso link (`root`) and the
 * joint that carries it. The base and the lift keep their URDF pose, and
 * every joint value applies as before.
 *
 * Only the lift's middle section is drawn differently, so the column stays
 * in one piece: its lower end stays in the base's column, its upper end goes
 * with the torso's, and it leans and stretches in between. That is on its
 * visuals alone. Its link, like every other frame, stays where it is.
 */

import { Box3, Group, Matrix4, Vector3, type Mesh, type Object3D, type Quaternion } from "three"
import type { URDFRobot } from "urdf-loader"
import type { ScenePose12 } from "@/lib/scene-protocol"

const HOLDER = "torso_fix"
const TORSO = "root"
const FLOOR = "floor"
const LIFT_STAGE = "lift_stage"
// The joints that drive the base across the floor. The URDF's `floor` link
// stays at the origin, so the frame the correction is given in is `floor`
// with these at zero, carried along with the base.
const BASE_JOINTS = new Set(["base_x", "base_y", "base_yaw"])

type Joint = Object3D & { origPosition?: Vector3 | null; origQuaternion?: Quaternion | null }

const ONE = new Vector3(1, 1, 1)
const s = {
  step: new Matrix4(),
  floor: new Matrix4(),
  carrier: new Matrix4(),
  inFloor: new Matrix4(),
  back: new Matrix4(),
  next: new Matrix4(),
  lean: new Matrix4(),
  drawn: new Matrix4(),
  top: new Vector3(),
  moved: new Vector3(),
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

/** The lift's middle section as drawn, in its link's frame (z along the lift). */
interface Stage {
  visuals: Object3D[]
  /** The middle of its upper end. */
  top: Vector3
  length: number
}

const stages = new WeakMap<Object3D, Stage>()

/** `link`'s drawn section, or null while its meshes are still loading. */
function stageOf(link: Object3D): Stage | null {
  const known = stages.get(link)
  if (known) return known
  const visuals = link.children.filter((c) => (c as { isURDFVisual?: boolean }).isURDFVisual)
  if (!visuals.length || visuals.some((v) => !v.children.length)) return null
  const box = new Box3()
  const part = new Box3()
  for (const visual of visuals) {
    visual.traverse((o) => {
      const geometry = (o as Mesh).isMesh ? (o as Mesh).geometry : null
      if (!geometry) return
      if (!geometry.boundingBox) geometry.computeBoundingBox()
      const toLink = new Matrix4()
      for (let n: Object3D | null = o; n && n !== link; n = n.parent) {
        toLink.premultiply(new Matrix4().compose(n.position, n.quaternion, n.scale))
      }
      if (geometry.boundingBox) box.union(part.copy(geometry.boundingBox).applyMatrix4(toLink))
    })
  }
  const length = box.max.z - box.min.z
  if (!(length > 0)) return null
  const top = box.getCenter(new Vector3()).setZ(box.max.z)
  const stage = { visuals, top, length }
  stages.set(link, stage)
  return stage
}

/**
 * Draw the lift's middle section from the base's column to the torso's, with
 * the torso moved by `fix` in `carrier`'s frame (the joint on the section
 * that carries the torso). Each slice of it shifts by its share of the way
 * the torso's column moved at its upper end: none at the lower end, all of
 * it at the upper. Returns true when that changed.
 */
function leanStage(robot: URDFRobot, carrier: Object3D, fix: Matrix4): boolean {
  const link = robot.links[LIFT_STAGE] as unknown as Object3D | undefined
  if (!link || carrier.parent !== link) return false
  const stage = stageOf(link)
  if (!stage) return false
  if (carrier.matrixAutoUpdate) carrier.updateMatrix()
  s.back.copy(carrier.matrix).invert()
  s.moved.copy(stage.top).applyMatrix4(s.back).applyMatrix4(fix).applyMatrix4(carrier.matrix)
  s.moved.sub(stage.top).divideScalar(stage.length)
  const { x, y, z } = s.moved
  const bottom = stage.top.z - stage.length
  s.lean.set(1, 0, x, -x * bottom, 0, 1, y, -y * bottom, 0, 0, 1 + z, -z * bottom, 0, 0, 0, 1)
  let changed = false
  for (const visual of stage.visuals) {
    // Its own pose stays in `position` and `quaternion`.
    s.drawn.compose(visual.position, visual.quaternion, visual.scale).premultiply(s.lean)
    if (visual.matrixAutoUpdate) visual.updateMatrix()
    visual.matrixAutoUpdate = false
    if (visual.matrix.equals(s.drawn)) continue
    visual.matrix.copy(s.drawn)
    visual.matrixWorldNeedsUpdate = true
    changed = true
  }
  return changed
}

function valid(fix: ScenePose12 | null | undefined): fix is ScenePose12 {
  return Array.isArray(fix) && fix.length === 12 && fix.every((v) => Number.isFinite(v))
}

/**
 * Draw `robot`'s torso where the floor fit puts it: `fix` is the scene
 * status's `floor.fix` (null for none, which puts the torso back on its
 * URDF pose). Call it after the joints are set. Returns true when the
 * drawn pose changed, and the robot's world matrices then need an update.
 */
export function applyTorsoFix(robot: URDFRobot, fix: ScenePose12 | null | undefined): boolean {
  const base = robot as unknown as Object3D
  const torso = robot.links[TORSO] as unknown as Object3D | undefined
  const floor = robot.links[FLOOR] as unknown as Object3D | undefined
  if (!torso || !floor || torso === base || !torso.parent) return false
  let holder = torso.parent
  if (holder.name !== HOLDER) {
    if (!valid(fix)) return false
    const carrier = holder
    holder = new Group()
    holder.name = HOLDER
    holder.matrixAutoUpdate = false
    carrier.add(holder)
    holder.add(torso)
  }
  const carrier = holder.parent
  if (valid(fix) && carrier) {
    // The carrier in the floor frame: the correction is given in that frame.
    poseOnBase(base, floor, s.floor).invert()
    s.inFloor.multiplyMatrices(s.floor, poseOnBase(base, carrier, s.carrier))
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
  const leaned = carrier ? leanStage(robot, carrier, s.next) : false
  if (holder.matrix.equals(s.next)) return leaned
  holder.matrix.copy(s.next)
  holder.matrixWorldNeedsUpdate = true
  return true
}
