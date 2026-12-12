/** How Jog's view follows a driving base (scene frame, Y up, metres). */
import { Vector3, type Matrix4 } from "three"

/** Where a base stands on the floor and which way it faces. */
export interface PlanarPose {
  x: number
  z: number
  yaw: number
}

const UP = new Vector3(0, 1, 0)
const scratch = new Vector3()

/** The floor pose of a base from its world matrix (its +x is forward). */
export function planarPose(matrix: Matrix4, out: PlanarPose = { x: 0, z: 0, yaw: 0 }): PlanarPose {
  const e = matrix.elements
  out.x = e[12]
  out.z = e[14]
  out.yaw = Math.atan2(-e[2], e[0])
  return out
}

/**
 * Move ``point`` with a base that went from ``from`` to ``to``: about the
 * base's old spot, by its turn, onto its new spot. Its height stays.
 */
export function carryWithBase(point: Vector3, from: PlanarPose, to: PlanarPose): Vector3 {
  const turn = Math.atan2(Math.sin(to.yaw - from.yaw), Math.cos(to.yaw - from.yaw))
  scratch.set(point.x - from.x, 0, point.z - from.z).applyAxisAngle(UP, turn)
  point.x = to.x + scratch.x
  point.z = to.z + scratch.z
  return point
}
