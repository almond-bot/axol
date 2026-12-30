/**
 * From a point picked on the 3D scene to a gripper pose the arm can plan to.
 *
 * A pick gives a surface point and its normal in the scene frame (from the
 * server's full-resolution hit, or the page's own estimate). The gripper
 * comes in along the normal: its fingers (the tip frame's -Z, as the Jog
 * tab says) point into the surface, so the tip's +Z is the normal.
 * The turn about that axis stays as close as it can to how the gripper is
 * turned now, so a pick never spins the wrist further than it must, unless
 * an `angle` sets it.
 *
 * Poses are in Axol's torso frame, like every pose the jog session takes.
 * `T_torso_scene` (top three rows of a 4x4, row-major) maps scene points
 * into it.
 */
import type { JogPose, Quat, Vec3 } from "@/lib/jog"

/** The top three rows of a 4x4 transform, row-major (see `ScenePose12`). */
export type Pose12 = readonly number[]

export const IDENTITY12: Pose12 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]

/** How the gripper comes in: along the surface normal, or straight down. */
export type GraspApproach = "surface" | "above"

export interface GraspOptions {
  approach?: GraspApproach
  /** How far back from the point the approach pose sits (m). */
  standoff?: number
  /** How far past the surface the grasp pose reaches (m). */
  depth?: number
  /**
   * The gripper's turn about the approach axis (rad), or null to keep it
   * as close as it can to how it is turned now. 0 lines the tip's X up
   * with the torso's forward axis (its up axis when the gripper comes in
   * along forward); positive turns counterclockwise looking down the
   * approach. A gripper is the same turned half a turn, so the closer of
   * the two to the gripper now is used.
   */
  angle?: number | null
}

export interface Grasp {
  /** The pose at the point (plus `depth` into the surface). */
  grasp: JogPose
  /** The same pose, `standoff` back along the approach. */
  approach: JogPose
  /** The picked point and the approach axis (tip +Z) in the torso frame. */
  point: Vec3
  axis: Vec3
}

export const DEFAULT_STANDOFF = 0.1

const dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a: readonly number[], b: readonly number[]): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
]
const scale = (a: readonly number[], s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s]
const add = (a: readonly number[], b: readonly number[]): Vec3 => [
  a[0] + b[0],
  a[1] + b[1],
  a[2] + b[2],
]

export function normalize(v: readonly number[]): Vec3 | null {
  const n = Math.hypot(v[0], v[1], v[2])
  return n > 1e-9 && Number.isFinite(n) ? [v[0] / n, v[1] / n, v[2] / n] : null
}

/** A point through a pose: `R p + t`. */
/** The arm on the side of a scene point: the left arm for a point left of
 *  the torso's midline (+y in the torso frame), else the right. Each arm's
 *  shoulder sits on its side, so this is the arm whose shoulder is nearer. */
export function closestArm(
  point: readonly number[],
  T_torso_scene: Pose12 = IDENTITY12
): "left" | "right" {
  return transformPoint(T_torso_scene, point)[1] >= 0 ? "left" : "right"
}

export function transformPoint(T: Pose12, p: readonly number[]): Vec3 {
  return [
    T[0] * p[0] + T[1] * p[1] + T[2] * p[2] + T[3],
    T[4] * p[0] + T[5] * p[1] + T[6] * p[2] + T[7],
    T[8] * p[0] + T[9] * p[1] + T[10] * p[2] + T[11],
  ]
}

/** A direction through a pose: `R v`. */
export function transformDir(T: Pose12, v: readonly number[]): Vec3 {
  return [
    T[0] * v[0] + T[1] * v[1] + T[2] * v[2],
    T[4] * v[0] + T[5] * v[1] + T[6] * v[2],
    T[8] * v[0] + T[9] * v[1] + T[10] * v[2],
  ]
}

/** The rotation matrix columns (x, y, z axes) of a quaternion `[x, y, z, w]`. */
export function quatAxes(q: Quat): [Vec3, Vec3, Vec3] {
  const [x, y, z, w] = q
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
    [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
    [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)],
  ]
}

/** The quaternion `[x, y, z, w]` of a rotation given by its axes (columns). */
export function axesQuat(xa: Vec3, ya: Vec3, za: Vec3): Quat {
  const [m00, m10, m20] = xa
  const [m01, m11, m21] = ya
  const [m02, m12, m22] = za
  const trace = m00 + m11 + m22
  let q: Quat
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2
    q = [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4]
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2
    q = [s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2
    q = [(m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s]
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2
    q = [(m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s]
  }
  const n = Math.hypot(...q)
  const sign = q[3] < 0 ? -1 : 1
  return q.map((v) => (v / n) * sign) as Quat
}

/**
 * The tip orientation whose +Z is `axis` and whose X stays as close as it
 * can to the current tip's X (or its Y, when the X lines up with the axis).
 */
export function orientAlong(axis: Vec3, current: Quat): Quat {
  const z = normalize(axis) ?? [0, 0, 1]
  const [cx, cy] = quatAxes(current)
  let x = normalize(add(cx, scale(z, -dot(cx, z))))
  if (!x || Math.abs(dot(cx, z)) > 0.95) {
    // The current X points along the approach: keep the Y instead.
    const y = normalize(add(cy, scale(z, -dot(cy, z))))
    x = y ? cross(y, z) : (normalize(cross([0, 1, 0], z)) ?? [1, 0, 0])
  }
  const y = cross(z, x)
  return axesQuat(x, y, z)
}

/** The tip orientation whose +Z is `axis`, turned `angle` (rad) about it (see GraspOptions). */
export function orientAt(axis: Vec3, angle: number, current: Quat): Quat {
  const z = normalize(axis) ?? [0, 0, 1]
  const forward: Vec3 = Math.abs(z[0]) > 0.9 ? [0, 0, 1] : [1, 0, 0]
  const x0 = normalize(add(forward, scale(z, -dot(forward, z)))) ?? [1, 0, 0]
  const y0 = cross(z, x0)
  let x = add(scale(x0, Math.cos(angle)), scale(y0, Math.sin(angle)))
  const [cx] = quatAxes(current)
  if (dot(x, cx) < 0) x = scale(x, -1)
  return axesQuat(x, cross(z, x), z)
}

/**
 * The grasp and approach poses for a picked point.
 *
 * `point` and `normal` are in the scene frame; `normal` points back toward
 * where the pick came from. `currentTip` is the gripper's orientation now
 * (torso frame). With `approach: "above"` the gripper comes straight down,
 * whatever the surface.
 */
export function graspFromHit(
  point: readonly number[],
  normal: readonly number[],
  currentTip: Quat,
  T_torso_scene: Pose12 = IDENTITY12,
  { approach = "surface", standoff = DEFAULT_STANDOFF, depth = 0, angle = null }: GraspOptions = {}
): Grasp {
  const p = transformPoint(T_torso_scene, point)
  const n = normalize(transformDir(T_torso_scene, normal)) ?? [0, 0, 1]
  const axis: Vec3 = approach === "above" ? [0, 0, 1] : n
  const quaternion =
    angle === null ? orientAlong(axis, currentTip) : orientAt(axis, angle, currentTip)
  return {
    grasp: { position: add(p, scale(axis, -depth)), quaternion },
    approach: { position: add(p, scale(axis, standoff)), quaternion },
    point: p,
    axis,
  }
}

/**
 * A surface normal from the points around a pick: the direction the points
 * spread least in, turned to face `toward` (the way back to the viewer).
 * Falls back to `toward` itself with fewer than three points or a line of
 * points.
 */
export function estimateNormal(points: ArrayLike<number>, toward: readonly number[]): Vec3 {
  const back = normalize(toward) ?? [0, 0, 1]
  const n = Math.floor(points.length / 3)
  if (n < 3) return back
  let mx = 0
  let my = 0
  let mz = 0
  for (let i = 0; i < n; i++) {
    mx += points[i * 3]
    my += points[i * 3 + 1]
    mz += points[i * 3 + 2]
  }
  mx /= n
  my /= n
  mz /= n
  // Covariance.
  let xx = 0
  let xy = 0
  let xz = 0
  let yy = 0
  let yz = 0
  let zz = 0
  for (let i = 0; i < n; i++) {
    const x = points[i * 3] - mx
    const y = points[i * 3 + 1] - my
    const z = points[i * 3 + 2] - mz
    xx += x * x
    xy += x * y
    xz += x * z
    yy += y * y
    yz += y * z
    zz += z * z
  }
  const smallest = smallestEigenvector([
    [xx, xy, xz],
    [xy, yy, yz],
    [xz, yz, zz],
  ])
  if (!smallest) return back
  return dot(smallest, back) < 0 ? scale(smallest, -1) : smallest
}

/** The eigenvector of a symmetric 3x3 matrix with the smallest eigenvalue (Jacobi). */
function smallestEigenvector(m: number[][]): Vec3 | null {
  const a = m.map((row) => [...row])
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]
  for (let sweep = 0; sweep < 30; sweep++) {
    const off = Math.abs(a[0][1]) + Math.abs(a[0][2]) + Math.abs(a[1][2])
    if (off < 1e-12) break
    for (const [p, q] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ]) {
      if (Math.abs(a[p][q]) < 1e-15) continue
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1))
      const c = 1 / Math.sqrt(t * t + 1)
      const s = t * c
      for (let k = 0; k < 3; k++) {
        const akp = a[k][p]
        const akq = a[k][q]
        a[k][p] = c * akp - s * akq
        a[k][q] = s * akp + c * akq
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[p][k]
        const aqk = a[q][k]
        a[p][k] = c * apk - s * aqk
        a[q][k] = s * apk + c * aqk
      }
      for (let k = 0; k < 3; k++) {
        const vkp = v[k][p]
        const vkq = v[k][q]
        v[k][p] = c * vkp - s * vkq
        v[k][q] = s * vkp + c * vkq
      }
    }
  }
  const values = [a[0][0], a[1][1], a[2][2]]
  const sorted = [...values].sort((x, y) => x - y)
  // A line of points has two small eigenvalues: no plane to take a normal from.
  if (sorted[1] < 1e-12 || sorted[1] - sorted[0] < 1e-3 * sorted[2]) return null
  const i = values.indexOf(sorted[0])
  return normalize([v[0][i], v[1][i], v[2][i]])
}

/**
 * The scene-to-torso transform from two world poses as column-major 4x4
 * arrays (three.js `Matrix4.elements`): `inverse(torso) * scene`, as the
 * top three rows. The page uses it when the server's pick reply doesn't come.
 */
export function relativePose12(
  torsoWorld: ArrayLike<number>,
  sceneWorld: ArrayLike<number>
): number[] {
  const r = (e: ArrayLike<number>, row: number, col: number) => e[col * 4 + row]
  // The inverse of a rigid transform: R^T, -R^T t.
  const R = [0, 1, 2].map((i) => [0, 1, 2].map((j) => r(torsoWorld, i, j)))
  const t = [0, 1, 2].map((i) => r(torsoWorld, i, 3))
  const inv = (i: number, j: number) => R[j][i]
  const invT = [0, 1, 2].map((i) => -(inv(i, 0) * t[0] + inv(i, 1) * t[1] + inv(i, 2) * t[2]))
  const out: number[] = []
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 4; j++) {
      let sum = j === 3 ? invT[i] : 0
      for (let k = 0; k < 3; k++) sum += inv(i, k) * r(sceneWorld, k, j)
      out.push(sum)
    }
  }
  return out
}
