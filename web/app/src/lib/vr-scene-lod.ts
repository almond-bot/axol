/**
 * Level of detail, point budget and placement for the headset's 3D scene
 * (`components/vr/scene-xr.tsx`). Kept free of React and the renderer so the
 * choices test on their own.
 *
 * - The budget starts at the Quest cap for the chosen **Scene detail** and a
 *   frame-time governor lowers it when frames run long, raising it again
 *   slowly once they are back on time.
 * - The scene is drawn in blocks of 4x4x4 chunks (one draw call each). Each
 *   block's points are stored in a spread-out order, so drawing a prefix of
 *   the buffer draws an even subset. Far blocks draw a smaller prefix
 *   (`strideForDistance`), and blocks past the budget are hidden.
 * - While the operator's head moves fast, buffer uploads and re-planning
 *   pause (`MotionGate`), which keeps head turns smooth.
 */
import * as THREE from "three"
import type { SceneLod } from "@/lib/scene-protocol"

export type SceneDetail = "low" | "normal" | "high"

export const SCENE_DETAILS: readonly SceneDetail[] = ["low", "normal", "high"]

/** Fused-scene points a Quest 3 holds at frame rate (plan 2.4). */
export const QUEST_SCENE_POINTS = 300_000
/** Lidar map points a Quest 3 holds at frame rate. */
export const QUEST_MAP_POINTS = 250_000

/** The point caps for a detail setting. Low halves both. */
export function pointCaps(detail: SceneDetail): { scene: number; map: number } {
  const f = detail === "low" ? 0.5 : 1
  return { scene: Math.round(QUEST_SCENE_POINTS * f), map: Math.round(QUEST_MAP_POINTS * f) }
}

/** Frame time (ms) the headset aims for. */
export function targetFrameMs(frameRate: number | undefined): number {
  const hz = frameRate && Number.isFinite(frameRate) && frameRate > 0 ? frameRate : 72
  return 1000 / hz
}

/**
 * Lowers the point budget while frames run long and raises it back once they
 * have been on time for a while. Never goes above the cap or below the floor.
 */
export class PointBudgetGovernor {
  budget: number
  cap: number
  floor: number
  private emaMs: number | null = null
  private calmMs = 0
  private cooldownMs = 0
  private outliers = 0

  constructor(cap: number, floor = Math.round(cap / 8)) {
    this.cap = cap
    this.floor = Math.min(floor, cap)
    this.budget = cap
  }

  /** Change the cap (detail setting changed). The budget is clamped to it. */
  setCap(cap: number) {
    if (cap === this.cap) return
    const grow = cap > this.cap
    this.cap = cap
    this.floor = Math.min(Math.round(cap / 8), cap)
    this.budget = grow
      ? Math.min(cap, Math.max(this.budget, this.floor))
      : Math.min(this.budget, cap)
  }

  /** Feed one frame's duration; returns the budget for the next frames. */
  update(frameMs: number, targetMs: number): number {
    if (!Number.isFinite(frameMs) || frameMs <= 0) return this.budget
    // A lone huge frame (GC, session start, a dropped frame) says nothing
    // about the steady load: skip it unless a few come in a row.
    if (frameMs > targetMs * 4) {
      this.outliers++
      if (this.outliers < 3) return this.budget
    } else {
      this.outliers = 0
    }
    const sample = Math.min(frameMs, targetMs * 3)
    this.emaMs = this.emaMs === null ? sample : this.emaMs * 0.9 + sample * 0.1
    this.cooldownMs = Math.max(0, this.cooldownMs - frameMs)
    if (this.emaMs > targetMs * 1.15) {
      this.calmMs = 0
      if (this.cooldownMs === 0) {
        this.budget = Math.max(this.floor, Math.round(this.budget * 0.8))
        // Let the average see the smaller scene before cutting again.
        this.cooldownMs = 500
      }
    } else if (this.emaMs < targetMs * 1.03) {
      this.calmMs += frameMs
      if (this.calmMs >= 2000 && this.budget < this.cap) {
        this.budget = Math.min(this.cap, Math.round(this.budget * 1.1))
        this.calmMs = 0
      }
    } else {
      this.calmMs = 0
    }
    return this.budget
  }
}

/**
 * The scene LOD to ask the server for. LOD 0 (2 cm) only on High detail and
 * while the budget has headroom; otherwise LOD 1 (4 cm), the headset default.
 */
export function chooseServerLod(detail: SceneDetail, budget: number, cap: number): SceneLod {
  return detail === "high" && budget >= cap * 0.9 ? 0 : 1
}

/** Draw every Nth point of a block this far from the head (m). */
export function strideForDistance(distance: number): number {
  if (distance < 2.5) return 1
  if (distance < 5) return 2
  if (distance < 10) return 4
  return 8
}

/** The largest stride a block may drop to before it is hidden instead. */
export const MAX_STRIDE = 16

export interface BlockInfo {
  key: string
  /** Points the block holds. */
  count: number
  /** Distance from the head to the block's centre (m). */
  distance: number
}

export interface BlockDraw {
  /** Points to draw (a prefix of the block's buffer); 0 hides the block. */
  count: number
  stride: number
}

/**
 * Points to draw per block within `budget`: nearest blocks first, each at the
 * stride its distance asks for, coarsened up to {@link MAX_STRIDE} when the
 * budget runs short, then hidden.
 */
export function planBlockDraws(
  blocks: readonly BlockInfo[],
  budget: number
): Map<string, BlockDraw> {
  const out = new Map<string, BlockDraw>()
  const sorted = [...blocks].sort((a, b) => a.distance - b.distance)
  let left = Math.max(0, Math.floor(budget))
  for (const b of sorted) {
    if (b.count <= 0) {
      out.set(b.key, { count: 0, stride: 1 })
      continue
    }
    let stride = strideForDistance(b.distance)
    let n = Math.ceil(b.count / stride)
    while (n > left && stride < MAX_STRIDE) {
      stride *= 2
      n = Math.ceil(b.count / stride)
    }
    if (n > left) {
      out.set(b.key, { count: 0, stride })
      continue
    }
    left -= n
    out.set(b.key, { count: n, stride })
  }
  return out
}

/** Point size (m) for a cell size and a stride: sparser points draw larger. */
export function pointSizeFor(cell: number, stride: number): number {
  return cell * 1.15 * Math.sqrt(Math.max(1, stride))
}

/**
 * A step that visits every index of `0..n-1` once (`i * step mod n`) and
 * spreads any prefix of the visit order across the whole range.
 */
export function permutationStep(n: number): number {
  if (n <= 2) return 1
  const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b))
  // Near n times the golden ratio's fractional part: a low-discrepancy walk.
  let step = Math.max(1, Math.round(n * 0.6180339887)) % n
  if (step === 0) step = 1
  while (gcd(step, n) !== 1) step = (step + 1) % n || 1
  return step
}

/**
 * Whether the head moves too fast for new geometry: above 0.8 m/s or
 * 1.2 rad/s, and for 0.25 s after it slows down.
 */
export class MotionGate {
  moving = false
  private last: { p: THREE.Vector3; q: THREE.Quaternion } | null = null
  private calmFor = 0
  static readonly LINEAR = 0.8
  static readonly ANGULAR = 1.2
  static readonly SETTLE = 0.25

  /** Feed the head pose and the frame's duration (s); returns `moving`. */
  update(dt: number, position: THREE.Vector3, quaternion: THREE.Quaternion): boolean {
    if (!this.last) {
      this.last = { p: position.clone(), q: quaternion.clone() }
      return this.moving
    }
    if (dt > 0) {
      const v = position.distanceTo(this.last.p) / dt
      const w = this.last.q.angleTo(quaternion) / dt
      if (v > MotionGate.LINEAR || w > MotionGate.ANGULAR) {
        this.moving = true
        this.calmFor = 0
      } else if (this.moving) {
        this.calmFor += dt
        if (this.calmFor >= MotionGate.SETTLE) this.moving = false
      }
    }
    this.last.p.copy(position)
    this.last.q.copy(quaternion)
    return this.moving
  }

  reset() {
    this.last = null
    this.moving = false
    this.calmFor = 0
  }
}

/** Whether a `view` request differs enough from the last one to send. */
export function viewChanged(
  prev: { lod: SceneLod; budget: number; focus: [number, number, number] } | null,
  next: { lod: SceneLod; budget: number; focus: [number, number, number] }
): boolean {
  if (!prev) return true
  if (prev.lod !== next.lod) return true
  if (Math.abs(prev.budget - next.budget) > prev.budget * 0.1) return true
  const [a, b, c] = prev.focus
  const [x, y, z] = next.focus
  return Math.hypot(a - x, b - y, c - z) > 0.5
}

// ------------------------------------------------------------- placement

/** A 12-number pose (top three rows of a 4x4, row-major) as a Matrix4. */
export function pose12ToMatrix(m: readonly number[], out = new THREE.Matrix4()): THREE.Matrix4 {
  return out.set(
    m[0],
    m[1],
    m[2],
    m[3],
    m[4],
    m[5],
    m[6],
    m[7],
    m[8],
    m[9],
    m[10],
    m[11],
    0,
    0,
    0,
    1
  )
}

/** Where a reference sits in the scene frame (Z up) and which way it faces. */
export interface AnchorRef {
  x: number
  y: number
  z: number
  /** Heading in the XY plane (rad, 0 = +X). */
  heading: number
}

/** A camera's position and the heading of its optical axis (+Z). */
export function cameraRef(T: THREE.Matrix4): AnchorRef {
  const e = T.elements // column-major
  return { x: e[12], y: e[13], z: e[14], heading: Math.atan2(e[9], e[8]) }
}

/** A base pose's position and the heading of its +X axis. */
export function baseRef(T: THREE.Matrix4): AnchorRef {
  const e = T.elements
  return { x: e[12], y: e[13], z: e[14], heading: Math.atan2(e[1], e[0]) }
}

/** Scene frame (Z up) to three.js world (Y up): (x, y, z) to (x, z, -y). */
const Z_UP_TO_Y_UP = new THREE.Matrix4().makeRotationX(-Math.PI / 2)

/**
 * World-from-scene transform that puts `ref` at `target` (three.js world,
 * Y up) and turns `ref.heading` to face along `userYaw`. `userYaw` is the
 * angle of the operator's gaze about +Y, measured like the scene heading
 * once mapped (0 = +X, `atan2(-forward.z, forward.x)`).
 */
export function anchorMatrix(
  ref: AnchorRef,
  target: { x: number; y: number; z: number },
  userYaw: number,
  out = new THREE.Matrix4()
): THREE.Matrix4 {
  const toOrigin = new THREE.Matrix4().makeTranslation(-ref.x, -ref.y, -ref.z)
  const turn = new THREE.Matrix4().makeRotationY(userYaw - ref.heading)
  const place = new THREE.Matrix4().makeTranslation(target.x, target.y, target.z)
  return out.copy(place).multiply(turn).multiply(Z_UP_TO_Y_UP).multiply(toOrigin)
}

/** The operator's gaze yaw from the headset camera's orientation. */
export function userYawOf(quaternion: THREE.Quaternion): number {
  const f = new THREE.Vector3(0, 0, -1).applyQuaternion(quaternion)
  return Math.atan2(-f.z, f.x)
}
