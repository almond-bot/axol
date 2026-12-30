/**
 * Client for the Teleop page's session (`axol serve`'s `teleop` operation,
 * `jog` on an older host). The paths keep their `/api/jog` names.
 *
 * The page plans and executes arm moves over REST. Over `/api/jog/ws` it
 * streams hold commands (base velocity, lift direction, gripper jogs), asks
 * for IK previews of a dragged target, and receives the live session state.
 * Poses are in Axol's torso frame: +x forward, +y left, +z up, metres, at
 * the gripper tips.
 */
import { useCallback, useEffect, useRef, useState } from "react"
import { apiUrl, wsBaseUrl, type JellyStatus } from "@/lib/supervisor"

export type JogArm = "left" | "right"
/** Axes a gripper jog moves along: the torso's, or the gripper's own. */
export type JogFrame = "torso" | "gripper"
export type Vec3 = [number, number, number]
/** A gripper jog: x, y, z, roll, pitch, yaw, each -1 to 1. */
export type JogTwist = [number, number, number, number, number, number]
/** Quaternion as `[x, y, z, w]`. */
export type Quat = [number, number, number, number]

export interface JogPose {
  position: Vec3
  quaternion: Quat
}

export interface JogLiftState {
  /** Height as a fraction of travel, 1 = fully raised; null until homed. */
  raised: number | null
  /** Fractions of travel per second, positive up. */
  velocity: number
  moving: boolean
}

export interface JogBaseState {
  x: number
  y: number
  yaw: number
  /** Normalized command the wheels are running. */
  command: Vec3
  /** Body-frame velocity, m/s and rad/s. */
  velocity: Vec3
  moving: boolean
  /** True on hardware, where the pose is integrated from the wheel command. */
  estimated: boolean
  fault?: boolean
}

/** An arm-camera scan's progress (see almond_axol/jog/scan.py). */
export interface JogScan {
  state: "planning" | "moving" | "looking" | "returning" | "done" | "stopped" | "failed"
  view: number
  views: number
  gaps?: number
  covered?: number
  seen?: number
  message?: string | null
}

/** One line on a scan's progress for the page. */
export function scanLine(scan: JogScan): string {
  const of = `${scan.view} of ${scan.views}`
  switch (scan.state) {
    case "planning":
      return "Finding gaps in the scene…"
    case "moving":
      return `Moving to view ${of}…`
    case "looking":
      return `Looking from view ${of}…`
    case "returning":
      return "Moving the arm back…"
    case "done":
      return (
        scan.message ??
        `Scan done: ${scan.seen ?? scan.views} ${(scan.seen ?? scan.views) === 1 ? "view" : "views"} added to the scene.`
      )
    case "stopped":
      return "Scan stopped."
    default:
      return scan.message ?? "The scan failed."
  }
}

export const scanRunning = (scan: JogScan | null | undefined) =>
  Boolean(scan && ["planning", "moving", "looking", "returning"].includes(scan.state))

/** A plan that moves the lift and base before the arm (see almond_axol/jog/reach.py). */
export interface JogReach {
  /** The lift height to move to (0 lowered to 1 raised), or null to leave it. */
  lift: number | null
  liftFrom: number | null
  /** The base move in metres: forward, left. */
  base: [number, number]
  /** How far the torso rises with the lift (m, negative when it lowers). */
  rise: number
}

/** What a reach plan does before the arm moves, for the plan's line. */
export function reachPlanLine(reach: JogReach): string {
  const cm = (m: number) => `${Math.round(Math.abs(m) * 100)} cm`
  const steps: string[] = []
  if (reach.lift != null && Math.abs(reach.rise) >= 0.005)
    steps.push(`${reach.rise > 0 ? "raises" : "lowers"} the lift ${cm(reach.rise)}`)
  const [forward, left] = reach.base
  const drive: string[] = []
  if (Math.abs(forward) >= 0.005) drive.push(`${cm(forward)} ${forward > 0 ? "forward" : "back"}`)
  if (Math.abs(left) >= 0.005) drive.push(`${cm(left)} ${left > 0 ? "left" : "right"}`)
  if (drive.length) steps.push(`drives ${drive.join(" and ")}`)
  const first = steps.join(", then ")
  return `Out of reach from here. The robot ${first}, then moves the arm.`
}

/** A reach plan running, or how the last one ended. */
export interface JogReachRun {
  state: "lift" | "base" | "settling" | "arm" | "done" | "stopped" | "failed"
  message?: string | null
}

export const reachRunning = (run: JogReachRun | null | undefined) =>
  Boolean(run && ["lift", "base", "settling", "arm"].includes(run.state))

/** One line on a reach plan's progress for the page. */
export function reachLine(run: JogReachRun): string {
  switch (run.state) {
    case "lift":
      return "Moving the lift…"
    case "base":
      return "Driving the base…"
    case "settling":
    case "arm":
      return "Moving the arm…"
    case "done":
      return "Reached the target."
    case "stopped":
      return run.message ?? "Stopped."
    default:
      return run.message ?? "The move failed."
  }
}

/** The motorized head, in radians: pan positive to the left, tilt up. */
export interface JogHeadState {
  pan: number
  tilt: number
  targetPan: number
  targetTilt: number
  limits: { pan: [number, number]; tilt: [number, number] }
  /** False while the motors are off. The angles are still read. */
  powered?: boolean
  /** Why the head stopped, or null while it works. */
  fault: string | null
}

/** A head turn: pan (left) and tilt (up), each -1 to 1. */
export type HeadTurn = [number, number]

export interface JogState {
  running: boolean
  mode?: "sim" | "hardware"
  ready?: boolean
  solverError?: string | null
  hasArms?: boolean
  arms?: { left: number[]; right: number[] } | null
  /** Each gripper's opening, 0 closed to 1 open: left, right. */
  grip?: [number, number] | null
  /** URDF joint values for those openings: the fingers, or the parcel
   *  gripper's plate. Absent from an older server or before the model loads. */
  gripJoints?: Record<string, number> | null
  tips?: { left: JogPose; right: JogPose } | null
  lift?: JogLiftState | null
  base?: JogBaseState | null
  head?: JogHeadState | null
  hold?: { active: boolean; drive: Vec3; lift: number; arms?: Record<JogArm, number[]> }
  /** Per arm: jogging, and held back by a joint limit or the body. */
  armJog?: Record<JogArm, { moving: boolean; limited: boolean }> | null
  /** The move running: a plan of one arm, or both arms going to rest. */
  execution?: { id: number; arm: JogArm | "both"; progress: number } | null
  lastExecution?: { id: number; arm: JogArm | "both"; status: "done" | "stopped" } | null
  /** The arm-camera scan running or last run, or null. */
  scan?: JogScan | null
  /** The reach plan (lift, base, then arm) running or last run, or null. */
  reach?: JogReachRun | null
  /** The VR headset, on a host whose Teleop runs both (absent on an older one). */
  headset?: HeadsetState | null
  /** Who drives the arms now. */
  owner?: ArmOwner
}

/** Who drives the arms: nobody yet, this page, or the VR headset. */
export type ArmOwner = "none" | "page" | "headset"
/** What the headset shows: the full view, or only the controllers. */
export type HeadsetView = "full" | "controllers"

export interface HeadsetState {
  connected: boolean
  /** Arms whose grip is held (the controllers drive them). */
  engaged: Record<JogArm, boolean>
  owner: ArmOwner
  /** How old the newest controller pose is (ms), or null without one. */
  poseAgeMs: number | null
  view: HeadsetView
}

/** The headset error the session sends when the page tries to move the arms. */
export const HEADSET_DRIVING_ERROR =
  "The headset is driving the arms. Release both grips to use this page."

/** A connected headset whose poses are this old (ms) has stopped sending (asleep). */
export const HEADSET_STALE_MS = 2000

const OWNERS: readonly ArmOwner[] = ["none", "page", "headset"]

/** The headset part of a state message, or null when there is none. */
export function parseHeadsetState(raw: unknown): HeadsetState | null {
  if (!raw || typeof raw !== "object") return null
  const h = raw as Record<string, unknown>
  const engaged = (h.engaged ?? {}) as Record<string, unknown>
  const age = h.poseAgeMs
  return {
    connected: h.connected === true,
    engaged: { left: engaged.left === true, right: engaged.right === true },
    owner: OWNERS.includes(h.owner as ArmOwner) ? (h.owner as ArmOwner) : "none",
    poseAgeMs: typeof age === "number" && Number.isFinite(age) ? age : null,
    view: h.view === "controllers" ? "controllers" : "full",
  }
}

/** Who drives the arms, from a state message (an older host has no owner). */
export function armOwner(state: JogState | null | undefined): ArmOwner {
  const owner = state?.owner ?? state?.headset?.owner
  return OWNERS.includes(owner as ArmOwner) ? (owner as ArmOwner) : "none"
}

export type HeadsetTone = "off" | "idle" | "driving" | "stale"

export interface HeadsetSummary {
  tone: HeadsetTone
  /** One to three words for the badge. */
  label: string
  /** What the operator does next, in one sentence. */
  next: string
}

/** The headset's state in words: a badge label and the next step. */
export function headsetSummary(headset: HeadsetState | null | undefined): HeadsetSummary {
  if (!headset?.connected)
    return {
      tone: "off",
      label: "Not connected",
      next: "To drive with the controllers, open axol.almond.bot on the headset and connect.",
    }
  if (headset.poseAgeMs != null && headset.poseAgeMs > HEADSET_STALE_MS)
    return {
      tone: "stale",
      label: "Not sending",
      next: "The headset went to sleep. Press Keep awake, or put it on for a moment.",
    }
  const { left, right } = headset.engaged
  if (left || right)
    return {
      tone: "driving",
      label: left && right ? "Driving both arms" : left ? "Driving left arm" : "Driving right arm",
      next: "To use this page, release both grips.",
    }
  return {
    tone: "idle",
    label: headset.view === "controllers" ? "Controllers only" : "Connected",
    next: "To drive the arms, hold both grips.",
  }
}

/** Who drives one arm, in a word or two, for the ownership row. */
export function armOwnerLabel(arm: JogArm, owner: ArmOwner, headset: HeadsetState | null): string {
  if (owner === "headset") return headset?.engaged[arm] ? "Headset" : "Held by headset"
  if (owner === "page") return "This page"
  return "Free"
}

/** One arm's part of a plan. */
export interface JogArmPlan {
  target: JogPose
  reached: JogPose
  reachable: boolean
  positionError: number
  orientationError: number
  joints: number[]
  start: number[]
  path: Vec3[]
  /** The 3D scene kept this arm from reaching a target it could reach
   * without it. */
  blocked?: boolean
}

/** A planned move of one arm or both: each arm's result under `arms`, and
 * the first arm's at the top level as well. */
export interface JogPlan extends JogArmPlan {
  id: number
  arm: JogArm | "both"
  arms: Partial<Record<JogArm, JogArmPlan>>
  duration: number
  /** The plan kept the arms clear of the 3D scene. */
  avoided?: boolean
  /** The lift and base move first: the arm's plan is from where they end. */
  reach?: JogReach | null
}

/** Each arm's part of a plan, from `arms` (or the top level of a plan
 * without it). */
export function planArms(plan: JogPlan): Partial<Record<JogArm, JogArmPlan>> {
  if (plan.arms && Object.keys(plan.arms).length) return plan.arms
  return plan.arm === "both" ? {} : { [plan.arm]: plan }
}

/** The closest reachable pose for a target, solved live while it is dragged. */
export interface JogPreview {
  seq: number
  arm: JogArm
  target: JogPose
  reached: JogPose
  reachable: boolean
  positionError: number
  orientationError: number
  joints: number[]
  /** The pose kept clear of the 3D scene. */
  avoided?: boolean
  /** The 3D scene kept the gripper from a target it could reach without it. */
  blocked?: boolean
}

/** A held command: normalized base velocity, lift direction and gripper jogs. */
export interface JogHold {
  drive: Vec3
  lift: -1 | 0 | 1
  arms?: Partial<Record<JogArm, JogTwist>>
  armFrame?: JogFrame
  /** Gripper jog speed, 0 to 1. */
  armSpeed?: number
  head?: HeadTurn
}

export const IDLE_HOLD: JogHold = { drive: [0, 0, 0], lift: 0 }
export const NO_TWIST: JogTwist = [0, 0, 0, 0, 0, 0]
/** Hold commands go out this often while the page is connected. */
export const HOLD_PERIOD_MS = 50
/** A preview that hasn't come back in this long is given up on. */
export const PREVIEW_TIMEOUT_MS = 1000

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), init)
  const body = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(body.error ?? `Request failed (${res.status})`)
  return body as T
}

const post = <T>(path: string, body?: unknown) =>
  request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  })

export const fetchJogState = () => request<JogState>("/api/jog/state")

/** How a plan or preview treats the 3D scene: by default the arms keep
 * clear of it while it runs. */
export interface JogPlanOptions {
  avoidScene?: boolean
  /** An opening per gripper (0 closed to 1 open) to move to while the move runs. */
  grips?: Partial<Record<JogArm, number>>
  /** When one arm can't reach its target, move the lift and base first. */
  reach?: boolean
}

const sceneOption = ({ avoidScene = true }: JogPlanOptions = {}) =>
  avoidScene ? {} : { avoidScene: false }

export const planJogMove = (arm: JogArm, pose: JogPose, options?: JogPlanOptions) =>
  post<JogPlan>("/api/jog/plan", {
    arm,
    position: pose.position,
    quaternion: pose.quaternion,
    ...sceneOption(options),
  })

/** Plan one move taking each given arm to its target, both together. */
/** Plan one move to each target. `grips` in the options opens or closes a
 * gripper (0 closed to 1 open) while the move runs. */
export const planJogMoves = (targets: Partial<Record<JogArm, JogPose>>, options?: JogPlanOptions) =>
  post<JogPlan>("/api/jog/plan", {
    targets: Object.fromEntries(
      Object.entries(targets).map(([arm, pose]) => [
        arm,
        { position: pose.position, quaternion: pose.quaternion },
      ])
    ),
    ...sceneOption(options),
    ...(options?.grips && Object.keys(options.grips).length ? { grips: options.grips } : {}),
    ...(options?.reach ? { reach: true } : {}),
  })

/** Move the wrist cameras to fill gaps in the scene. Stop it with cancelJogMove. */
export const startJogScan = () => post<{ started: boolean }>("/api/jog/scan")

/** Move a gripper to an opening, 0 closed to 1 open. */
export const setJogGrip = (arm: JogArm, opening: number) =>
  post<{ arm: JogArm; opening: number }>("/api/jog/grip", { arm, opening })

export const executeJogPlan = (id: number) =>
  post<{ id: number; duration: number }>("/api/jog/execute", { id })

export const cancelJogMove = () => post<{ stopped: boolean }>("/api/jog/cancel")

/** Move both arms to the rest pose; `id` is null when they are already there.
 * It runs like an executed plan: cancelJogMove stops it. */
export interface JogRestMove {
  id: number | null
  duration: number
  /** Whether the move goes around the 3D scene. */
  avoided?: boolean
  /** False when the scene stopped the arms short of rest. */
  reached?: boolean
}

/** Move both arms to rest, around the 3D scene unless `avoidScene` is false. */
export const goToRest = (options?: JogPlanOptions) =>
  post<JogRestMove>("/api/jog/rest", sceneOption(options))

/** Turn the motorized head back to straight ahead. */
export const centerHead = () => post<{ ok: boolean }>("/api/jog/head/center")

/**
 * Drive pad geometry: a pointer at (dx, dy) pixels from the pad centre, on a
 * pad of radius `radius`, as a normalized base command. Screen up is forward
 * (+x) and screen left is +y; the vector is clipped to the unit circle and
 * scaled by `speed` (0 to 1). Inside the centre `dead` fraction it is zero.
 */
export function padCommand(dx: number, dy: number, radius: number, speed = 1, dead = 0.08): Vec3 {
  if (!(radius > 0)) return [0, 0, 0]
  let forward = -dy / radius
  let left = -dx / radius
  const length = Math.hypot(forward, left)
  if (length < dead) return [0, 0, 0]
  if (length > 1) {
    forward /= length
    left /= length
  }
  const scale = Math.max(0, Math.min(1, speed))
  return [forward * scale, left * scale, 0]
}

/** What the keyboard or a game controller asks the base and lift for: a pad
 * command (forward, left), a turn (-1 right to 1 left) and a lift direction. */
export interface OtherDrive {
  pad: Vec3
  turn: number
  lift: -1 | 0 | 1
}

export const NO_DRIVE: OtherDrive = { pad: [0, 0, 0], turn: 0, lift: 0 }

/** Keys that drive the base and the lift, by `KeyboardEvent.code` (the key's
 * position, so W A S D sit in the same place on every layout): W A S D move,
 * the left and right arrows turn in place, the up and down arrows raise and
 * lower the lift. */
export const DRIVE_KEYS: ReadonlySet<string> = new Set([
  "KeyW",
  "KeyA",
  "KeyS",
  "KeyD",
  "ArrowLeft",
  "ArrowRight",
  "ArrowUp",
  "ArrowDown",
])

/** The command for the drive keys held down. Diagonals are no faster than
 * straight, and opposite keys cancel. */
export function keyDrive(held: ReadonlySet<string>, speed = 1): OtherDrive {
  const forward = Number(held.has("KeyW")) - Number(held.has("KeyS"))
  const left = Number(held.has("KeyA")) - Number(held.has("KeyD"))
  const scale = Math.max(0, Math.min(1, speed)) / (Math.hypot(forward, left) || 1)
  const turn = Number(held.has("ArrowLeft")) - Number(held.has("ArrowRight"))
  const lift = (Number(held.has("ArrowUp")) - Number(held.has("ArrowDown"))) as -1 | 0 | 1
  return { pad: [forward * scale + 0, left * scale + 0, 0], turn, lift }
}

/** How far a game controller stick must move before it drives (a resting
 * stick drifts a few percent). */
export const STICK_DEADZONE = 0.15

function deadzone(value: number): number {
  const magnitude = Math.abs(value)
  if (!Number.isFinite(value) || magnitude <= STICK_DEADZONE) return 0
  return (Math.sign(value) * Math.min(1, magnitude - STICK_DEADZONE)) / (1 - STICK_DEADZONE)
}

/** What a game controller's sticks control: the base (no shoulder button
 * held), the selected gripper's position (LT held) or its rotation (RT held). */
export type GamepadMode = "drive" | "move" | "turn"

/** How far a trigger must be pulled (0 to 1) to count as held. */
export const TRIGGER_HELD = 0.5

export interface GamepadControls {
  mode: GamepadMode
  /** The base and lift command (the base is still while a shoulder is held). */
  drive: OtherDrive
  /** The selected gripper's jog twist, -1 to 1 per axis (see JogTwist). */
  twist: JogTwist
  /** The arm the D-pad's left or right selects, while pressed. */
  pick: JogArm | null
}

/** Read a game controller the browser maps to the standard layout (a Logitech
 * pad in D mode on a Mac, where X mode has no driver). Unscaled: the page's
 * speed limits apply when it is combined.
 *
 * - No shoulder button: the left stick drives Jelly (forward, left), the
 *   right stick's left and right turns it in place.
 * - LT held: the left stick moves the gripper forward, back, left and right,
 *   the right stick's up and down moves it up and down.
 * - RT held: the left stick rolls and pitches the gripper, the right stick's
 *   left and right turns it (yaw).
 * - The D-pad's up and down (buttons 12 and 13) raise and lower the lift, its
 *   left and right (14 and 15) select the left or right arm.
 */
export function gamepadControls(
  axes: readonly number[],
  buttons: readonly { pressed: boolean; value?: number }[] = []
): GamepadControls {
  const axis = (i: number) => (Number.isFinite(axes[i]) ? axes[i] : 0)
  const pressed = (i: number) => Boolean(buttons[i]?.pressed)
  // A trigger (LT 6, RT 7) counts as held past half travel, so a light touch
  // or a resting trigger never takes over the sticks.
  const held = (i: number) => {
    const value = buttons[i]?.value
    return Number.isFinite(value) ? (value as number) > TRIGGER_HELD : pressed(i)
  }
  const x = axis(0)
  const y = axis(1)
  const length = Math.hypot(x, y)
  const scale = length > 0 ? deadzone(length) / length : 0
  // Stick right and up are +1 here; the standard layout reports down as +.
  const leftRight = x * scale + 0
  const leftUp = -y * scale + 0
  const rightRight = deadzone(axis(2)) + 0
  const rightUp = -deadzone(axis(3)) + 0
  const lift = (Number(pressed(12)) - Number(pressed(13))) as -1 | 0 | 1
  const mode: GamepadMode = held(6) ? "move" : held(7) ? "turn" : "drive"
  const still: Vec3 = [0, 0, 0]
  const drive: OtherDrive =
    mode === "drive"
      ? { pad: [leftUp, -leftRight + 0, 0], turn: -rightRight + 0, lift }
      : { pad: still, turn: 0, lift }
  const twist: JogTwist =
    mode === "move"
      ? [leftUp, -leftRight + 0, rightUp, 0, 0, 0]
      : mode === "turn"
        ? [0, 0, 0, leftRight, leftUp, -rightRight + 0]
        : [...NO_TWIST]
  const pick: JogArm | null = pressed(14) ? "left" : pressed(15) ? "right" : null
  return { mode, drive, twist, pick }
}

/** Combine the drive pad and the turn controls into one held command. ``turn``
 * is -1 (right) to 1 (left). */
export function combineHold(pad: Vec3, turn: number, lift: -1 | 0 | 1, speed = 1): JogHold {
  const scale = Math.max(0, Math.min(1, speed))
  const clipped = Math.max(-1, Math.min(1, Number.isFinite(turn) ? turn : 0))
  return { drive: [pad[0], pad[1], clipped * scale], lift }
}

/** Add one arm's gripper jog to a held command. */
export function withArmJog(
  hold: JogHold,
  arm: JogArm,
  twist: readonly number[],
  frame: JogFrame,
  speed: number
): JogHold {
  const clip = (v: number) => Math.max(-1, Math.min(1, Number.isFinite(v) ? v : 0))
  return {
    ...hold,
    arms: { [arm]: NO_TWIST.map((_, i) => clip(twist[i] ?? 0)) as JogTwist },
    armFrame: frame,
    armSpeed: Math.max(0, clip(speed)),
  }
}

/** Gripper-tip error in millimetres and degrees, for the plan readout. */
export function describePlanError(plan: Pick<JogPlan, "positionError" | "orientationError">) {
  return {
    mm: plan.positionError * 1000,
    degrees: (plan.orientationError * 180) / Math.PI,
  }
}

/** The lift joint value in the URDF for a raised fraction (0 = fully raised). */
export function liftJointValue(raised: number | null | undefined, travel: number): number {
  if (raised == null || !Number.isFinite(raised)) return 0
  return (1 - Math.max(0, Math.min(1, raised))) * travel
}

function finiteOrNull(value: number | null | undefined): number | null {
  return value != null && Number.isFinite(value) ? value : null
}

/** The lift height (fraction of travel, 1 = fully raised) Jelly's idle lift
 *  link reports, or null when the link is down or the lift is not homed. */
export function jellyLiftRaised(jelly: JellyStatus | null | undefined): number | null {
  const lift = jelly?.lift
  const status = lift?.connected ? lift.status : null
  if (!status?.homed) return null
  const percent = finiteOrNull(status.heightPercent)
  return percent == null ? null : percent / 100
}

/** The lift height the robot reports right now: the running session's, else
 *  the idle lift link's (no session runs, so the link has the lift). */
export function reportedLiftRaised(
  state: JogState | null,
  jelly: JellyStatus | null | undefined
): number | null {
  if (state) return finiteOrNull(state.lift?.raised)
  return jellyLiftRaised(jelly)
}

const IDLE_LIFT = { velocity: 0, moving: false }

/**
 * The state the 3D view draws. The model's lift must stand where the real
 * lift is, or the live lidar scan of the robot sits off the model: drawn
 * fully raised over a lift that is down by a quarter, the arms float some
 * 15 cm above their own scan. So when the session has no lift height (none
 * runs, or the lift has not reported yet), the view takes `knownRaised`,
 * the last height the robot reported, from the session or the idle lift
 * link. With no session the result carries only that lift height.
 */
export function viewState(state: JogState | null, knownRaised: number | null): JogState | null {
  const known = finiteOrNull(knownRaised)
  if (state) {
    if (known == null || finiteOrNull(state.lift?.raised) != null) return state
    return { ...state, lift: { ...IDLE_LIFT, ...state.lift, raised: known } }
  }
  return known == null ? null : { running: false, lift: { ...IDLE_LIFT, raised: known } }
}

const JOINT_SUFFIXES = ["s1_0", "s2_0", "s3_0", "e1_0", "e2_0", "w1_0", "w2_0"]

/** Joint values the URDF should show for a jog state (and an optional plan
 *  or preview, for one arm). */
export function jointValuesFor(
  state: JogState | null,
  liftTravel: number,
  ghost?: Partial<Record<JogArm, { joints: number[] }>> | null
): Record<string, number> {
  const values: Record<string, number> = {}
  for (const side of ["left", "right"] as const) {
    const joints = state?.arms?.[side]
    if (!joints) continue
    JOINT_SUFFIXES.forEach((suffix, i) => {
      values[`${side}_${suffix}`] = joints[i] ?? 0
    })
  }
  for (const side of ["left", "right"] as const) {
    const joints = ghost?.[side]?.joints
    if (!joints) continue
    JOINT_SUFFIXES.forEach((suffix, i) => {
      values[`${side}_${suffix}`] = joints[i] ?? 0
    })
  }
  for (const [name, value] of Object.entries(state?.gripJoints ?? {})) {
    if (Number.isFinite(value)) values[name] = value
  }
  const lift = liftJointValue(state?.lift?.raised, liftTravel)
  values.lift = lift
  values.lift_2 = lift
  if (state?.head) {
    values.head_pan_0 = state.head.pan
    values.head_tilt_0 = state.head.tilt
  }
  if (state?.base) {
    values.base_x = state.base.x
    values.base_y = state.base.y
    values.base_yaw = state.base.yaw
  }
  return values
}

/**
 * Preview requests, latest first: at most one is on the wire, and while it
 * is, newer targets for the same arm replace each other until its answer
 * comes back (or it times out). Each arm keeps its latest target, and the
 * arm waiting longest goes next, so dragging both targets previews both.
 * Sequence numbers only grow, so the server can drop anything older than
 * what it has seen and the page never shows an older answer over a newer
 * one for an arm.
 */
export class PreviewQueue {
  private seq = 0
  private inFlight = 0
  private sentAt = 0
  private shown: Record<JogArm, number> = { left: 0, right: 0 }
  private sent = new Map<number, JogArm>()
  private pending: Partial<
    Record<JogArm, { seq: number; pose: JogPose; options?: JogPlanOptions }>
  > = {}

  private readonly timeoutMs: number

  constructor(timeoutMs = PREVIEW_TIMEOUT_MS) {
    this.timeoutMs = timeoutMs
  }

  /** Queue a target, replacing any not yet sent. */
  request(arm: JogArm, pose: JogPose, options?: JogPlanOptions) {
    this.seq += 1
    this.pending[arm] = { seq: this.seq, pose, options }
  }

  /** The preview message to send at time `now` (ms), if one is due. */
  next(now: number) {
    const waiting = (["left", "right"] as const).filter((a) => this.pending[a])
    if (!waiting.length) return null
    if (this.inFlight && now - this.sentAt < this.timeoutMs) return null
    const arm = waiting.reduce((a, b) => (this.pending[a]!.seq <= this.pending[b]!.seq ? a : b))
    const { seq, pose, options } = this.pending[arm]!
    delete this.pending[arm]
    this.inFlight = seq
    this.sentAt = now
    this.sent.set(seq, arm)
    return {
      type: "preview",
      seq,
      arm,
      position: pose.position,
      quaternion: pose.quaternion,
      ...sceneOption(options),
    }
  }

  /** An answer arrived; true if it is newer than any shown for its arm, so show it. */
  answer(seq: number, failed = false) {
    if (seq === this.inFlight) this.inFlight = 0
    const arm = this.sent.get(seq)
    for (const old of this.sent.keys()) if (old <= seq) this.sent.delete(old)
    if (failed || !arm || seq <= this.shown[arm]) return false
    this.shown[arm] = seq
    return true
  }

  /** The link dropped: nothing is on the wire any more. */
  reconnected() {
    this.inFlight = 0
  }
}

/** The hold message for a held command. */
export function holdMessage(hold: JogHold) {
  return {
    type: "hold",
    drive: hold.drive,
    lift: hold.lift,
    ...(hold.arms ? { arms: hold.arms } : {}),
    ...(hold.armFrame ? { armFrame: hold.armFrame } : {}),
    ...(hold.head ? { head: hold.head } : {}),
    ...(hold.armSpeed != null ? { armSpeed: hold.armSpeed } : {}),
  }
}

/**
 * Live link to the jog session.
 *
 * While `enabled`, opens `/api/jog/ws`, sends `holdRef.current` every
 * {@link HOLD_PERIOD_MS} (zeros included, so a release ramps down like the
 * real controllers) and returns the latest state the server pushes. Closing
 * the socket, hiding the tab or losing focus stops the base, lift and arms:
 * the server treats a silent page as a dead command source.
 *
 * `requestPreview` asks for the IK preview of a target. At most one request
 * is on the wire; while it is, newer targets replace each other and the
 * latest goes out when the answer comes back, so previews keep up with
 * whatever the host can solve. `previews` holds the newest answer per arm.
 */
export function useJogLink(enabled: boolean, holdRef: { current: JogHold }) {
  const [state, setState] = useState<JogState | null>(null)
  const [connected, setConnected] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [previews, setPreviews] = useState<Partial<Record<JogArm, JogPreview>>>({})
  const socketRef = useRef<WebSocket | null>(null)
  const queueRef = useRef<PreviewQueue | null>(null)
  const queue = () => (queueRef.current ??= new PreviewQueue())

  const flushPreview = useCallback(() => {
    const ws = socketRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN) return
    const message = (queueRef.current ??= new PreviewQueue()).next(performance.now())
    if (message) ws.send(JSON.stringify(message))
  }, [])

  const requestPreview = useCallback(
    (arm: JogArm, pose: JogPose, options?: JogPlanOptions) => {
      ;(queueRef.current ??= new PreviewQueue()).request(arm, pose, options)
      flushPreview()
    },
    [flushPreview]
  )

  useEffect(() => {
    if (!enabled) return
    let closed = false
    let retry: ReturnType<typeof setTimeout> | undefined
    let timer: ReturnType<typeof setInterval> | undefined

    const connect = () => {
      const ws = new WebSocket(`${wsBaseUrl()}/api/jog/ws`)
      socketRef.current = ws
      ws.onopen = () => {
        setConnected(true)
        queue().reconnected()
        flushPreview()
        timer = setInterval(() => {
          if (ws.readyState !== WebSocket.OPEN) return
          const hold = document.hidden ? IDLE_HOLD : holdRef.current
          ws.send(JSON.stringify(holdMessage(hold)))
          // Recovers a preview whose answer was lost.
          flushPreview()
        }, HOLD_PERIOD_MS)
      }
      ws.onmessage = (event) => {
        const message = JSON.parse(event.data)
        if (message.type === "state") {
          const next = message as JogState
          if (next.headset !== undefined) next.headset = parseHeadsetState(next.headset)
          setState(next)
        } else if (message.type === "error") setError(message.error)
        else if (message.type === "preview") {
          if (queue().answer(message.seq, Boolean(message.error))) {
            const preview = message as JogPreview
            setPreviews((current) => ({ ...current, [preview.arm]: preview }))
          }
          flushPreview()
        }
      }
      ws.onclose = () => {
        clearInterval(timer)
        setConnected(false)
        if (!closed) retry = setTimeout(connect, 1000)
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(retry)
      clearInterval(timer)
      socketRef.current?.close()
      socketRef.current = null
    }
  }, [enabled, holdRef, flushPreview])

  return { state, connected: enabled && connected, error, previews, requestPreview }
}
