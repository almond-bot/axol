import type { QuaternionLike, Vector3Like } from "three"

export enum AxolState {
  Teleop = "teleop",
  DataCollection = "data_collection",
  Recording = "recording",
  Saving = "saving",
  Error = "error",
}

/**
 * Operating mode the server locks the headset HUD to, pushed once on connect as
 * `{"type":"mode","value":...}`. "teleop" (from `axol teleop`) hides the
 * data-collection + recording controls; "data_collection" (from `axol
 * collect-data`) allows recording but not switching back to plain teleop.
 */
export type AxolMode = "teleop" | "data_collection"

/**
 * Controller-pose convention selected by the host independently of the HUD
 * operating mode. Relative is the legacy Axol target-ray/body-elbow mapping;
 * absolute is the calibrated grip-space mapping used by Mantis.
 */
export type AxolPoseMode = "relative" | "absolute"

/**
 * Pose producer selected by the host. A tracker-owned session keeps connected
 * Quest clients view-only; null preserves the unrestricted legacy policy.
 */
export type AxolPoseSourceKind = "webxr" | "tracker" | null

/**
 * Which episode action a HUD confirmation popup is gating while recording:
 * stopping to save the episode ("save", armed by A) or discarding it to
 * re-record ("discard", armed by X). Null when no confirmation is pending.
 */
export type ConfirmAction = "save" | "discard"

/**
 * A fault alert pushed by the server whenever something other than the
 * operator stopped the arms following the controllers (a contact stop, a
 * camera fault during recording, a lost headset signal, a session error).
 * `title` says what happened and `detail` what to do next. `kind` names the
 * cause. The headset shows it until the server clears it (null).
 */
export type AxolAlert = { kind: string; title: string; detail: string }

/** Parse a server `alert` value; anything malformed reads as no alert. */
export function parseAxolAlert(value: unknown): AxolAlert | null {
  if (value === null || typeof value !== "object") return null
  const { kind, title, detail } = value as Record<string, unknown>
  if (typeof title !== "string" || title === "") return null
  return {
    kind: typeof kind === "string" ? kind : "",
    title,
    detail: typeof detail === "string" ? detail : "",
  }
}

export enum AxolConnectionStatus {
  Idle = "idle",
  Connecting = "connecting",
  Open = "open",
  Error = "error",
  Failed = "failed",
}

export type AxolPoseData = {
  l_ee: { position: Vector3Like; quaternion: QuaternionLike }
  r_ee: { position: Vector3Like; quaternion: QuaternionLike }
  l_elbow: Vector3Like
  r_elbow: Vector3Like
  l_lock: boolean
  r_lock: boolean
  l_grip: number
  r_grip: number
  reset: boolean
  state: AxolState
  /** Monotonic per logical pose source, including page reloads. */
  seq?: number
  /** Capture timestamp (ms, `performance.now()`) for server-side interpolation. */
  t?: number
  /** Left thumbstick x, [-1, 1], right = +1 — Jelly strafe. */
  l_stick_x?: number
  /** Left thumbstick y, [-1, 1], pushed forward = -1 — Jelly drive. */
  l_stick_y?: number
  /** Right thumbstick x, [-1, 1], right = +1 — Jelly rotation. */
  r_stick_x?: number
  /** Right thumbstick y, [-1, 1], pushed forward = -1 — Jelly lift (forward = up); in box mode the grip width instead (forward = wider). */
  r_stick_y?: number
  /** Left thumbstick pressed in — in box mode, lift down while held. */
  l_stick_click?: boolean
  /**
   * Right thumbstick pressed in — in box mode, lift up while held (a quick
   * tap of either stick switches the grasp instead; only a hold runs the lift).
   * Both sticks clicked together toggle box mode (the headset sends the `set` message
   * itself, see `AxolVRClient.onBothStickClick`).
   */
  r_stick_click?: boolean
  /** Right controller A held, in plain teleop only: the stow (box mode's, or tucking the arms with the parcel gripper). */
  stow?: boolean
  /** What the headset draws (see `AxolViewMode`). Older headsets omit it. */
  view?: AxolViewMode
}

/**
 * What the headset draws while it streams controller poses: "full" (camera
 * feeds, 3D scene and map) or "controllers" (the **Controllers only** toggle:
 * poses keep streaming, but the feeds, scene and point clouds are closed, for
 * a headset that sits on a stand off the operator's head).
 */
export type AxolViewMode = "full" | "controllers"

/**
 * What the teleop server offers next to the teleop socket, announced as
 * `{"type":"scene","value":AxolSceneAnnounce}` on connect (and replayed on
 * `session-config-request`). `scene` and `lidar` are socket paths on the VR
 * port, or null when the robot has no depth cameras or no lidar. `nav` is
 * true when the headset may drive to waypoints (a lidar and a saved map).
 * An older server announces nothing: the headset hides these features.
 */
export type AxolSceneAnnounce = {
  scene: string | null
  lidar: string | null
  nav: boolean
}

/** Re-engage behaviour (the `reengage` live setting): "clutch" — a re-engaging
 * arm stays put and the controller's current pose becomes its origin (you match
 * the arm); "ramp" — the arm eases out to where the controller is under the
 * mapping from its previous engage (the arm matches you). */
export type AxolReengage = "clutch" | "ramp"

/**
 * One live session setting as published by the server (see `AxolSettings`).
 * The schema is rendered generically by the HUD and the control panel: a
 * boolean is a toggle, a select cycles/lists its `options`, a number steps
 * between `min` and `max` by `step`.
 */
export type AxolSettingDef = {
  key: string
  label: string
  type: "boolean" | "select" | "number"
  help: string
  options: string[]
  min: number | null
  max: number | null
  step: number | null
  unit: string
  /** The section the control panel files it under ("Arms", "Haptics",
   * "Box mode"). Absent from an older server: treat it as "Arms". */
  group?: string
  /** Key of a boolean setting this one only matters under; hidden while that
   * setting is off. */
  requires?: string | null
}

/**
 * The server's live session settings, pushed as
 * `{"type":"settings","value":AxolSettings}` on connect and after every change
 * (from any client). Change one with `{"type":"set","key","value"}` — see
 * `useAxolSettings`; a boolean key also takes the value `"toggle"`, flipped
 * server-side against the value the server holds. The value set includes at
 * least `reengage` (`AxolReengage`); `box_mode` (boolean) and the other
 * `box_*` keys only when the robot has the parcel gripper (box mode exists
 * only there).
 */
export type AxolSettings = {
  schema: AxolSettingDef[]
  values: Record<string, boolean | number | string>
}

/**
 * Live joint state the teleop server pushes ~20x/s as
 * `{"type":"joints","value":AxolJointState}` — drives the headset's live
 * robot model and the HUD's box-mode readout. `q` maps URDF joint names (e.g.
 * `left_s1_0`) to radians; grips are normalised 0 (closed) – 1 (open), and
 * `grip_joints` holds the URDF joint values they put each gripper at (its
 * fingers, or the parcel gripper's plate; empty from an older server). `urdf`
 * names this Axol's model under the server's `/urdf` mount and `lift` is
 * Jelly's lift height as a fraction of its travel (1 = fully raised; null
 * without a lift); both are null from an older server. `head` is the motorized
 * head's measured angles in radians (pan positive to the left, tilt positive
 * up), null without one. `pair` is the gripper-pair geometry from
 * the IK worker: `aligned` when the grippers already form the box-mode pair
 * (fingers forward, a flat face toward each other across a box-mode-sized gap
 * — a good moment to switch to box mode), `width` in metres, `grasp` the
 * grasp in force (`"flush"` / `"straight"`), `elbow` the elbows-out angle
 * (degrees) the sticks may have jogged, `squeeze` the clamp force (N per
 * arm) the pair is pressing a box with (0 when not pressing; null from an
 * older server) and `trim` the extra inward yaw (degrees) the squeeze trim
 * has added so the blade tips press as hard as the roots (null from an
 * older server). Null until the worker's first report.
 */
export type AxolJointState = {
  q: Record<string, number>
  l_grip: number
  r_grip: number
  grip_joints: Record<string, number>
  engaged: boolean
  urdf: string | null
  lift: number | null
  head: { pan: number; tilt: number } | null
  pair: {
    aligned: boolean
    width: number
    grasp: string
    elbow: number | null
    squeeze: number | null
    trim: number | null
  } | null
}

/**
 * The direction that means straight ahead for the robot's head, in the
 * headset's reference space (radians, yaw positive to the left, pitch positive
 * up): where the head camera's screen rests.
 */
export type AxolHeadNeutral = { yaw: number; pitch: number }
