/**
 * Viewing the Teleop page's 3D view from one of the robot's cameras.
 *
 * Each camera has an optical link in the robot's URDF (ROS convention: +Z
 * forward, +X right, +Y down). A three.js camera looks down its own -Z with
 * +Y up, so the view camera is the optical frame turned half a turn about
 * its X axis. The links exist for mono wrist cameras too, so the view works
 * without depth.
 */
import { Matrix4, Quaternion, Vector3 } from "three"

/** Where the 3D view looks from: the free orbit view, or a robot camera. */
export type ViewFrom = "free" | "head" | "left_wrist" | "right_wrist"

export interface CameraViewSource {
  key: Exclude<ViewFrom, "free">
  label: string
  /** The camera's slot in the camera settings. */
  slot: "overhead" | "left_arm" | "right_arm"
  /** The URDF link at the camera's (left) lens, ROS optical convention. */
  link: string
  /** Horizontal and vertical field of view (degrees) when the scene doesn't
   *  report the camera's own. */
  fov: [number, number]
}

/**
 * The robot's cameras, head first. Field-of-view defaults: the head ZED X
 * Mini Wide (2.2 mm lens) and the Camera Kit's ZED X One S wrist cameras,
 * drawn as a pinhole view about as wide as their images.
 */
export const CAMERA_VIEWS: readonly CameraViewSource[] = [
  {
    key: "head",
    label: "Head camera",
    slot: "overhead",
    link: "head_camera_left_optical",
    fov: [110, 80],
  },
  {
    key: "left_wrist",
    label: "Left wrist",
    slot: "left_arm",
    link: "left_wrist_camera_optical",
    fov: [100, 70],
  },
  {
    key: "right_wrist",
    label: "Right wrist",
    slot: "right_arm",
    link: "right_wrist_camera_optical",
    fov: [100, 70],
  },
]

export const VIEW_FROM_KEY = "axolTeleopViewFrom"

const VIEW_KEYS: readonly string[] = ["free", ...CAMERA_VIEWS.map((v) => v.key)]

/** The remembered View from choice, or Free. */
export function loadViewFrom(): ViewFrom {
  try {
    const value = localStorage.getItem(VIEW_FROM_KEY)
    return value && VIEW_KEYS.includes(value) ? (value as ViewFrom) : "free"
  } catch {
    return "free"
  }
}

export function saveViewFrom(view: ViewFrom) {
  try {
    localStorage.setItem(VIEW_FROM_KEY, view)
  } catch {
    // A remembered choice is a convenience.
  }
}

/**
 * The camera views this robot offers: its model has the camera's link, and
 * the camera is set up (`slots`, or every camera when unknown).
 */
export function cameraViewsFor(
  links: Iterable<string> | null,
  slots: readonly string[] | null
): CameraViewSource[] {
  if (!links) return []
  const have = new Set(links)
  return CAMERA_VIEWS.filter((v) => have.has(v.link) && (!slots || slots.includes(v.slot)))
}

/** The choice the view can show: a camera the robot doesn't offer falls back to Free. */
export function shownViewFrom(view: ViewFrom, offered: readonly CameraViewSource[]): ViewFrom {
  return view === "free" || offered.some((v) => v.key === view) ? view : "free"
}

// The optical frame to the three.js camera frame: half a turn about X.
const OPTICAL_TO_THREE = new Quaternion(1, 0, 0, 0)

/**
 * Pose a three.js camera at an optical link: `link` is the link's world
 * matrix. Writes the camera's world position and orientation.
 */
export function opticalToThreeCamera(
  link: Matrix4,
  position: Vector3,
  quaternion: Quaternion
): void {
  const scale = new Vector3()
  link.decompose(position, quaternion, scale)
  quaternion.multiply(OPTICAL_TO_THREE)
}

/** Largest vertical field of view the view uses (degrees). */
export const MAX_VIEW_FOV = 120

/**
 * The vertical field of view (degrees) that shows the camera's whole image
 * in a view of `aspect` (width / height): the camera's own vertical one, or
 * wider when the view is narrower than the image.
 */
export function viewFov(fov: [number, number], aspect: number): number {
  const [h, v] = fov
  const rad = (d: number) => (d * Math.PI) / 180
  const fromH = aspect > 0 ? (2 * Math.atan(Math.tan(rad(h) / 2) / aspect) * 180) / Math.PI : v
  return Math.min(MAX_VIEW_FOV, Math.max(v, fromH))
}

/** The scene's reported field of view for a slot, or the camera's default. */
export function cameraFov(
  source: CameraViewSource,
  reported: readonly { slot: string; fov: [number, number] }[]
): [number, number] {
  const fov = reported.find((c) => c.slot === source.slot)?.fov
  return fov && fov[0] > 1 && fov[1] > 1 ? fov : source.fov
}
