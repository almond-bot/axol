import { afterEach, describe, expect, it } from "vitest"
import { Euler, Matrix4, PerspectiveCamera, Quaternion, Vector3 } from "three"
import {
  CAMERA_VIEWS,
  MAX_VIEW_FOV,
  VIEW_FROM_KEY,
  cameraFov,
  cameraViewsFor,
  loadViewFrom,
  opticalToThreeCamera,
  saveViewFrom,
  shownViewFrom,
  viewFov,
} from "./camera-view"

const close = (a: Vector3, b: Vector3) => expect(a.distanceTo(b)).toBeLessThan(1e-9)

/** A camera posed at an optical link, as the view does it. */
function cameraAt(link: Matrix4) {
  const camera = new PerspectiveCamera()
  opticalToThreeCamera(link, camera.position, camera.quaternion)
  camera.updateMatrixWorld()
  return camera
}

describe("opticalToThreeCamera", () => {
  it("looks along the optical +Z with the image's +Y down", () => {
    const camera = cameraAt(new Matrix4())
    // three.js looks down its -Z; its +Y is up on screen, +X right.
    close(new Vector3(0, 0, -1).applyQuaternion(camera.quaternion), new Vector3(0, 0, 1))
    close(new Vector3(0, 1, 0).applyQuaternion(camera.quaternion), new Vector3(0, -1, 0))
    close(new Vector3(1, 0, 0).applyQuaternion(camera.quaternion), new Vector3(1, 0, 0))
  })

  it("follows a posed link: position, forward, right and down", () => {
    const rotation = new Quaternion().setFromEuler(new Euler(0.4, -1.1, 2.3, "ZYX"))
    const at = new Vector3(0.2, -0.5, 1.3)
    const link = new Matrix4().compose(at, rotation, new Vector3(1, 1, 1))
    const camera = cameraAt(link)
    close(camera.position, at)
    const optical = (x: number, y: number, z: number) =>
      new Vector3(x, y, z).applyQuaternion(rotation)
    close(new Vector3(0, 0, -1).applyQuaternion(camera.quaternion), optical(0, 0, 1))
    close(new Vector3(0, -1, 0).applyQuaternion(camera.quaternion), optical(0, 1, 0))
    close(new Vector3(1, 0, 0).applyQuaternion(camera.quaternion), optical(1, 0, 0))
  })

  it("puts a point in front of the camera in the middle of the image", () => {
    const rotation = new Quaternion().setFromEuler(new Euler(-2.6, 0, Math.PI))
    const link = new Matrix4().compose(new Vector3(0.1, 0.4, 1.2), rotation, new Vector3(1, 1, 1))
    const camera = cameraAt(link)
    // A point 1 m along the optical axis, and one a little toward image +Y.
    const ahead = new Vector3(0, 0, 1).applyMatrix4(link)
    const below = new Vector3(0, 0.1, 1).applyMatrix4(link)
    const ndc = ahead.clone().project(camera)
    expect(ndc.x).toBeCloseTo(0, 9)
    expect(ndc.y).toBeCloseTo(0, 9)
    // Optical +Y is down in the image: lower on screen.
    expect(below.clone().project(camera).y).toBeLessThan(0)
  })
})

describe("viewFov", () => {
  it("uses the camera's vertical field of view when the view is as wide", () => {
    const aspect = Math.tan((110 * Math.PI) / 360) / Math.tan((80 * Math.PI) / 360)
    expect(viewFov([110, 80], aspect)).toBeCloseTo(80, 6)
    expect(viewFov([110, 80], aspect * 2)).toBeCloseTo(80, 6)
  })

  it("opens up in a narrow view so the whole image width shows", () => {
    const fov = viewFov([90, 60], 1)
    expect(fov).toBeCloseTo(90, 6)
    expect(viewFov([170, 100], 0.5)).toBe(MAX_VIEW_FOV)
  })
})

describe("cameraFov", () => {
  const wrist = CAMERA_VIEWS.find((v) => v.key === "left_wrist")!
  it("prefers the scene's reported field of view", () => {
    expect(cameraFov(wrist, [{ slot: "left_arm", fov: [92, 61] }])).toEqual([92, 61])
  })
  it("falls back to the camera's default when none, or an empty one, is reported", () => {
    expect(cameraFov(wrist, [])).toEqual(wrist.fov)
    expect(cameraFov(wrist, [{ slot: "left_arm", fov: [0, 0] }])).toEqual(wrist.fov)
    expect(cameraFov(wrist, [{ slot: "overhead", fov: [92, 61] }])).toEqual(wrist.fov)
  })
})

describe("View from", () => {
  afterEach(() => localStorage.clear())
  const links = ["root", "head_camera_left_optical", "left_wrist_camera_optical"]

  it("offers the cameras the model has, and on a real robot the ones set up", () => {
    expect(cameraViewsFor(null, null)).toEqual([])
    expect(cameraViewsFor(links, null).map((v) => v.key)).toEqual(["head", "left_wrist"])
    expect(cameraViewsFor(links, ["left_arm", "right_arm"]).map((v) => v.key)).toEqual([
      "left_wrist",
    ])
  })

  it("falls back to Free for a camera that isn't offered", () => {
    const offered = cameraViewsFor(links, null)
    expect(shownViewFrom("left_wrist", offered)).toBe("left_wrist")
    expect(shownViewFrom("right_wrist", offered)).toBe("free")
    expect(shownViewFrom("head", [])).toBe("free")
    expect(shownViewFrom("free", [])).toBe("free")
  })

  it("remembers the choice, and reads anything else as Free", () => {
    expect(loadViewFrom()).toBe("free")
    saveViewFrom("head")
    expect(loadViewFrom()).toBe("head")
    localStorage.setItem(VIEW_FROM_KEY, "ceiling")
    expect(loadViewFrom()).toBe("free")
  })
})
