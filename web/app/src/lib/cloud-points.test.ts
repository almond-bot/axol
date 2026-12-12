import { PerspectiveCamera, Vector4 } from "three"
import { describe, expect, it } from "vitest"
import {
  CLOUD_HIDE_GLSL,
  CloudPoints,
  LiveCloudPoints,
  MAX_LIVE_CLOUDS,
  cloudBounds,
  cloudHideUniforms,
  cloudViewUniforms,
  lensUV,
  poseMatrix,
  setCloudView,
} from "./cloud-points"
import type { CloudFrame, LiveClouds, VideoLens } from "./scene-clouds"

const K = [100, 100, 3.5, 2.5]

function frame(slot: string, seq: number, z = 1): CloudFrame {
  const width = 8
  const height = 6
  return {
    epoch: 1,
    seq,
    t: 0,
    slot,
    width,
    height,
    K: K as CloudFrame["K"],
    m: [1, 0, 0, 0.5, 0, 1, 0, 0, 0, 0, 1, 1],
    depth: new Float32Array(width * height).fill(z),
    image: new Blob(),
    imageWidth: 16,
    imageHeight: 12,
    lens: null,
  }
}

const image = { width: 16, height: 12 } as unknown as HTMLCanvasElement

describe("CloudPoints", () => {
  it("draws one point per depth cell at the frame's pose", () => {
    const points = new CloudPoints(cloudViewUniforms())
    expect(points.ready).toBe(false)
    points.setDepth(frame("overhead", 1))
    expect(points.points.geometry.drawRange.count).toBe(8 * 6)
    expect(points.points.matrix.elements[12]).toBeCloseTo(0.5)
    expect(points.points.matrix.elements[14]).toBeCloseTo(1)
    expect((points.uniforms.uK.value as Vector4).toArray()).toEqual(K)
    expect(points.ready).toBe(false)
    points.setImage(image)
    expect(points.ready).toBe(true)
    const tex = points.depthTexture!
    points.setDepth(frame("overhead", 2, 2))
    // The same grid size reuses the texture.
    expect(points.depthTexture).toBe(tex)
    expect((tex.image.data as Float32Array)[0]).toBe(2)
    points.dispose()
    expect(points.depthTexture).toBeNull()
  })

  it("bounds a grid's points for culling", () => {
    const sphere = cloudBounds(frame("overhead", 1, 2), 1)!
    expect(sphere.center.z).toBeCloseTo(2)
    expect(sphere.radius).toBeGreaterThan(0.05)
    expect(cloudBounds({ ...frame("x", 1), depth: new Float32Array(48) })).toBeNull()
  })

  it("draws a length L at distance z as L * scale / z pixels", () => {
    const view = cloudViewUniforms()
    const camera = new PerspectiveCamera(90, 1, 0.1, 10)
    setCloudView(view, camera, 1000, 128)
    // 90° vertical field of view: 1 m at 1 m fills half the height.
    expect(view.uScale.value).toBeCloseTo(500)
    expect(view.uMaxPoint.value).toBe(128)
  })

  it("turns a pose's 12 numbers into a matrix", () => {
    const m = poseMatrix([0, -1, 0, 1, 1, 0, 0, 2, 0, 0, 1, 3])
    expect(m.elements.slice(12, 15)).toEqual([1, 2, 3])
  })
})

describe("LiveCloudPoints", () => {
  function store(slots: string[], fresh = true): LiveClouds {
    const clouds = new Map(
      slots.map((slot, i) => [slot, { frame: frame(slot, i + 1), image, fromVideo: false, at: 0 }])
    )
    return { clouds, fresh: () => fresh } as unknown as LiveClouds
  }

  it("draws each camera's cloud and hides what the first cameras cover", () => {
    const hide = cloudHideUniforms()
    const live = new LiveCloudPoints(cloudViewUniforms(), hide)
    const s = store(["right_arm", "overhead", "left_arm", "extra"])
    live.sync(s, 0)
    expect(live.size).toBe(4)
    expect(live.group.children.every((c) => c.visible)).toBe(true)
    // By slot: extra, left_arm, overhead hide; right_arm only draws.
    expect(hide.uCloudOn.value).toEqual([1, 1, 1])
    expect(hide.uCloudDepth0.value).toBe(live.get("extra")!.depthTexture)
    expect(hide.uCloudDepth2.value).toBe(live.get("overhead")!.depthTexture)
    // The hide maps scene points into the camera: the inverse pose.
    expect(hide.uCloudFromScene.value[0].elements[12]).toBeCloseTo(-0.5)
    expect(hide.uCloudK.value[1].toArray()).toEqual(K)
    // A camera that went away is dropped, a new frame replaces the old.
    s.clouds.delete("extra")
    s.clouds.set("overhead", { frame: frame("overhead", 9, 3), image, fromVideo: false, at: 0 })
    live.sync(s, 0)
    expect(live.size).toBe(3)
    const depth = live.get("overhead")!.depthTexture!.image.data as Float32Array
    expect(depth[0]).toBe(3)
    live.dispose()
    expect(hide.uCloudOn.value).toEqual([0, 0, 0])
  })

  it("hides a stale camera's cloud, and it stops hiding the voxels", () => {
    const hide = cloudHideUniforms()
    const live = new LiveCloudPoints(cloudViewUniforms(), hide)
    live.sync(store(["overhead"], false), 0)
    expect(live.group.children[0].visible).toBe(false)
    expect(hide.uCloudOn.value[0]).toBe(0)
  })

  it("sizes the hide shader for the depth cameras", () => {
    expect(MAX_LIVE_CLOUDS).toBe(3)
    expect(CLOUD_HIDE_GLSL).toContain("bool cloudHides(vec3 p)")
    expect(CLOUD_HIDE_GLSL).toContain("uCloudDepth2")
  })
})

describe("lensUV", () => {
  // The ZED X Mini lens in tests/test_scene_live.py (left eye, HD1200), and
  // where almond_axol.scene.clouds.video_uv puts these points of a 960 x 600
  // grid with K = (367.5, 367.4, 479.5, 299.5).
  const lens: VideoLens = {
    width: 1920,
    height: 1200,
    K: [734.95, 734.77, 947.04, 607.01],
    dist: [0.10938, 0.06317, -0.00021, -0.00016, -0.03925, 0.11709, 0.1135, -0.0526],
    R: [
      0.9999943375587463, 0.001776345307007432, -0.002849636133760214, -0.0017732069827616215,
      0.9999977946281433, 0.0011034371564164758, 0.002851590048521757, -0.0010983779793605208,
      0.9999953508377075,
    ],
    maxR2: 3.9441959857940674,
  }
  const Kg = [367.5, 367.4, 479.5, 299.5]
  const cases: [number, number, number, number][] = [
    [0, 0, 0.041754, 0.057977],
    [479.5, 299.5, 0.49242, 0.506934],
    [959, 599, 0.940421, 0.952561],
    [100, 500, 0.118887, 0.82382],
    [900, 40, 0.894454, 0.108072],
    [3, 300, 0.030557, 0.508754],
  ]

  it("maps grid cells into the raw video as the server does", () => {
    for (const [x, y, u, v] of cases) {
      const uv = lensUV(lens, Kg, x, y)
      expect(uv).not.toBeNull()
      // Within a tenth of a pixel of the 1920 x 1200 eye.
      expect(Math.abs(uv![0] - u) * 1920).toBeLessThan(0.1)
      expect(Math.abs(uv![1] - v) * 1200).toBeLessThan(0.1)
    }
  })

  it("leaves out what the video doesn't cover", () => {
    expect(lensUV(lens, Kg, -2000, 300)).toBeNull()
    expect(lensUV(lens, Kg, 480, 5000)).toBeNull()
  })
})
