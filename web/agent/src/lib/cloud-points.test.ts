import { Matrix4, Object3D, PerspectiveCamera, Vector4 } from "three"
import { describe, expect, it } from "vitest"
import {
  CLOUD_HIDE_GLSL,
  CloudPoints,
  LiveCloudPoints,
  MAX_LIVE_CLOUDS,
  cloudBounds,
  cloudHideUniforms,
  cloudViewUniforms,
  liveHide,
  poseMatrix,
  scanHideShader,
  setCloudView,
} from "./cloud-points"
import type { CloudFrame, LiveClouds } from "./scene-clouds"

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
      slots.map((slot, i) => [slot, { frame: frame(slot, i + 1), image, at: 0 }])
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
    s.clouds.set("overhead", { frame: frame("overhead", 9, 3), image, at: 0 })
    live.sync(s, 0)
    expect(live.size).toBe(3)
    const depth = live.get("overhead")!.depthTexture!.image.data as Float32Array
    expect(depth[0]).toBe(3)
    live.dispose()
    expect(hide.uCloudOn.value).toEqual([0, 0, 0])
  })

  it("lines a camera up with its fix, and leaves the others where they are", () => {
    const hide = cloudHideUniforms()
    const live = new LiveCloudPoints(cloudViewUniforms(), hide)
    const s = store(["left_arm", "overhead"])
    live.sync(s, 0)
    const before = live.get("left_arm")!.points.matrix.clone()
    const fix = [1, 0, 0, 0.01, 0, 1, 0, 0, 0, 0, 1, 0.02]
    live.sync(s, 0, [{ slot: "left_arm", fix }, { slot: "overhead" }])
    const at = live.get("left_arm")!.points.matrix
    expect(at.elements).toEqual(before.clone().multiply(poseMatrix(fix)).elements)
    // What it hides, and the points it draws, move with it.
    expect(hide.uCloudFromScene.value[0].elements).toEqual(at.clone().invert().elements)
    expect(live.get("left_arm")!.uniforms.uSceneFromCam.value.elements).toEqual(at.elements)
    expect(live.get("overhead")!.points.matrix.elements).toEqual(before.elements)
    // The server stopped sending it: back to the camera's own pose.
    live.sync(s, 0, [{ slot: "left_arm" }])
    expect(live.get("left_arm")!.points.matrix.elements).toEqual(before.elements)
  })

  it("draws a surface two cameras see from the nearer one only", () => {
    const hide = cloudHideUniforms()
    const live = new LiveCloudPoints(cloudViewUniforms(), hide)
    live.sync(store(["left_arm", "overhead"]), 0)
    const head = live.get("overhead")!.points.material
    // It looks at the other clouds, through the same uniforms, never at its own.
    expect(head.defines).toEqual({ LIVE: 1 })
    expect(head.uniforms.uSelf.value).toBe(1)
    expect(head.uniforms.uCloudDepth0).toBe(hide.uCloudDepth0)
    expect(head.vertexShader).toContain("cloudShown(at, z, uSelf)")
    expect(head.vertexShader).toContain("c.z >= z")
  })

  it("leaves out lidar points on a surface a camera shows", () => {
    const hide = liveHide()
    const own = { uToScene: { value: new Matrix4() }, uHideOn: { value: 0 } }
    const shader = {
      uniforms: {} as Record<string, unknown>,
      vertexShader: "void main() {\n#include <fog_vertex>\n}",
    }
    scanHideShader(hide, own)(shader as never)
    expect(shader.uniforms.uToScene).toBe(own.uToScene)
    expect(shader.uniforms.uCloudDepth0).toBe(hide.uniforms.uCloudDepth0)
    expect(shader.vertexShader).toContain("cloudShown((uToScene")
    // Placed in its own frame; without a scene drawn, nothing is left out.
    const scan = new Object3D()
    hide.place(scan, own)
    expect(own.uHideOn.value).toBe(0)
    hide.attach(new Object3D())
    hide.place(scan, own)
    expect(own.uHideOn.value).toBe(1)
    expect(hide.toScene.uHideOn.value).toBe(0)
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
