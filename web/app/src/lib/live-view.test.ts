import { inflateSync } from "node:zlib"
import { describe, expect, it } from "vitest"
import {
  gradientDecode,
  inflate,
  liveMessageKind,
  liveTriangleOk,
  liveTriangles,
  liveVertex,
  LIVE_STALE_MS,
  LiveView,
  parseLiveFrame,
  parseLiveSetup,
  type LiveFrame,
  type LiveSetup,
} from "./live-view"
import { Matrix4 } from "three"
import { LIVE_HIDE_GLSL, LiveMesh, liveHideUniforms } from "./live-mesh"

// From almond_axol.scene.live.encode_setup / encode_frame: a 6 x 4 grid with
// K = (5, 5, 2.5, 1.5), cell-center UVs and no UV at (0, 0); a frame at 1 m
// with no depth at (x 2, y 1), 1.002 m at (1, 2) and 1.5 m at (5, 3), the
// camera at (0.1, -0.2, 1.25), setup 7, epoch 3, seq 11, t 1234.5.
const SETUP_B64 =
  "TFZTMQcAAAAGAAQAAACgQAAAoEAAACBAAADAP292ZXJoZWFkAAAAAAAAAAAsAAAAeAH7/5/RYZUWCK7WChNd9YqBAPj/n1EBriTh/3042wHOYvhvj2ADAGUEDWs="
const FRAME_B64 =
  "TFZGMQcAAAADAAAACwAAAAYABAAAAAAAAEqTQAAAgD8AAAAAAAAAAM3MzD0AAAAAAACAPwAAAADNzEy+AAAAAAAAAAAAAIA/AACgPyEAAAB4AXvBzIACJP68gIowMTxjlvgDkfz3nwnM+MIIAKLtB94="

function bytes(b64: string): ArrayBuffer {
  const raw = Buffer.from(b64, "base64")
  return raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer
}

const unzip = async (data: Uint8Array) => new Uint8Array(inflateSync(data))

describe("live view protocol", () => {
  it("tells the two messages from anything else", () => {
    expect(liveMessageKind(bytes(SETUP_B64))).toBe("setup")
    expect(liveMessageKind(bytes(FRAME_B64))).toBe("frame")
    expect(liveMessageKind(new TextEncoder().encode("SCN1....").buffer)).toBeNull()
    expect(liveMessageKind(new ArrayBuffer(2))).toBeNull()
  })

  it("reads a setup written by the server", async () => {
    const setup = (await parseLiveSetup(bytes(SETUP_B64), unzip))!
    expect(setup).toMatchObject({ setup: 7, slot: "overhead", width: 6, height: 4 })
    expect(setup.K).toEqual([5, 5, 2.5, 1.5])
    expect(setup.uv[0]).toBe(-1)
    expect(setup.uv[1]).toBe(-1)
    // Grid vertex (3, 2): the middle of its cell, as fractions of the eye.
    const i = (2 * 6 + 3) * 2
    expect(setup.uv[i]).toBeCloseTo(3.5 / 6, 4)
    expect(setup.uv[i + 1]).toBeCloseTo(2.5 / 4, 4)
  })

  it("reads a frame written by the server", async () => {
    const frame = (await parseLiveFrame(bytes(FRAME_B64), unzip))!
    expect(frame).toMatchObject({ setup: 7, epoch: 3, seq: 11, t: 1234.5, width: 6, height: 4 })
    expect(frame.m[3]).toBeCloseTo(0.1, 6)
    expect(frame.m[7]).toBeCloseTo(-0.2, 6)
    expect(frame.m[11]).toBeCloseTo(1.25, 6)
    expect(frame.m[0]).toBe(1)
    expect(frame.depth[0]).toBe(1)
    expect(frame.depth[1 * 6 + 2]).toBe(0)
    expect(frame.depth[2 * 6 + 1]).toBeCloseTo(1.002, 6)
    expect(frame.depth[3 * 6 + 5]).toBe(1.5)
  })

  it("decodes with the browser's own inflate", async () => {
    if (typeof DecompressionStream === "undefined") return
    const frame = await parseLiveFrame(bytes(FRAME_B64), inflate)
    expect(frame?.depth[0]).toBe(1)
  })

  it("rejects cut or wrong messages", async () => {
    const buf = bytes(FRAME_B64)
    expect(await parseLiveFrame(buf.slice(0, buf.byteLength - 3), unzip)).toBeNull()
    expect(await parseLiveFrame(bytes(SETUP_B64), unzip)).toBeNull()
    expect(await parseLiveSetup(bytes(FRAME_B64), unzip)).toBeNull()
    const bad = new Uint8Array(buf.slice(0))
    bad[bad.length - 5] ^= 0xff
    expect(await parseLiveFrame(bad.buffer, unzip)).toBeNull()
  })

  it("undoes the gradient predictor, wrapping at 16 bits", () => {
    // a = [[1, 2], [3, 65535]]: residuals a - left - up + upleft (mod 2^16).
    const residual = new Uint16Array([1, 1, 2, (65535 - 3 - 2 + 1) & 0xffff])
    const [plane] = gradientDecode(new Uint8Array(residual.buffer), 2, 2)
    expect([...plane]).toEqual([1, 2, 3, 65535])
    expect(() => gradientDecode(new Uint8Array(6), 2, 2)).toThrow()
  })
})

describe("LiveView", () => {
  function store() {
    let now = 0
    const view = new LiveView({ inflate: unzip, now: () => now })
    return { view, tick: (ms: number) => (now += ms) }
  }

  it("holds the newest frame for its setup, and goes stale", async () => {
    const { view, tick } = store()
    let calls = 0
    view.subscribe(() => calls++)
    // A frame before its setup is dropped.
    await view.accept(bytes(FRAME_B64))
    expect(view.frame).toBeNull()
    await view.accept(bytes(SETUP_B64))
    await view.accept(bytes(FRAME_B64))
    expect(view.frame?.seq).toBe(11)
    expect(view.fresh()).toBe(true)
    expect(calls).toBe(2)
    tick(LIVE_STALE_MS + 1)
    expect(view.fresh()).toBe(false)
    // Anything else on the socket is not its business.
    await view.accept(new TextEncoder().encode("SCN1").buffer)
    expect(calls).toBe(2)
  })

  it("drops a frame for another setup, and everything on clear", async () => {
    const { view } = store()
    await view.accept(bytes(SETUP_B64))
    const other = new Uint8Array(bytes(FRAME_B64))
    other[4] = 8 // setup 8
    await view.accept(other.buffer)
    expect(view.frame).toBeNull()
    // A message still decoding when the view clears is thrown away.
    const pending = view.accept(bytes(FRAME_B64))
    view.clear()
    await pending
    expect(view.setup).toBeNull()
    expect(view.frame).toBeNull()
    expect(view.fresh()).toBe(false)
  })
})

describe("live mesh", () => {
  async function decoded(): Promise<[LiveSetup, LiveFrame]> {
    const setup = (await parseLiveSetup(bytes(SETUP_B64), unzip))!
    const frame = (await parseLiveFrame(bytes(FRAME_B64), unzip))!
    return [setup, frame]
  }

  it("keeps triangles on a surface and drops steps and holes", () => {
    expect(liveTriangleOk(1, 1.01, 1.02)).toBe(true)
    expect(liveTriangleOk(1, 1, 1.5)).toBe(false)
    expect(liveTriangleOk(0, 1, 1)).toBe(false)
    // A coarser grid allows a larger step between its vertices.
    expect(liveTriangleOk(1, 1, 1.1)).toBe(false)
    expect(liveTriangleOk(1, 1, 1.1, 2)).toBe(true)
  })

  it("places a grid vertex along its ray", () => {
    expect(liveVertex([5, 5, 2.5, 1.5], 2.5, 1.5, 2)).toEqual([0, 0, 2])
    expect(liveVertex([5, 5, 2.5, 1.5], 5, 1.5, 2)).toEqual([1, 0, 2])
  })

  it("builds the triangles the GPU draws", async () => {
    const [setup, frame] = await decoded()
    const tris = liveTriangles(setup, frame)
    // 5 x 3 cells, two triangles each, less those touching (0,0) without a UV,
    // (2,1) without depth and (5,3) across the step.
    const all = 5 * 3 * 2
    const touches = (v: number) => {
      let n = 0
      for (let t = 0; t < tris.length; t += 3)
        if (tris[t] === v || tris[t + 1] === v || tris[t + 2] === v) n++
      return n
    }
    expect(tris.length % 3).toBe(0)
    expect(touches(0)).toBe(0)
    expect(touches(1 * 6 + 2)).toBe(0)
    expect(touches(3 * 6 + 5)).toBe(0)
    // (0,0) is in 1 triangle, (2,1) in 6, (5,3) in 1.
    expect(tris.length / 3).toBe(all - 1 - 6 - 1)
    expect(liveTriangles(setup, frame, 2).length / 3).toBeLessThan(tris.length / 3)
  })

  it("loads a setup and frame into one instanced mesh", async () => {
    const [setup, frame] = await decoded()
    const live = new LiveMesh()
    expect(live.ready).toBe(false)
    live.setSetup(setup)
    expect(live.mesh.geometry.instanceCount).toBe(5 * 3)
    live.setFrame(frame)
    expect(live.mesh.matrix.elements[12]).toBeCloseTo(0.1, 6)
    expect(live.mesh.matrix.elements[14]).toBeCloseTo(1.25, 6)
    expect(live.ready).toBe(false)
    live.setVideo({} as never, true)
    expect(live.ready).toBe(true)
    expect(live.mesh.material.uniforms.uUvRect.value).toEqual([0, 0, 0.5, 1])
    // A frame for another setup is ignored.
    live.setFrame({ ...frame, setup: 8, seq: 12, m: Array(12).fill(0) })
    expect(live.mesh.matrix.elements[12]).toBeCloseTo(0.1, 6)
    const half = new LiveMesh(2)
    half.setSetup(setup)
    expect(half.mesh.geometry.instanceCount).toBe(2 * 1)
    live.dispose()
    half.dispose()
  })

  it("tells the scene's points where the live view hides them", async () => {
    const [setup, frame] = await decoded()
    const hide = liveHideUniforms()
    const live = new LiveMesh(1, hide)
    live.setSetup(setup)
    live.setFrame(frame)
    expect(hide.uLiveDepth.value).not.toBeNull()
    expect(hide.uLiveSize.value.toArray()).toEqual([setup.width, setup.height])
    expect(hide.uLiveK.value.toArray()).toEqual([...setup.K])
    // The scene-to-camera matrix undoes the frame's pose.
    const round = new Matrix4().multiplyMatrices(hide.uLiveFromScene.value, live.mesh.matrix)
    round.elements.forEach((v, i) => expect(v).toBeCloseTo(new Matrix4().elements[i], 6))
    // Points hide only while the surface shows.
    live.show(true)
    expect(hide.uLiveOn.value).toBe(0)
    live.setVideo({} as never, false)
    live.show(true)
    expect(hide.uLiveOn.value).toBe(1)
    live.show(false)
    expect(hide.uLiveOn.value).toBe(0)
    live.show(true)
    live.dispose()
    expect(hide.uLiveOn.value).toBe(0)
    expect(LIVE_HIDE_GLSL).toContain("bool liveHides(vec3 p)")
  })
})
