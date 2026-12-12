/**
 * The live view on the scene socket: the head camera's newest depth map as a
 * surface, colored from the head camera's video (`almond_axol/scene/live.py`
 * has the server side and the full message layout).
 *
 * Two binary messages, both little-endian, sent only to a viewer that asks
 * (`"live": true` in its view message):
 *
 * - `LVS1` setup, once per camera grid: the grid size, its rectified
 *   intrinsics, the camera slot, and per grid vertex where it lands in the
 *   raw left eye of the video (fractions of the eye, from the top left).
 * - `LVF1` frame, each fused depth frame: the setup it uses, the scene epoch,
 *   the capture time, the camera pose in the scene frame and the depth (mm).
 *
 * Both payloads are zlib (`DecompressionStream("deflate")`) of u16 planes
 * coded with the gradient predictor: decoding is a running sum along each
 * row, then down each column, modulo 2^16.
 *
 * {@link LiveView} holds the newest setup and frame for the render loop,
 * outside React, like `SceneCloud` holds the chunks.
 */

export const LIVE_SETUP_HEADER = 48
export const LIVE_FRAME_HEADER = 80
export const LIVE_UV_SCALE = 65534
export const LIVE_UV_NONE = 0xffff
/** The live view hides when its newest depth frame or video frame is older (ms). */
export const LIVE_STALE_MS = 500
/**
 * A triangle is dropped when its depths differ by more than this share of the
 * nearest one per grid step: a step from a cup to the table behind it, not a
 * surface seen at a slant.
 */
export const LIVE_JUMP = 0.06

export type LiveKind = "setup" | "frame"

export interface LiveSetup {
  setup: number
  slot: string
  width: number
  height: number
  /** Rectified pinhole `[fx, fy, cx, cy]` in grid pixels. */
  K: [number, number, number, number]
  /** `width * height * 2` fractions of the raw left eye (u, v from the top left); -1 outside it. */
  uv: Float32Array
}

export interface LiveFrame {
  setup: number
  epoch: number
  seq: number
  /** Capture time on the robot (s, its own clock). */
  t: number
  /** `T_scene_cam`: top three rows of the 4x4, row-major. */
  m: number[]
  /** `width * height` metres, row-major; 0: no depth. */
  depth: Float32Array
  width: number
  height: number
}

export type Inflate = (data: Uint8Array) => Promise<Uint8Array>

const MAGIC: Record<string, LiveKind> = { LVS1: "setup", LVF1: "frame" }

/** `"setup"`, `"frame"`, or null for any other message. */
export function liveMessageKind(buf: ArrayBuffer): LiveKind | null {
  if (buf.byteLength < 4) return null
  const b = new Uint8Array(buf, 0, 4)
  return MAGIC[String.fromCharCode(b[0], b[1], b[2], b[3])] ?? null
}

/** zlib (RFC 1950) inflate with the browser's own decoder. */
export async function inflate(data: Uint8Array): Promise<Uint8Array> {
  const stream = new Response(data as BodyInit).body!.pipeThrough(
    new DecompressionStream("deflate")
  )
  return new Uint8Array(await new Response(stream).arrayBuffer())
}

/**
 * Undo the gradient predictor on `count` planes of `w * h` u16 values packed
 * little-endian in `bytes`.
 */
export function gradientDecode(bytes: Uint8Array, w: number, h: number, count = 1): Uint16Array[] {
  if (bytes.byteLength !== count * w * h * 2)
    throw new Error("live view payload has the wrong size")
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const planes: Uint16Array[] = []
  for (let p = 0; p < count; p++) {
    const out = new Uint16Array(w * h)
    const base = p * w * h
    for (let y = 0; y < h; y++) {
      let run = 0
      const row = y * w
      for (let x = 0; x < w; x++) {
        run = (run + view.getUint16((base + row + x) * 2, true)) & 0xffff
        out[row + x] = y > 0 ? (out[row - w + x] + run) & 0xffff : run
      }
    }
    planes.push(out)
  }
  return planes
}

/** A decoded `LVS1`, or null when the message is malformed. */
export async function parseLiveSetup(
  buf: ArrayBuffer,
  unzip: Inflate = inflate
): Promise<LiveSetup | null> {
  if (buf.byteLength < LIVE_SETUP_HEADER || liveMessageKind(buf) !== "setup") return null
  const v = new DataView(buf)
  const width = v.getUint16(8, true)
  const height = v.getUint16(10, true)
  const K: [number, number, number, number] = [
    v.getFloat32(12, true),
    v.getFloat32(16, true),
    v.getFloat32(20, true),
    v.getFloat32(24, true),
  ]
  const name = new Uint8Array(buf, 28, 16)
  const end = name.indexOf(0)
  const slot = new TextDecoder().decode(end < 0 ? name : name.subarray(0, end))
  const n = v.getUint32(44, true)
  if (buf.byteLength !== LIVE_SETUP_HEADER + n || width < 2 || height < 2) return null
  let planes: Uint16Array[]
  try {
    planes = gradientDecode(
      await unzip(new Uint8Array(buf, LIVE_SETUP_HEADER, n)),
      width,
      height,
      2
    )
  } catch {
    return null
  }
  const [u, w] = planes
  const uv = new Float32Array(width * height * 2)
  for (let i = 0; i < width * height; i++) {
    const none = u[i] === LIVE_UV_NONE || w[i] === LIVE_UV_NONE
    uv[i * 2] = none ? -1 : u[i] / LIVE_UV_SCALE
    uv[i * 2 + 1] = none ? -1 : w[i] / LIVE_UV_SCALE
  }
  return { setup: v.getUint32(4, true), slot, width, height, K, uv }
}

/** A decoded `LVF1`, or null when the message is malformed. */
export async function parseLiveFrame(
  buf: ArrayBuffer,
  unzip: Inflate = inflate
): Promise<LiveFrame | null> {
  if (buf.byteLength < LIVE_FRAME_HEADER || liveMessageKind(buf) !== "frame") return null
  const v = new DataView(buf)
  const width = v.getUint16(16, true)
  const height = v.getUint16(18, true)
  const m: number[] = []
  for (let i = 0; i < 12; i++) m.push(v.getFloat32(28 + i * 4, true))
  const n = v.getUint32(76, true)
  if (buf.byteLength !== LIVE_FRAME_HEADER + n || width < 2 || height < 2) return null
  let mm: Uint16Array
  try {
    ;[mm] = gradientDecode(await unzip(new Uint8Array(buf, LIVE_FRAME_HEADER, n)), width, height)
  } catch {
    return null
  }
  const depth = new Float32Array(width * height)
  for (let i = 0; i < depth.length; i++) depth[i] = mm[i] / 1000
  return {
    setup: v.getUint32(4, true),
    epoch: v.getUint32(8, true),
    seq: v.getUint32(12, true),
    t: v.getFloat64(20, true),
    m,
    depth,
    width,
    height,
  }
}

/**
 * The newest live view setup and frame, for the render loop. Messages decode
 * in arrival order; a frame for a setup it doesn't hold is dropped.
 */
export class LiveView {
  setup: LiveSetup | null = null
  frame: LiveFrame | null = null
  /** `now()` when the frame arrived. */
  frameAt = -Infinity
  /** Ticks on every new setup or frame. */
  version = 0

  private chain: Promise<void> = Promise.resolve()
  private generation = 0
  private listeners = new Set<() => void>()
  private readonly unzip: Inflate
  private readonly now: () => number

  constructor(options: { inflate?: Inflate; now?: () => number } = {}) {
    this.unzip = options.inflate ?? inflate
    this.now = options.now ?? (() => performance.now())
  }

  /** Take a live view message off the socket. Returns the decode, for tests. */
  accept(buf: ArrayBuffer): Promise<void> {
    const kind = liveMessageKind(buf)
    if (!kind) return Promise.resolve()
    const generation = this.generation
    this.chain = this.chain.then(async () => {
      if (kind === "setup") {
        const setup = await parseLiveSetup(buf, this.unzip)
        if (!setup || generation !== this.generation) return
        this.setup = setup
        this.frame = null
      } else {
        const frame = await parseLiveFrame(buf, this.unzip)
        if (!frame || generation !== this.generation) return
        const setup = this.setup
        if (!setup || frame.setup !== setup.setup) return
        if (frame.width !== setup.width || frame.height !== setup.height) return
        this.frame = frame
        this.frameAt = this.now()
      }
      this.version += 1
      for (const listener of this.listeners) listener()
    })
    return this.chain
  }

  /** Whether there is a frame newer than {@link LIVE_STALE_MS}. */
  fresh(now = this.now()): boolean {
    return this.setup !== null && this.frame !== null && now - this.frameAt <= LIVE_STALE_MS
  }

  clear() {
    this.generation += 1
    this.setup = null
    this.frame = null
    this.frameAt = -Infinity
    this.version += 1
    for (const listener of this.listeners) listener()
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }
}

/**
 * Whether the triangle with these three depths (m) is drawn: all have depth
 * and they agree within {@link LIVE_JUMP} of the nearest, per grid step.
 * Mirrors the live mesh's vertex shader (`lib/live-mesh.ts`).
 */
export function liveTriangleOk(a: number, b: number, c: number, stride = 1): boolean {
  const lo = Math.min(a, b, c)
  const hi = Math.max(a, b, c)
  return lo > 0 && hi - lo <= LIVE_JUMP * stride * lo
}

/** Grid vertex `(x, y)` at depth `d` in the camera's optical frame (m). */
export function liveVertex(
  K: readonly number[],
  x: number,
  y: number,
  d: number
): [number, number, number] {
  return [((x - K[2]) / K[0]) * d, ((y - K[3]) / K[1]) * d, d]
}

/**
 * The triangles the live mesh draws, as grid vertex indices (three per
 * triangle), every `stride` grid cells. Two per cell: (0,0) (1,0) (0,1) and
 * (1,0) (1,1) (0,1). The GPU builds the same from the depth texture; this is
 * its reference.
 */
export function liveTriangles(setup: LiveSetup, frame: LiveFrame, stride = 1): Uint32Array {
  const { width: w, height: h, uv } = setup
  const d = frame.depth
  const out: number[] = []
  const ok = (i: number) => uv[i * 2] >= 0
  for (let y = 0; y + stride < h; y += stride) {
    for (let x = 0; x + stride < w; x += stride) {
      const a = y * w + x
      const b = a + stride
      const c = a + stride * w
      const e = c + stride
      for (const [i, j, k] of [
        [a, b, c],
        [b, e, c],
      ]) {
        if (ok(i) && ok(j) && ok(k) && liveTriangleOk(d[i], d[j], d[k], stride)) out.push(i, j, k)
      }
    }
  }
  return Uint32Array.from(out)
}
