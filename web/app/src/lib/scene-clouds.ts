/**
 * Live point clouds on the scene socket: each depth camera's newest depth
 * frame, colored from the camera's image of the same moment
 * (`almond_axol/scene/clouds.py` has the server side and the full message
 * layout).
 *
 * One binary message, little-endian, sent only to a viewer that asks
 * (`"clouds": true` in its view message):
 *
 * - `LPC2`, a frame: the scene epoch, a sequence number, the capture time,
 *   the depth grid with its intrinsics, the camera pose in the scene frame,
 *   the camera slot, an optional lens block (flags bit 0) and an optional
 *   JPEG of the same field of view. Image pixel `(u, v)` sits at grid
 *   position `((u + 0.5) * w / iw - 0.5, (v + 0.5) * h / ih - 0.5)`.
 *
 * A frame without a JPEG is colored from the camera's video: the lens block
 * maps each depth cell into the raw video frame (`cloud-points.ts`), and
 * {@link CloudVideo} finds the video frame of the same exposure. The page
 * asks for frames without JPEGs (`"video": [slots]`) only for the cameras
 * {@link CloudVideo} can do this for; the others keep their JPEGs.
 *
 * {@link LiveClouds} holds each camera's newest frame and its decoded image
 * for the render loop, outside React, like `SceneCloud` holds the chunks.
 */
import { CloudVideo, type VideoImage } from "@/lib/cloud-video"
import { inflate, type Inflate } from "@/lib/live-view"

export const CLOUD_HEADER = 120
export const CLOUD_LENS_SIZE = 96
export const CLOUD_FLAG_LENS = 1
/** Depth steps are millimetres out to this (mm), then grow as the square of
 * the depth (see {@link decodeCloudDepth}). */
export const CLOUD_NEAR_MM = 1000
/** A camera's cloud hides when its newest frame is older than this (ms):
 * long enough to bridge full-size frames on a slow link. */
export const CLOUD_STALE_MS = 3000

/** Where the depth grid lands in the camera's raw video (one eye). */
export interface VideoLens {
  /** The eye's size (px) the intrinsics are given at. */
  width: number
  height: number
  /** `[fx, fy, cx, cy]` of the raw eye (px). */
  K: [number, number, number, number]
  /** OpenCV's rational model: k1 k2 p1 p2 k3 k4 k5 k6. */
  dist: number[]
  /** Rectified rays into the lens frame, 3x3 row-major. */
  R: number[]
  /** Largest squared normalized radius the distortion holds to. */
  maxR2: number
}

export interface CloudFrame {
  epoch: number
  seq: number
  /** Capture time on the robot (s, its own clock). */
  t: number
  slot: string
  /** Depth grid size. */
  width: number
  height: number
  /** Rectified pinhole `[fx, fy, cx, cy]` in grid pixels. */
  K: [number, number, number, number]
  /** `T_scene_cam`: top three rows of the 4x4, row-major (optical frame). */
  m: number[]
  /** `width * height` metres, row-major; 0: no depth. */
  depth: Float32Array
  /** The color image (JPEG) covering the grid's field of view; null: color
   * from the video through `lens`. */
  image: Blob | null
  imageWidth: number
  imageHeight: number
  /** Where the grid lands in the camera's video, when it has one. */
  lens: VideoLens | null
}

/** Decodes a JPEG (tests pass their own). */
export type DecodeImage = (
  blob: Blob
) => Promise<ImageBitmap | HTMLImageElement | HTMLCanvasElement>

export const decodeImage: DecodeImage = (blob) => createImageBitmap(blob)

export type CloudImage = Awaited<ReturnType<DecodeImage>> | VideoImage

/** Whether a message is a live point cloud. */
export function isCloudMessage(buf: ArrayBuffer): boolean {
  if (buf.byteLength < 4) return false
  const b = new Uint8Array(buf, 0, 4)
  return b[0] === 0x4c && b[1] === 0x50 && b[2] === 0x43 && b[3] === 0x32 // "LPC2"
}

/**
 * The depth payload, inflated, to metres: a plane of low bytes and one of
 * high bytes, zigzagged gradient residuals, then depth steps (millimetres
 * out to {@link CLOUD_NEAR_MM}, `NEAR^2 / (2 NEAR - q)` beyond).
 */
export function decodeCloudDepth(bytes: Uint8Array, w: number, h: number): Float32Array {
  const n = w * h
  if (bytes.byteLength !== 2 * n) throw new Error("live point cloud depth has the wrong size")
  const q = new Uint16Array(n)
  for (let y = 0; y < h; y++) {
    let run = 0
    const row = y * w
    for (let x = 0; x < w; x++) {
      const i = row + x
      const z = bytes[i] | (bytes[n + i] << 8)
      run = (run + ((z >>> 1) ^ -(z & 1))) & 0xffff
      q[i] = y > 0 ? (q[i - w] + run) & 0xffff : run
    }
  }
  const near = CLOUD_NEAR_MM
  const depth = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const s = q[i]
    depth[i] = s === 0 ? 0 : s <= near ? s / 1000 : (near * near) / Math.max(2 * near - s, 1) / 1000
  }
  return depth
}

/** The camera slot of a cloud message (its header must be there). */
export function cloudSlot(buf: ArrayBuffer): string {
  if (buf.byteLength < CLOUD_HEADER) return ""
  const name = new Uint8Array(buf, 96, 16)
  const end = name.indexOf(0)
  return new TextDecoder().decode(end < 0 ? name : name.subarray(0, end))
}

/** A decoded `LPC2` (image still compressed), or null when malformed. */
export async function parseCloud(
  buf: ArrayBuffer,
  unzip: Inflate = inflate
): Promise<CloudFrame | null> {
  if (buf.byteLength < CLOUD_HEADER || !isCloudMessage(buf)) return null
  const v = new DataView(buf)
  const width = v.getUint16(24, true)
  const height = v.getUint16(26, true)
  const imageWidth = v.getUint16(28, true)
  const imageHeight = v.getUint16(30, true)
  const K = [0, 1, 2, 3].map((i) => v.getFloat32(32 + i * 4, true)) as [
    number,
    number,
    number,
    number,
  ]
  const m: number[] = []
  for (let i = 0; i < 12; i++) m.push(v.getFloat32(48 + i * 4, true))
  const slot = cloudSlot(buf)
  const flags = v.getUint32(12, true)
  const dn = v.getUint32(112, true)
  const jn = v.getUint32(116, true)
  if (width < 2 || height < 2) return null
  if (jn > 0 && (imageWidth < 1 || imageHeight < 1)) return null
  let at = CLOUD_HEADER
  let lens: VideoLens | null = null
  if (flags & CLOUD_FLAG_LENS) {
    if (buf.byteLength < at + CLOUD_LENS_SIZE) return null
    const f = (i: number) => v.getFloat32(at + i * 4, true)
    lens = {
      width: Math.round(f(0)),
      height: Math.round(f(1)),
      K: [f(2), f(3), f(4), f(5)],
      dist: [6, 7, 8, 9, 10, 11, 12, 13].map(f),
      R: [14, 15, 16, 17, 18, 19, 20, 21, 22].map(f),
      maxR2: f(23),
    }
    at += CLOUD_LENS_SIZE
  }
  if (jn === 0 && !lens) return null
  if (buf.byteLength !== at + dn + jn) return null
  let depth: Float32Array
  try {
    depth = decodeCloudDepth(await unzip(new Uint8Array(buf, at, dn)), width, height)
  } catch {
    return null
  }
  return {
    epoch: v.getUint32(4, true),
    seq: v.getUint32(8, true),
    t: v.getFloat64(16, true),
    slot,
    width,
    height,
    K,
    m,
    depth,
    image: jn > 0 ? new Blob([new Uint8Array(buf, at + dn, jn)], { type: "image/jpeg" }) : null,
    imageWidth: jn > 0 ? imageWidth : 0,
    imageHeight: jn > 0 ? imageHeight : 0,
    lens,
  }
}

/** One camera's newest cloud, ready to draw. */
export interface LiveCloud {
  frame: CloudFrame
  /** The JPEG, or the matching video frame (one eye) when `fromVideo`. */
  image: CloudImage
  /** Colored from the video through `frame.lens`. */
  fromVideo: boolean
  /** `now()` when it arrived. */
  at: number
}

/**
 * Each camera's newest live cloud, for the render loop. Messages decode in
 * arrival order; a camera's frame replaces its older one once its image has
 * decoded. A frame of another epoch than the one held starts over at that
 * epoch (the scene was cleared or its frame changed).
 */
export class LiveClouds {
  readonly clouds = new Map<string, LiveCloud>()
  /** The camera videos frames without images are colored from (null: none,
   * every frame keeps its JPEG). */
  readonly video: CloudVideo | null
  /** The scene epoch the clouds belong to (-1: none yet). */
  epoch = -1
  /** Ticks on every change. */
  version = 0

  /** Each camera's decodes, in arrival order (a camera waiting for its
   * video frame doesn't hold up the others). */
  private chains = new Map<string, Promise<void>>()
  private generation = 0
  private listeners = new Set<() => void>()
  private readonly unzip: Inflate
  private readonly decode: DecodeImage
  private readonly now: () => number

  constructor(
    options: {
      inflate?: Inflate
      decode?: DecodeImage
      now?: () => number
      /** null: no video coloring; left out: the page's camera videos. */
      video?: CloudVideo | null
    } = {}
  ) {
    this.unzip = options.inflate ?? inflate
    this.decode = options.decode ?? decodeImage
    this.now = options.now ?? (() => performance.now())
    this.video = options.video === undefined ? CloudVideo.forPage() : options.video
  }

  /** Take a cloud message off the socket. Returns the decode, for tests. */
  accept(buf: ArrayBuffer): Promise<void> {
    if (!isCloudMessage(buf)) return Promise.resolve()
    const generation = this.generation
    // Depth and image decode off the chain, so a slow JPEG doesn't hold up
    // the next frame; the chain only keeps each camera's arrival order.
    const video = this.video
    const parsed = parseCloud(buf, this.unzip).then(async (frame) => {
      if (!frame) return null
      if (frame.lens) video?.saw(frame.slot, frame.t)
      try {
        if (frame.image) return { frame, image: await this.decode(frame.image), fromVideo: false }
        // No image: the video frame of the same exposure, or nothing (the
        // camera's last cloud stays until a frame can be colored).
        const image = video ? await video.match(frame.slot, frame.t) : null
        return image ? { frame, image, fromVideo: true } : null
      } catch {
        return null
      }
    })
    const slot = cloudSlot(buf)
    const chain = (this.chains.get(slot) ?? Promise.resolve()).then(async () => {
      const got = await parsed
      if (!got) return
      if (generation !== this.generation) {
        close(got.image)
        return
      }
      const { frame, image, fromVideo } = got
      if (frame.epoch !== this.epoch) this.adopt(frame.epoch)
      const held = this.clouds.get(frame.slot)
      if (held && held.frame.seq >= frame.seq && held.frame.epoch === frame.epoch) {
        close(image)
        return
      }
      if (held) close(held.image)
      this.clouds.set(frame.slot, { frame, image, fromVideo, at: this.now() })
      this.changed()
    })
    this.chains.set(slot, chain)
    void chain.then(() => {
      if (this.chains.get(slot) === chain) this.chains.delete(slot)
    })
    return chain
  }

  /** Whether `slot`'s newest cloud is younger than {@link CLOUD_STALE_MS}. */
  fresh(slot: string, now = this.now()): boolean {
    const cloud = this.clouds.get(slot)
    return cloud !== undefined && now - cloud.at <= CLOUD_STALE_MS
  }

  /** The scene's epoch (from its chunks): another one drops every cloud. */
  setEpoch(epoch: number) {
    if (epoch === this.epoch) return
    const had = this.clouds.size > 0
    this.adopt(epoch)
    if (had) this.changed()
  }

  clear() {
    this.generation += 1
    this.adopt(-1)
    this.changed()
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  private adopt(epoch: number) {
    this.epoch = epoch
    for (const cloud of this.clouds.values()) close(cloud.image)
    this.clouds.clear()
  }

  private changed() {
    this.version += 1
    for (const listener of this.listeners) listener()
  }
}

function close(image: CloudImage) {
  if ("close" in image && typeof image.close === "function") image.close()
}
