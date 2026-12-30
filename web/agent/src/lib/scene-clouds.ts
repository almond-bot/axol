/**
 * Live point clouds on the scene socket: each depth camera's newest depth
 * frame with the image it was computed from (`almond_axol/scene/clouds.py`
 * has the server side and the full message layout).
 *
 * One binary message, little-endian, sent only to a viewer that asks
 * (`"clouds": true` in its view message):
 *
 * - `LPC1`, a frame: the scene epoch, a sequence number, the capture time,
 *   the depth grid (gradient-coded zlib u16 mm, as the live view's) with its
 *   intrinsics, the camera pose in the scene frame, the camera slot, and a
 *   JPEG of the same field of view. Image pixel `(u, v)` sits at grid
 *   position `((u + 0.5) * w / iw - 0.5, (v + 0.5) * h / ih - 0.5)`.
 *
 * {@link LiveClouds} holds each camera's newest frame and its decoded image
 * for the render loop, outside React, like `SceneCloud` holds the chunks.
 */
import { gradientDecode, inflate, type Inflate } from "@/lib/live-view"

export const CLOUD_HEADER = 120
/** A camera's cloud hides when its newest frame is older than this (ms):
 * long enough to bridge full-size frames on a slow link. */
export const CLOUD_STALE_MS = 3000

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
  /** The color image (JPEG) covering the grid's field of view. */
  image: Blob
  imageWidth: number
  imageHeight: number
}

/** Decodes a JPEG (tests pass their own). */
export type DecodeImage = (
  blob: Blob
) => Promise<ImageBitmap | HTMLImageElement | HTMLCanvasElement>

export const decodeImage: DecodeImage = (blob) => createImageBitmap(blob)

export type CloudImage = Awaited<ReturnType<DecodeImage>>

/** Whether a message is a live point cloud. */
export function isCloudMessage(buf: ArrayBuffer): boolean {
  if (buf.byteLength < 4) return false
  const b = new Uint8Array(buf, 0, 4)
  return b[0] === 0x4c && b[1] === 0x50 && b[2] === 0x43 && b[3] === 0x31 // "LPC1"
}

/** A decoded `LPC1` (image still compressed), or null when malformed. */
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
  const name = new Uint8Array(buf, 96, 16)
  const end = name.indexOf(0)
  const slot = new TextDecoder().decode(end < 0 ? name : name.subarray(0, end))
  const dn = v.getUint32(112, true)
  const jn = v.getUint32(116, true)
  if (width < 2 || height < 2 || imageWidth < 1 || imageHeight < 1) return null
  if (buf.byteLength !== CLOUD_HEADER + dn + jn) return null
  let mm: Uint16Array
  try {
    ;[mm] = gradientDecode(await unzip(new Uint8Array(buf, CLOUD_HEADER, dn)), width, height)
  } catch {
    return null
  }
  const depth = new Float32Array(width * height)
  for (let i = 0; i < depth.length; i++) depth[i] = mm[i] / 1000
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
    image: new Blob([new Uint8Array(buf, CLOUD_HEADER + dn, jn)], { type: "image/jpeg" }),
    imageWidth,
    imageHeight,
  }
}

/** One camera's newest cloud, ready to draw. */
export interface LiveCloud {
  frame: CloudFrame
  image: CloudImage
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
  /** The scene epoch the clouds belong to (-1: none yet). */
  epoch = -1
  /** Ticks on every change. */
  version = 0

  private chain: Promise<void> = Promise.resolve()
  private generation = 0
  private listeners = new Set<() => void>()
  private readonly unzip: Inflate
  private readonly decode: DecodeImage
  private readonly now: () => number

  constructor(options: { inflate?: Inflate; decode?: DecodeImage; now?: () => number } = {}) {
    this.unzip = options.inflate ?? inflate
    this.decode = options.decode ?? decodeImage
    this.now = options.now ?? (() => performance.now())
  }

  /** Take a cloud message off the socket. Returns the decode, for tests. */
  accept(buf: ArrayBuffer): Promise<void> {
    if (!isCloudMessage(buf)) return Promise.resolve()
    const generation = this.generation
    // Depth and image decode off the chain, so a slow JPEG doesn't hold up
    // the next camera; the chain only keeps the arrival order.
    const parsed = parseCloud(buf, this.unzip).then(async (frame) => {
      if (!frame) return null
      try {
        return { frame, image: await this.decode(frame.image) }
      } catch {
        return null
      }
    })
    this.chain = this.chain.then(async () => {
      const got = await parsed
      if (!got) return
      if (generation !== this.generation) {
        close(got.image)
        return
      }
      const { frame, image } = got
      if (frame.epoch !== this.epoch) this.adopt(frame.epoch)
      const held = this.clouds.get(frame.slot)
      if (held && held.frame.seq >= frame.seq && held.frame.epoch === frame.epoch) {
        close(image)
        return
      }
      if (held) close(held.image)
      this.clouds.set(frame.slot, { frame, image, at: this.now() })
      this.changed()
    })
    return this.chain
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
