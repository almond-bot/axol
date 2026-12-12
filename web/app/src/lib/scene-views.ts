/**
 * Captured views on the scene socket: camera-quality keyframes from the depth
 * cameras (`almond_axol/scene/views.py` has the server side, the selection
 * rules and the full message layout).
 *
 * Two binary messages, both little-endian, sent only to a viewer that asks
 * (`"views": true` in its view message):
 *
 * - `CVW1`, a view: its id, the scene epoch, the capture time (session
 *   seconds), the depth grid (gradient-coded zlib u16 mm, as the live view's),
 *   its intrinsics and pose in the scene frame, the camera slot, a JPEG of
 *   the same field of view, and per tile when its surface was last seen
 *   (whole session seconds, `VIEW_TILE_HIDDEN` for a tile not to draw).
 * - `CVU1`, an update: new tile states for a view, or a drop
 *   (`VIEW_FLAG_DROP`), or a clear of every view (`VIEW_FLAG_CLEAR`, id 0).
 *
 * {@link CapturedViews} holds the views for the render loop, outside React,
 * like `SceneCloud` holds the chunks. A view of another epoch than the
 * scene's is dropped.
 */
import { gradientDecode, inflate, type Inflate } from "@/lib/live-view"

export const VIEW_HEADER = 120
export const VIEW_UPDATE_HEADER = 20
export const VIEW_TILE_HIDDEN = 0xffff
export const VIEW_FLAG_DROP = 1
export const VIEW_FLAG_CLEAR = 2

export type ViewKind = "view" | "update"

export interface CapturedView {
  id: number
  epoch: number
  /** Capture time, seconds since the scene's session started. */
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
  /** Grid cells per tile side. */
  tile: number
  tilesX: number
  tilesY: number
  /** Per tile: session seconds its surface was last seen, or `VIEW_TILE_HIDDEN`. */
  tiles: Uint16Array
  /** Ticks on every new tile state. */
  tilesVersion: number
}

export interface ViewUpdate {
  id: number
  epoch: number
  flags: number
  tiles: Uint16Array
}

const MAGIC: Record<string, ViewKind> = { CVW1: "view", CVU1: "update" }

/** `"view"`, `"update"`, or null for any other message. */
export function viewMessageKind(buf: ArrayBuffer): ViewKind | null {
  if (buf.byteLength < 4) return null
  const b = new Uint8Array(buf, 0, 4)
  return MAGIC[String.fromCharCode(b[0], b[1], b[2], b[3])] ?? null
}

function u16s(buf: ArrayBuffer, offset: number, n: number): Uint16Array {
  // A copy: the offset may be odd.
  const out = new Uint16Array(n)
  const v = new DataView(buf, offset, n * 2)
  for (let i = 0; i < n; i++) out[i] = v.getUint16(i * 2, true)
  return out
}

/** A decoded `CVW1`, or null when the message is malformed. */
export async function parseView(
  buf: ArrayBuffer,
  unzip: Inflate = inflate
): Promise<CapturedView | null> {
  if (buf.byteLength < VIEW_HEADER || viewMessageKind(buf) !== "view") return null
  const v = new DataView(buf)
  const width = v.getUint16(16, true)
  const height = v.getUint16(18, true)
  const tile = v.getUint16(20, true)
  const imageWidth = v.getUint16(22, true)
  const imageHeight = v.getUint16(24, true)
  const K: [number, number, number, number] = [0, 1, 2, 3].map((i) =>
    v.getFloat32(28 + i * 4, true)
  ) as [number, number, number, number]
  const m: number[] = []
  for (let i = 0; i < 12; i++) m.push(v.getFloat32(44 + i * 4, true))
  const name = new Uint8Array(buf, 92, 16)
  const end = name.indexOf(0)
  const slot = new TextDecoder().decode(end < 0 ? name : name.subarray(0, end))
  const dn = v.getUint32(108, true)
  const jn = v.getUint32(112, true)
  const tn = v.getUint32(116, true)
  if (width < 2 || height < 2 || tile < 1) return null
  const tilesX = Math.ceil(width / tile)
  const tilesY = Math.ceil(height / tile)
  if (tn !== tilesX * tilesY || buf.byteLength !== VIEW_HEADER + dn + jn + 2 * tn) return null
  let mm: Uint16Array
  try {
    ;[mm] = gradientDecode(await unzip(new Uint8Array(buf, VIEW_HEADER, dn)), width, height)
  } catch {
    return null
  }
  const depth = new Float32Array(width * height)
  for (let i = 0; i < depth.length; i++) depth[i] = mm[i] / 1000
  const image = new Blob([new Uint8Array(buf, VIEW_HEADER + dn, jn)], { type: "image/jpeg" })
  return {
    id: v.getUint32(4, true),
    epoch: v.getUint32(8, true),
    t: v.getFloat32(12, true),
    slot,
    width,
    height,
    K,
    m,
    depth,
    image,
    imageWidth,
    imageHeight,
    tile,
    tilesX,
    tilesY,
    tiles: u16s(buf, VIEW_HEADER + dn + jn, tn),
    tilesVersion: 0,
  }
}

/** A decoded `CVU1`, or null when the message is malformed. */
export function parseViewUpdate(buf: ArrayBuffer): ViewUpdate | null {
  if (buf.byteLength < VIEW_UPDATE_HEADER || viewMessageKind(buf) !== "update") return null
  const v = new DataView(buf)
  const n = v.getUint32(16, true)
  if (buf.byteLength !== VIEW_UPDATE_HEADER + 2 * n) return null
  return {
    id: v.getUint32(4, true),
    epoch: v.getUint32(8, true),
    flags: v.getUint32(12, true),
    tiles: u16s(buf, VIEW_UPDATE_HEADER, n),
  }
}

/**
 * The captured views, for the render loop. Messages decode in arrival
 * order. A message of another epoch than the one held starts over at that
 * epoch (the scene was cleared).
 */
export class CapturedViews {
  readonly views = new Map<number, CapturedView>()
  /** The scene epoch the views belong to (-1: none yet). */
  epoch = -1
  /** Ticks on every change. */
  version = 0

  private chain: Promise<void> = Promise.resolve()
  private generation = 0
  private listeners = new Set<() => void>()
  private readonly unzip: Inflate

  constructor(options: { inflate?: Inflate } = {}) {
    this.unzip = options.inflate ?? inflate
  }

  /** Take a view message off the socket. Returns the decode, for tests. */
  accept(buf: ArrayBuffer): Promise<void> {
    const kind = viewMessageKind(buf)
    if (!kind) return Promise.resolve()
    const generation = this.generation
    this.chain = this.chain.then(async () => {
      if (kind === "view") {
        const view = await parseView(buf, this.unzip)
        if (!view || generation !== this.generation) return
        this.adopt(view.epoch)
        this.views.set(view.id, view)
      } else {
        const update = parseViewUpdate(buf)
        if (!update || generation !== this.generation) return
        this.adopt(update.epoch)
        if (update.flags & VIEW_FLAG_CLEAR) this.views.clear()
        else if (update.flags & VIEW_FLAG_DROP) this.views.delete(update.id)
        else {
          const view = this.views.get(update.id)
          if (!view || update.tiles.length !== view.tiles.length) return
          view.tiles = update.tiles
          view.tilesVersion += 1
        }
      }
      this.changed()
    })
    return this.chain
  }

  /** The scene's epoch (from its chunks): another one drops every view. */
  setEpoch(epoch: number) {
    if (epoch === this.epoch) return
    const had = this.views.size > 0
    this.adopt(epoch)
    if (had) this.changed()
  }

  clear() {
    this.generation += 1
    this.views.clear()
    this.epoch = -1
    this.changed()
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  private adopt(epoch: number) {
    if (epoch === this.epoch) return
    this.epoch = epoch
    this.views.clear()
  }

  private changed() {
    this.version += 1
    for (const listener of this.listeners) listener()
  }
}
