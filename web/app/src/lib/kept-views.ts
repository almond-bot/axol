/**
 * Kept views (captured views, `lib/scene-views.ts`) as camera point clouds:
 * what a depth camera saw while it held still, drawn as points in the
 * camera's own colors (`lib/cloud-points.ts`), so it stays on screen after
 * the camera looks away. What a wrist camera saw during **Fill gaps** stays
 * this way after the arm goes back.
 *
 * The server hides a view's tiles where it went stale or a newer view shows
 * the same surface (`almond_axol/scene/views.py`); each tile also carries
 * when its surface was last seen. The point shader drops hidden tiles and
 * tiles older than **Scene age** allows, and fades older ones like the
 * scene's voxels. A kept point also hides where a live cloud shows the same
 * surface or sees through it.
 *
 * The voxel shader hides voxels on a kept view's surface
 * ({@link VIEW_HIDE_GLSL}, fed by {@link ViewHideUniforms}), so the two
 * never fight over the same pixels: the voxels fill in only where no camera
 * cloud covers.
 */
import {
  DataArrayTexture,
  FloatType,
  Group,
  Matrix4,
  NearestFilter,
  RGFormat,
  Vector2,
  Vector4,
} from "three"
import {
  CloudPoints,
  cloudHideUniforms,
  type CloudHideUniforms,
  type CloudViewUniforms,
} from "@/lib/cloud-points"
import { decodeImage as defaultDecode, type CloudImage, type DecodeImage } from "@/lib/scene-clouds"
import { VIEW_TILE_HIDDEN, type CapturedView, type CapturedViews } from "@/lib/scene-views"

/** Most views drawn and hidden under (the server keeps at most this many). */
export const MAX_VIEWS = 24
/**
 * Size of one layer of the hide texture. A view's grid is sampled every
 * n-th cell to fit (every second cell of the server's 480 x 300 grids).
 */
export const VIEW_LAYER_W = 240
export const VIEW_LAYER_H = 160
/** A voxel this close to a view's surface (m, or this share of the depth) is on it. */
export const VIEW_HIDE_MARGIN = 0.04
export const VIEW_HIDE_FRAC = 0.03

/** The uniforms the voxel shader needs to hide what the kept views show. */
export interface ViewHideUniforms {
  [name: string]: { value: unknown }
  uViewCount: { value: number }
  uViewLayers: { value: DataArrayTexture }
  uViewFromScene: { value: Matrix4[] }
  uViewK: { value: Vector4[] }
  uViewSize: { value: Vector2[] }
  uViewMargin: { value: number }
}

/** A fresh set of {@link ViewHideUniforms}, hiding nothing. */
export function viewHideUniforms(): ViewHideUniforms {
  const data = new Float32Array(VIEW_LAYER_W * VIEW_LAYER_H * 2 * MAX_VIEWS)
  const layers = new DataArrayTexture(data, VIEW_LAYER_W, VIEW_LAYER_H, MAX_VIEWS)
  layers.format = RGFormat
  layers.type = FloatType
  layers.minFilter = NearestFilter
  layers.magFilter = NearestFilter
  layers.generateMipmaps = false
  layers.needsUpdate = true
  return {
    uViewCount: { value: 0 },
    uViewLayers: { value: layers },
    uViewFromScene: { value: Array.from({ length: MAX_VIEWS }, () => new Matrix4()) },
    uViewK: { value: Array.from({ length: MAX_VIEWS }, () => new Vector4()) },
    uViewSize: { value: Array.from({ length: MAX_VIEWS }, () => new Vector2()) },
    uViewMargin: { value: VIEW_HIDE_MARGIN },
  }
}

/**
 * GLSL for a shader with {@link ViewHideUniforms}: `viewHides(p, now,
 * maxAge)` is true for a point `p` (scene frame) on a shown part of a kept
 * view's surface.
 */
export const VIEW_HIDE_GLSL = /* glsl */ `
  uniform int uViewCount;
  uniform highp sampler2DArray uViewLayers;
  uniform mat4 uViewFromScene[${MAX_VIEWS}];
  uniform vec4 uViewK[${MAX_VIEWS}];
  uniform vec2 uViewSize[${MAX_VIEWS}];
  uniform float uViewMargin;
  bool viewHides(vec3 p, float now, float maxAge) {
    for (int i = 0; i < ${MAX_VIEWS}; i++) {
      if (i >= uViewCount) break;
      vec2 size = uViewSize[i];
      if (size.x < 1.0) continue;
      vec4 c = uViewFromScene[i] * vec4(p, 1.0);
      if (c.z < 0.05) continue;
      vec4 k = uViewK[i];
      vec2 px = vec2(k.x * c.x / c.z + k.z, k.y * c.y / c.z + k.w);
      if (px.x < -0.5 || px.y < -0.5 || px.x > size.x - 0.5 || px.y > size.y - 0.5) continue;
      ivec2 q = clamp(ivec2(floor(px + 0.5)), ivec2(0), ivec2(size) - 1);
      vec2 ds = texelFetch(uViewLayers, ivec3(q, i), 0).rg;
      if (ds.x <= 0.0 || ds.y < 0.0 || now - ds.y > maxAge) continue;
      if (abs(c.z - ds.x) < max(uViewMargin, ${VIEW_HIDE_FRAC.toFixed(4)} * ds.x)) return true;
    }
    return false;
  }
`

/** How many grid cells one hide layer cell stands for (1, 2, ...). */
export function layerStep(width: number, height: number): number {
  return Math.max(1, Math.ceil(width / VIEW_LAYER_W), Math.ceil(height / VIEW_LAYER_H))
}

interface Entry {
  view: CapturedView
  points: CloudPoints
  tilesVersion: number
  layer: number
  disposed: boolean
}

/** Every kept view as a point cloud, kept in step with a {@link CapturedViews}. */
export class KeptViews {
  readonly group = new Group()
  readonly hide: ViewHideUniforms
  /** Called when a view's image is ready (redraw). */
  onReady: () => void = () => {}
  private readonly entries = new Map<number, Entry>()
  private readonly layers: (number | null)[] = Array(MAX_VIEWS).fill(null)
  private version = -1
  private readonly view: CloudViewUniforms
  private readonly cloudHide: CloudHideUniforms
  private readonly decode: DecodeImage

  constructor(
    view: CloudViewUniforms,
    hide: ViewHideUniforms = viewHideUniforms(),
    options: { cloudHide?: CloudHideUniforms; decode?: DecodeImage; onReady?: () => void } = {}
  ) {
    this.view = view
    this.hide = hide
    this.cloudHide = options.cloudHide ?? cloudHideUniforms()
    this.decode = options.decode ?? defaultDecode
    if (options.onReady) this.onReady = options.onReady
    this.group.name = "kept-views"
  }

  get size(): number {
    return this.entries.size
  }

  /** The session clock and the oldest age shown (s). */
  setClock(now: number, maxAge: number) {
    for (const entry of this.entries.values()) entry.points.setClock(now, maxAge)
  }

  /** Add, update and drop views to match `store`. */
  sync(store: CapturedViews) {
    if (this.version === store.version) return
    this.version = store.version
    for (const [id, entry] of this.entries) {
      const view = store.views.get(id)
      if (view !== entry.view) this.remove(id)
    }
    for (const [id, view] of store.views) {
      const entry = this.entries.get(id)
      if (!entry) this.add(view)
      else if (entry.tilesVersion !== view.tilesVersion) this.setTiles(entry)
    }
  }

  /** Drop every view. */
  clear() {
    for (const id of [...this.entries.keys()]) this.remove(id)
    this.version = -1
  }

  dispose() {
    this.clear()
    this.group.removeFromParent()
  }

  private add(view: CapturedView) {
    const points = new CloudPoints(this.view, { kept: true, hide: this.cloudHide })
    points.setDepth(view)
    points.points.name = `view-${view.id}`
    const entry: Entry = { view, points, tilesVersion: -1, layer: -1, disposed: false }
    this.entries.set(view.id, entry)
    this.group.add(points.points)
    this.setTiles(entry)
    void this.decode(view.image).then(
      (img: CloudImage) => {
        if (entry.disposed) {
          if ("close" in img && typeof img.close === "function") img.close()
          return
        }
        points.setImage(img)
        points.points.visible = true
        this.claimLayer(entry)
        this.onReady()
      },
      () => {
        // An image that doesn't decode leaves the view out.
      }
    )
  }

  private setTiles(entry: Entry) {
    const { view } = entry
    const states = new Float32Array(view.tiles.length)
    for (let i = 0; i < view.tiles.length; i++)
      states[i] = view.tiles[i] === VIEW_TILE_HIDDEN ? -1 : view.tiles[i]
    entry.points.setTiles(states, view.tilesX, view.tilesY, view.tile)
    entry.tilesVersion = view.tilesVersion
    if (entry.layer >= 0) this.writeLayer(entry)
  }

  /** Give a view a layer of the hide texture, once it draws. */
  private claimLayer(entry: Entry) {
    const free = this.layers.indexOf(null)
    if (free < 0) return
    this.layers[free] = entry.view.id
    entry.layer = free
    const { view } = entry
    const u = this.hide
    const m = view.m
    const s = layerStep(view.width, view.height)
    u.uViewFromScene.value[free]
      .set(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], 0, 0, 0, 1)
      .invert()
    // Layer cell q stands for grid cell q * s.
    u.uViewK.value[free].set(view.K[0] / s, view.K[1] / s, view.K[2] / s, view.K[3] / s)
    u.uViewSize.value[free].set(Math.ceil(view.width / s), Math.ceil(view.height / s))
    this.writeLayer(entry)
    this.updateCount()
  }

  private writeLayer(entry: Entry) {
    const { view, layer } = entry
    const tex = this.hide.uViewLayers.value
    const data = tex.image.data as unknown as Float32Array
    const base = layer * VIEW_LAYER_W * VIEW_LAYER_H * 2
    const s = layerStep(view.width, view.height)
    const w = Math.ceil(view.width / s)
    const h = Math.ceil(view.height / s)
    const tx = view.tilesX
    for (let y = 0; y < h; y++) {
      const gy = y * s
      const row = Math.floor(gy / view.tile) * tx
      for (let x = 0; x < w; x++) {
        const gx = x * s
        const o = base + (y * VIEW_LAYER_W + x) * 2
        const state = view.tiles[row + Math.floor(gx / view.tile)]
        data[o] = view.depth[gy * view.width + gx]
        data[o + 1] = state === VIEW_TILE_HIDDEN ? -1 : state
      }
    }
    tex.addLayerUpdate(layer)
    tex.needsUpdate = true
  }

  private updateCount() {
    let top = 0
    this.layers.forEach((id, i) => {
      if (id !== null) top = i + 1
    })
    this.hide.uViewCount.value = top
  }

  private remove(id: number) {
    const entry = this.entries.get(id)
    if (!entry) return
    entry.disposed = true
    this.entries.delete(id)
    if (entry.layer >= 0) {
      this.layers[entry.layer] = null
      this.hide.uViewSize.value[entry.layer].set(0, 0)
      this.updateCount()
    }
    entry.points.dispose()
  }
}
