/**
 * Captured views (`lib/scene-views.ts`) as three.js meshes: each view's depth
 * grid as a surface textured with its own camera image, so where a view
 * exists the scene looks like the camera saw it.
 *
 * Each view is built once on arrival (`buildViewMesh`): one vertex per grid
 * cell with depth, and the triangles between them that lie on one surface.
 * A triangle is dropped where its depths step by more than `VIEW_JUMP` of
 * the nearest per grid cell (an object's edge against what is behind it) or
 * where it faces the camera at a grazing angle (`VIEW_GRAZING`), so edges
 * never smear into curtains. Each cell is split along the diagonal whose
 * ends agree best. The vertex keeps its grid cell and depth; the shader
 * places it and takes its color from the image at the same spot.
 *
 * The server hides a view's tiles where it went stale or a newer view shows
 * the same surface (`almond_axol/scene/views.py`); each tile also carries
 * when its surface was last seen. The fragment shader drops hidden tiles and
 * tiles older than **Scene age** allows, and fades older ones like the
 * scene's points.
 *
 * Views are pulled `VIEW_LIFT` toward the viewer, over the scene's points
 * and under the live view. The scene's point shader also hides points on a
 * view's surface (`VIEW_HIDE_GLSL`, fed by `ViewHideUniforms`), so the two
 * never fight over the same pixels.
 *
 * During the depth shading pass (`lib/depth-shading.ts`) the views write
 * alpha 0, which tells the shading to go light on them: a camera image
 * already shows its own edges.
 */
import {
  BufferAttribute,
  BufferGeometry,
  DataArrayTexture,
  DataTexture,
  DoubleSide,
  FloatType,
  GLSL3,
  Group,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  NearestFilter,
  RedFormat,
  RGFormat,
  ShaderMaterial,
  Sphere,
  Texture,
  Vector2,
  Vector3,
  Vector4,
} from "three"
import { SHADE_PASS } from "@/lib/depth-shading"
import { AGE_GLSL } from "@/lib/scene-cloud"
import { VIEW_TILE_HIDDEN, type CapturedView, type CapturedViews } from "@/lib/scene-views"

/** Most views drawn and hidden under (the server keeps at most this many). */
export const MAX_VIEWS = 24
/** Grid size of one layer of the hide texture (the server's grids fit). */
export const VIEW_LAYER_W = 320
export const VIEW_LAYER_H = 240
/** A triangle whose depths step by more than this share of the nearest, per grid cell, is dropped. */
export const VIEW_JUMP = 0.05
/** A triangle facing the camera at less than this cosine is dropped (about 78°). */
export const VIEW_GRAZING = 0.2
/** How far (m) views are drawn toward the viewer, over the scene's points. */
export const VIEW_LIFT = 0.008
/** A scene point this close (m, or this share of the depth) to a view's surface is on it. */
export const VIEW_HIDE_MARGIN = 0.04
export const VIEW_HIDE_FRAC = 0.03

export interface ViewMeshData {
  /** Per grid cell: x, y and depth (m). */
  vertices: Float32Array
  index: Uint16Array | Uint32Array
  /** Per grid cell: 1 where a kept triangle draws it. Only those hide points. */
  used: Uint8Array
  /** Bounding sphere in the camera frame: centre and radius. */
  center: [number, number, number]
  radius: number
}

/**
 * The triangles of a view's surface, as grid vertex indices, and its vertex
 * data. See the module comment for which triangles are kept.
 */
export function buildViewMesh(
  view: Pick<CapturedView, "width" | "height" | "depth" | "K">,
  jump = VIEW_JUMP,
  grazing = VIEW_GRAZING
): ViewMeshData {
  const { width: w, height: h, depth: d, K } = view
  const n = w * h
  const vertices = new Float32Array(n * 3)
  const px = new Float32Array(n)
  const py = new Float32Array(n)
  let cx = 0
  let cy = 0
  let cz = 0
  let count = 0
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      const z = d[i]
      vertices[i * 3] = x
      vertices[i * 3 + 1] = y
      vertices[i * 3 + 2] = z
      if (z > 0) {
        px[i] = ((x - K[2]) / K[0]) * z
        py[i] = ((y - K[3]) / K[1]) * z
        cx += px[i]
        cy += py[i]
        cz += z
        count++
      }
    }
  }
  const out: number[] = []
  const ok = (i: number, j: number, k: number) => {
    const a = d[i]
    const b = d[j]
    const c = d[k]
    const lo = Math.min(a, b, c)
    if (lo <= 0 || Math.max(a, b, c) - lo > jump * lo) return false
    // The triangle's normal against the ray to its first corner.
    const ux = px[j] - px[i]
    const uy = py[j] - py[i]
    const uz = b - a
    const vx = px[k] - px[i]
    const vy = py[k] - py[i]
    const vz = c - a
    const nx = uy * vz - uz * vy
    const ny = uz * vx - ux * vz
    const nz = ux * vy - uy * vx
    const dot = Math.abs(nx * px[i] + ny * py[i] + nz * a)
    const len = Math.hypot(nx, ny, nz) * Math.hypot(px[i], py[i], a)
    return len > 0 && dot >= grazing * len
  }
  const used = new Uint8Array(n)
  const push = (i: number, j: number, k: number) => {
    if (!ok(i, j, k)) return
    out.push(i, j, k)
    used[i] = used[j] = used[k] = 1
  }
  for (let y = 0; y + 1 < h; y++) {
    for (let x = 0; x + 1 < w; x++) {
      const a = y * w + x
      const b = a + 1
      const c = a + w
      const e = c + 1
      // Split along the diagonal whose ends agree best.
      const ae = d[a] > 0 && d[e] > 0 ? Math.abs(d[a] - d[e]) : Infinity
      const bc = d[b] > 0 && d[c] > 0 ? Math.abs(d[b] - d[c]) : Infinity
      if (ae < bc) {
        push(a, b, e)
        push(a, e, c)
      } else {
        push(a, b, c)
        push(b, e, c)
      }
    }
  }
  const center: [number, number, number] = count ? [cx / count, cy / count, cz / count] : [0, 0, 0]
  let r2 = 0
  for (let i = 0; i < n; i++) {
    if (d[i] <= 0) continue
    const dx = px[i] - center[0]
    const dy = py[i] - center[1]
    const dz = d[i] - center[2]
    r2 = Math.max(r2, dx * dx + dy * dy + dz * dz)
  }
  const index = n <= 0xffff ? Uint16Array.from(out) : Uint32Array.from(out)
  return { vertices, index, used, center, radius: Math.sqrt(r2) }
}

/** The uniforms a scene point shader needs to hide what the views show. */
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
 * GLSL for a scene point shader (with {@link ViewHideUniforms}):
 * `viewHides(p, now, maxAge)` is true for a point `p` (scene frame) that lies
 * on a shown part of a captured view's surface.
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

const vertexShader = /* glsl */ `
  uniform vec4 uK;
  uniform vec2 uSize;
  uniform float uLift;
  out vec2 vGrid;
  out vec2 vUv;
  void main() {
    vec2 g = position.xy;
    float d = position.z;
    vec3 p = vec3((g.x - uK.z) / uK.x * d, (g.y - uK.w) / uK.y * d, d);
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    mv.xyz *= max(0.0, 1.0 - uLift / max(length(mv.xyz), 1.0e-3));
    gl_Position = projectionMatrix * mv;
    vGrid = g;
    vUv = (g + 0.5) / uSize;
  }
`

const fragmentShader = /* glsl */ `
  uniform sampler2D uImage;
  uniform sampler2D uTiles;
  uniform float uTile;
  uniform float uNow;
  uniform float uMaxAge;
  uniform float uShadePass;
  in vec2 vGrid;
  in vec2 vUv;
  out vec4 outColor;
  ${AGE_GLSL}
  void main() {
    ivec2 t = clamp(ivec2(floor((vGrid + 0.5) / uTile)), ivec2(0), textureSize(uTiles, 0) - 1);
    float seen = texelFetch(uTiles, t, 0).r;
    float age = max(0.0, uNow - seen);
    if (seen < 0.0 || age > uMaxAge) discard;
    float shade;
    vec3 rgb = ageColor(texture(uImage, vUv).rgb, age, shade);
    outColor = vec4(rgb, 1.0 - uShadePass);
  }
`

function noRaycast() {
  // Picking uses the scene's points, never these surfaces.
}

interface Entry {
  view: CapturedView
  /** Grid cells a triangle draws (see {@link ViewMeshData.used}). */
  used: Uint8Array
  mesh: Mesh<BufferGeometry, ShaderMaterial>
  tiles: DataTexture
  image: Texture | null
  tilesVersion: number
  layer: number
  disposed: boolean
}

/** Decodes a view's JPEG (tests pass their own). */
export type DecodeImage = (
  blob: Blob
) => Promise<ImageBitmap | HTMLImageElement | HTMLCanvasElement>

const defaultDecode: DecodeImage = (blob) => createImageBitmap(blob)

/** Every captured view as a mesh, kept in step with a {@link CapturedViews}. */
export class ViewMeshes {
  readonly group = new Group()
  readonly hide: ViewHideUniforms
  /** Called when a view's image is ready (redraw). */
  onReady: () => void = () => {}
  private readonly entries = new Map<number, Entry>()
  private readonly layers: (number | null)[] = Array(MAX_VIEWS).fill(null)
  private readonly clock = {
    uNow: { value: 0 },
    uMaxAge: { value: Infinity },
    uShadePass: SHADE_PASS,
  }
  private version = -1
  private readonly anisotropy: number
  private readonly decode: DecodeImage

  constructor(
    hide: ViewHideUniforms = viewHideUniforms(),
    options: { anisotropy?: number; decode?: DecodeImage; onReady?: () => void } = {}
  ) {
    this.hide = hide
    this.anisotropy = options.anisotropy ?? 1
    this.decode = options.decode ?? defaultDecode
    if (options.onReady) this.onReady = options.onReady
    this.group.name = "captured-views"
  }

  get size(): number {
    return this.entries.size
  }

  /** The session clock and the oldest age shown (s). */
  setClock(now: number, maxAge: number) {
    this.clock.uNow.value = now
    this.clock.uMaxAge.value = maxAge
  }

  /** Add, update and drop meshes to match `store`. */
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

  /** Drop every mesh. */
  clear() {
    for (const id of [...this.entries.keys()]) this.remove(id)
    this.version = -1
  }

  dispose() {
    this.clear()
    this.group.removeFromParent()
  }

  private add(view: CapturedView) {
    const data = buildViewMesh(view)
    const geometry = new BufferGeometry()
    geometry.setAttribute("position", new BufferAttribute(data.vertices, 3))
    geometry.setIndex(new BufferAttribute(data.index, 1))
    geometry.boundingSphere = new Sphere(new Vector3(...data.center), data.radius)
    const tiles = new DataTexture(
      new Float32Array(view.tilesX * view.tilesY),
      view.tilesX,
      view.tilesY,
      RedFormat,
      FloatType
    )
    tiles.minFilter = NearestFilter
    tiles.magFilter = NearestFilter
    tiles.generateMipmaps = false
    const material = new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader,
      fragmentShader,
      side: DoubleSide,
      uniforms: {
        uImage: { value: null },
        uTiles: { value: tiles },
        uTile: { value: view.tile },
        uK: { value: new Vector4(...view.K) },
        uSize: { value: new Vector2(view.width, view.height) },
        uLift: { value: VIEW_LIFT },
        ...this.clock,
      },
    })
    const mesh = new Mesh(geometry, material)
    const m = view.m
    mesh.matrixAutoUpdate = false
    mesh.matrix.set(
      m[0],
      m[1],
      m[2],
      m[3],
      m[4],
      m[5],
      m[6],
      m[7],
      m[8],
      m[9],
      m[10],
      m[11],
      0,
      0,
      0,
      1
    )
    mesh.matrixWorldNeedsUpdate = true
    mesh.raycast = noRaycast
    mesh.renderOrder = 1
    mesh.visible = false
    mesh.name = `view-${view.id}`
    const entry: Entry = {
      view,
      used: data.used,
      mesh,
      tiles,
      image: null,
      tilesVersion: -1,
      layer: -1,
      disposed: false,
    }
    this.entries.set(view.id, entry)
    this.group.add(mesh)
    this.setTiles(entry)
    void this.decode(view.image).then(
      (img) => {
        if (entry.disposed) {
          if ("close" in img && typeof img.close === "function") img.close()
          return
        }
        const tex = new Texture(img)
        tex.flipY = false
        tex.generateMipmaps = true
        tex.minFilter = LinearMipmapLinearFilter
        tex.magFilter = LinearFilter
        tex.anisotropy = this.anisotropy
        tex.needsUpdate = true
        entry.image = tex
        material.uniforms.uImage.value = tex
        mesh.visible = true
        this.claimLayer(entry)
        this.onReady()
      },
      () => {
        // An image that doesn't decode leaves the view out.
      }
    )
  }

  private setTiles(entry: Entry) {
    const { view, tiles } = entry
    const data = tiles.image.data as Float32Array
    for (let i = 0; i < view.tiles.length; i++)
      data[i] = view.tiles[i] === VIEW_TILE_HIDDEN ? -1 : view.tiles[i]
    tiles.needsUpdate = true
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
    u.uViewFromScene.value[free]
      .set(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], 0, 0, 0, 1)
      .invert()
    u.uViewK.value[free].set(view.K[0], view.K[1], view.K[2], view.K[3])
    u.uViewSize.value[free].set(
      Math.min(view.width, VIEW_LAYER_W),
      Math.min(view.height, VIEW_LAYER_H)
    )
    this.writeLayer(entry)
    this.updateCount()
  }

  private writeLayer(entry: Entry) {
    const { view, layer, used } = entry
    const tex = this.hide.uViewLayers.value
    const data = tex.image.data as unknown as Float32Array
    const base = layer * VIEW_LAYER_W * VIEW_LAYER_H * 2
    const w = Math.min(view.width, VIEW_LAYER_W)
    const h = Math.min(view.height, VIEW_LAYER_H)
    const tx = view.tilesX
    for (let y = 0; y < h; y++) {
      const row = Math.floor(y / view.tile) * tx
      for (let x = 0; x < w; x++) {
        const o = base + (y * VIEW_LAYER_W + x) * 2
        const s = view.tiles[row + Math.floor(x / view.tile)]
        // Where the view draws nothing (an edge it cut, a face seen
        // edge-on), the points under it stay.
        const i = y * view.width + x
        data[o] = used[i] ? view.depth[i] : 0
        data[o + 1] = s === VIEW_TILE_HIDDEN ? -1 : s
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
    entry.mesh.removeFromParent()
    entry.mesh.geometry.dispose()
    entry.mesh.material.dispose()
    entry.tiles.dispose()
    if (entry.image) {
      const img = entry.image.image as { close?: () => void }
      entry.image.dispose()
      img.close?.()
    }
  }
}
