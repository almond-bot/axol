/**
 * Camera point clouds as three.js points: a depth grid and the camera image
 * it belongs to, drawn as one point per depth cell, each showing the image
 * over its own patch of surface. The live clouds (`lib/scene-clouds.ts`) and
 * the kept views (`lib/scene-views.ts`) both draw this way.
 *
 * One draw call per cloud and no per-point buffers: the vertex shader takes
 * its cell from `gl_VertexID` and reads the depth there and around it from a
 * float texture. A new frame uploads only the depth (576 KB at 480 x 300)
 * and the image.
 *
 * - **Footprint.** A cell's neighbours on the same surface (within
 *   `CLOUD_JUMP` of its depth) give the surface's slope there. The cell's
 *   patch of surface, a parallelogram, is projected to the screen, and the
 *   point is sized to cover it (`CLOUD_GROW` times, so neighbours overlap and
 *   no seam shows). Seen from any side, the points close into a surface.
 *   Across a depth step a cell takes no slope from the other side, so object
 *   outlines stay sharp.
 * - **Color.** The fragment shader maps each fragment back onto the cell's
 *   patch and takes the image's color there, so the points show the image
 *   at its full resolution (twice the depth grid's), and a close look shows
 *   the image, not flat squares. Fragments outside the patch draw nothing.
 *   There is no blur or lighting: the color is the camera's. A live cloud
 *   colored from the camera's video (`lib/cloud-video.ts`) maps the place
 *   on the patch through the camera's lens into the raw video frame instead
 *   ({@link lensUV}); a fragment the video doesn't cover draws nothing.
 * - **Kept views** also carry per-tile states from the server: tiles not to
 *   draw and when each tile's surface was last seen, so **Scene age** hides
 *   and fades them like the voxels. A kept point also hides where a live
 *   cloud shows its surface or sees through it ({@link CLOUD_HIDE_GLSL}).
 *
 * The voxels draw only where no cloud covers them: their shader hides what a
 * live cloud covers ({@link CLOUD_HIDE_GLSL}) and what a kept view shows
 * (`VIEW_HIDE_GLSL` in `lib/kept-views.ts`).
 *
 * During the depth shading pass (`lib/depth-shading.ts`) the points write
 * alpha 0, which tells the shading to go light on them: a camera image
 * already shows its own edges.
 */
import {
  BufferGeometry,
  Data3DTexture,
  DataTexture,
  FloatType,
  GLSL3,
  Group,
  LinearFilter,
  Matrix3,
  Matrix4,
  NearestFilter,
  Points,
  RedFormat,
  RepeatWrapping,
  ClampToEdgeWrapping,
  ShaderMaterial,
  Sphere,
  Texture,
  Vector2,
  Vector3,
  Vector4,
  type Camera,
  type Object3D,
  UnsignedByteType,
  type WebGLProgramParametersWithUniforms,
} from "three"
import { CoverGrid } from "@/lib/live-cover"
import {
  RANGE_AZ,
  RANGE_EL,
  RANGE_EL_MAX,
  RANGE_EL_MIN,
  RANGE_MARGIN,
  RANGE_NEAR,
  RANGE_SLACK,
  RangeImage,
} from "@/lib/live-range"
import { SHADE_PASS } from "@/lib/depth-shading"
import { AGE_GLSL } from "@/lib/scene-cloud"
import type { CloudFrame, CloudImage, LiveClouds, VideoLens } from "@/lib/scene-clouds"

/** Neighbouring cells within this share of a cell's depth are on its surface. */
export const CLOUD_JUMP = 0.04
/** Points cover this many times their patch, so neighbours overlap and no seam shows. */
export const CLOUD_GROW = 1.6
/** A patch seen at a grazing angle draws at most this many times its square-on size. */
export const CLOUD_MAX_STRETCH = 6
/** Live clouds that can hide what is under them (one per depth camera). */
export const MAX_LIVE_CLOUDS = 3
/**
 * A voxel or kept point within this distance (m, or this share of the
 * depth) in front of a live cloud's surface, or anywhere between the camera
 * and it, is covered by it.
 */
export const CLOUD_HIDE_MARGIN = 0.03
export const CLOUD_HIDE_FRAC = 0.02

/** The uniforms a shader needs to hide what the live clouds cover. */
export interface CloudHideUniforms {
  [name: string]: { value: unknown }
  uCloudOn: { value: number[] }
  uCloudDepth0: { value: Texture | null }
  uCloudDepth1: { value: Texture | null }
  uCloudDepth2: { value: Texture | null }
  uCloudFromScene: { value: Matrix4[] }
  uCloudK: { value: Vector4[] }
  uCloudSize: { value: Vector2[] }
}

/** A fresh set of {@link CloudHideUniforms}, hiding nothing. */
export function cloudHideUniforms(): CloudHideUniforms {
  const n = MAX_LIVE_CLOUDS
  return {
    uCloudOn: { value: Array(n).fill(0) },
    uCloudDepth0: { value: null },
    uCloudDepth1: { value: null },
    uCloudDepth2: { value: null },
    uCloudFromScene: { value: Array.from({ length: n }, () => new Matrix4()) },
    uCloudK: { value: Array.from({ length: n }, () => new Vector4(1, 1, 0, 0)) },
    uCloudSize: { value: Array.from({ length: n }, () => new Vector2(1, 1)) },
  }
}

/** Points a layer adds to the live cover: xyz, how many, and the layer's
 * frame (its world matrix places them). A lidar also gives where it sees
 * from (`origin`), and its points fill the range image (lib/live-range.ts). */
export interface CoverSource {
  points: () => { positions: Float32Array; count: number }[]
  frame: () => Object3D | null
  origin?: () => Object3D | null
}

/** How often the live cover is built again (ms). */
export const COVER_PERIOD_MS = 300

/** Hides a map point in a filled cell of the live cover (world frame). */
export const COVER_GLSL = /* glsl */ `
uniform highp sampler3D uCover;
uniform vec3 uCoverOrigin;
uniform vec3 uCoverSize;
uniform float uCoverOn;
bool coverHides(vec3 world) {
  if (uCoverOn < 0.5) return false;
  vec3 uvw = (world - uCoverOrigin) / uCoverSize;
  if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) return false;
  return texture(uCover, uvw).r > 0.01;
}
`

const glslFloat = (v: number) => (Number.isInteger(v) ? `${v}.0` : `${v}`)

/** Hides a map point the live lidar now sees past (world frame; see lib/live-range.ts). */
export const RANGE_GLSL = /* glsl */ `
uniform highp sampler2D uRange;
uniform mat4 uLidarFromWorld;
uniform float uRangeOn;
bool rangeHides(vec3 world) {
  if (uRangeOn < 0.5) return false;
  vec3 p = (uLidarFromWorld * vec4(world, 1.0)).xyz;
  float r = length(p);
  if (r < ${glslFloat(RANGE_NEAR)}) return false;
  float el = atan(p.z, length(p.xy));
  float v = (el - (${glslFloat(RANGE_EL_MIN)})) / ${glslFloat(RANGE_EL_MAX - RANGE_EL_MIN)};
  if (v < 0.0 || v >= 1.0) return false;
  float u = (atan(p.y, p.x) + 3.14159265) / 6.28318531;
  ivec2 texel = ivec2(min(floor(u * ${glslFloat(RANGE_AZ)}), ${glslFloat(RANGE_AZ - 1)}), floor(v * ${glslFloat(RANGE_EL)}));
  float s = texelFetch(uRange, texel, 0).r;
  return s > 0.0 && r < s - (${glslFloat(RANGE_MARGIN)} + ${glslFloat(RANGE_SLACK)} * s);
}
`

/**
 * The live clouds' hiding, shared with layers outside the scene (the lidar
 * map): the uniforms, and the scene's frame they are in (null while no scene
 * is drawn). It also keeps the live cover: where the live lidar scan and the
 * fused scene have points (see lib/live-cover.ts).
 */
export class LiveHide {
  readonly uniforms = cloudHideUniforms()
  frame: Object3D | null = null
  readonly grid = new CoverGrid()
  readonly coverTexture: Data3DTexture
  readonly cover: {
    uCover: { value: Data3DTexture }
    uCoverOrigin: { value: Vector3 }
    uCoverSize: { value: Vector3 }
    uCoverOn: { value: number }
  }
  readonly range = new RangeImage()
  readonly rangeTexture: DataTexture
  readonly rangeUniforms: {
    uRange: { value: DataTexture }
    uLidarFromWorld: { value: Matrix4 }
    uRangeOn: { value: number }
  }
  private sources = new Map<string, CoverSource>()
  private readonly lidarFrom = new Matrix4()
  /** An object on the robot's floor: the live cover centres on it. */
  private centre: Object3D | null = null
  private builtAt = -Infinity
  private readonly world = new Vector3()

  constructor() {
    const [nx, ny, nz] = this.grid.dims
    const tex = new Data3DTexture(this.grid.data, nx, ny, nz)
    tex.format = RedFormat
    tex.type = UnsignedByteType
    tex.minFilter = LinearFilter
    tex.magFilter = LinearFilter
    tex.unpackAlignment = 1
    tex.needsUpdate = true
    this.coverTexture = tex
    this.cover = {
      uCover: { value: tex },
      uCoverOrigin: { value: new Vector3() },
      uCoverSize: { value: new Vector3(...this.grid.size) },
      uCoverOn: { value: 0 },
    }
    const range = new DataTexture(this.range.data, RANGE_AZ, RANGE_EL, RedFormat, FloatType)
    range.minFilter = NearestFilter
    range.magFilter = NearestFilter
    range.wrapS = RepeatWrapping
    range.wrapT = ClampToEdgeWrapping
    range.needsUpdate = true
    this.rangeTexture = range
    this.rangeUniforms = {
      uRange: { value: range },
      uLidarFromWorld: { value: new Matrix4() },
      uRangeOn: { value: 0 },
    }
  }

  /** Centre the live cover on `object` (on the robot's floor), or stop (null). */
  setCentre(object: Object3D | null) {
    this.centre = object
  }

  /** Let `source` fill the live cover (`key`: one per layer). */
  addSource(key: string, source: CoverSource) {
    this.sources.set(key, source)
  }

  removeSource(key: string, source: CoverSource) {
    if (this.sources.get(key) === source) this.sources.delete(key)
  }

  /**
   * Build the live cover again around `centre` (an object on the robot's
   * floor), at most every {@link COVER_PERIOD_MS}. Returns whether it did.
   */
  updateCover(centre: Object3D | null = this.centre, now = performance.now()): boolean {
    if (now - this.builtAt < COVER_PERIOD_MS) return false
    this.builtAt = now
    const grid = this.grid
    if (!centre || this.sources.size === 0) {
      if (this.cover.uCoverOn.value === 0 && this.rangeUniforms.uRangeOn.value === 0) return false
      this.cover.uCoverOn.value = 0
      this.rangeUniforms.uRangeOn.value = 0
      return true
    }
    centre.getWorldPosition(this.world)
    grid.reset([this.world.x, this.world.y, this.world.z])
    const range = this.range
    range.reset()
    let ranged = false
    for (const source of this.sources.values()) {
      const frame = source.frame()
      if (!frame) continue
      frame.updateWorldMatrix(true, false)
      const origin = ranged ? null : (source.origin?.() ?? null)
      if (origin) {
        origin.updateWorldMatrix(true, false)
        this.rangeUniforms.uLidarFromWorld.value.copy(origin.matrixWorld).invert()
        this.lidarFrom.copy(this.rangeUniforms.uLidarFromWorld.value).multiply(frame.matrixWorld)
        ranged = true
      }
      for (const { positions, count } of source.points()) {
        grid.add(positions, count, frame.matrixWorld.elements)
        if (origin) range.add(positions, count, this.lidarFrom.elements)
      }
    }
    range.finish()
    this.rangeUniforms.uRangeOn.value = ranged && range.filled > 0 ? 1 : 0
    this.rangeTexture.needsUpdate = true
    this.cover.uCoverOrigin.value.set(...grid.origin)
    this.cover.uCoverOn.value = grid.filled > 0 ? 1 : 0
    this.coverTexture.needsUpdate = true
    return true
  }
  // The other layer's frame in the scene's frame, and whether a scene is drawn.
  readonly toScene = { uToScene: { value: new Matrix4() }, uHideOn: { value: 0 } }

  attach(frame: Object3D | null) {
    this.frame = frame
  }

  detach(frame: Object3D | null) {
    if (this.frame === frame) this.frame = null
  }

  /** Place `object`'s frame in the scene's, once per frame before drawing it. */
  place(object: Object3D | null) {
    const on = this.frame !== null && object !== null
    this.toScene.uHideOn.value = on ? 1 : 0
    if (on)
      this.toScene.uToScene.value
        .copy(this.frame!.matrixWorld)
        .invert()
        .multiply(object!.matrixWorld)
  }
}

/** The map points' shader change: skip a point a live camera cloud or the
 * live cover hides, or one the live lidar sees past. */
export function mapHideShader(hide: LiveHide) {
  return (shader: WebGLProgramParametersWithUniforms) => {
    Object.assign(shader.uniforms, hide.uniforms, hide.toScene, hide.cover, hide.rangeUniforms)
    shader.vertexShader = shader.vertexShader
      .replace(
        "void main() {",
        `uniform mat4 uToScene;\nuniform float uHideOn;\n${CLOUD_HIDE_GLSL}\n${COVER_GLSL}\n${RANGE_GLSL}\nvoid main() {`
      )
      .replace(
        "#include <fog_vertex>",
        `#include <fog_vertex>
        if ((uHideOn > 0.5 && cloudHides((uToScene * vec4(transformed, 1.0)).xyz)) ||
            coverHides((modelMatrix * vec4(transformed, 1.0)).xyz) ||
            rangeHides((modelMatrix * vec4(transformed, 1.0)).xyz)) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          gl_PointSize = 0.0;
        }`
      )
  }
}

export function liveHide(): LiveHide {
  return new LiveHide()
}

/** Point live cloud `i`'s hiding at `cloud` (null: it hides nothing). */
export function setCloudHide(hide: CloudHideUniforms, i: number, cloud: CloudPoints | null) {
  if (i < 0 || i >= MAX_LIVE_CLOUDS) return
  const tex = cloud?.depthTexture ?? null
  const on = cloud !== null && tex !== null && cloud.points.visible
  hide.uCloudOn.value[i] = on ? 1 : 0
  const key = `uCloudDepth${i}` as "uCloudDepth0"
  hide[key].value = on ? tex : null
  if (!on || !cloud) return
  const u = cloud.uniforms
  hide.uCloudFromScene.value[i].copy(cloud.points.matrix).invert()
  hide.uCloudK.value[i].copy(u.uK.value as Vector4)
  hide.uCloudSize.value[i].copy(u.uDepthSize.value as Vector2)
}

/**
 * GLSL for a shader with {@link CloudHideUniforms}: `cloudHides(p)` is true
 * for a point `p` (scene frame) that a shown live cloud sees on its surface
 * or in front of it (the camera sees through it: it is gone). A point behind
 * a live cloud's surface stays: that camera can't see it.
 */
export const CLOUD_HIDE_GLSL = /* glsl */ `
  uniform float uCloudOn[${MAX_LIVE_CLOUDS}];
  uniform sampler2D uCloudDepth0;
  uniform sampler2D uCloudDepth1;
  uniform sampler2D uCloudDepth2;
  uniform mat4 uCloudFromScene[${MAX_LIVE_CLOUDS}];
  uniform vec4 uCloudK[${MAX_LIVE_CLOUDS}];
  uniform vec2 uCloudSize[${MAX_LIVE_CLOUDS}];
  bool cloudCovers(sampler2D depth, mat4 fromScene, vec4 k, vec2 size, vec3 p) {
    vec4 c = fromScene * vec4(p, 1.0);
    if (c.z < 0.05) return false;
    vec2 px = vec2(k.x * c.x / c.z + k.z, k.y * c.y / c.z + k.w);
    if (px.x < -0.5 || px.y < -0.5 || px.x > size.x - 0.5 || px.y > size.y - 0.5) return false;
    float d = texelFetch(depth, clamp(ivec2(floor(px + 0.5)), ivec2(0), ivec2(size) - 1), 0).r;
    return d > 0.0 && c.z < d + max(${CLOUD_HIDE_MARGIN.toFixed(4)}, ${CLOUD_HIDE_FRAC.toFixed(4)} * d);
  }
  bool cloudHides(vec3 p) {
    if (uCloudOn[0] > 0.5 && cloudCovers(uCloudDepth0, uCloudFromScene[0], uCloudK[0], uCloudSize[0], p)) return true;
    if (uCloudOn[1] > 0.5 && cloudCovers(uCloudDepth1, uCloudFromScene[1], uCloudK[1], uCloudSize[1], p)) return true;
    if (uCloudOn[2] > 0.5 && cloudCovers(uCloudDepth2, uCloudFromScene[2], uCloudK[2], uCloudSize[2], p)) return true;
    return false;
  }
`

const vertexShader = /* glsl */ `
  uniform sampler2D uDepth;
  uniform vec2 uDepthSize;
  uniform vec2 uImageSize;
  uniform vec4 uK;
  uniform float uScale;
  uniform float uGrow;
  uniform float uMaxPoint;
  #ifdef KEPT
  uniform sampler2D uTiles;
  uniform float uTile;
  uniform float uNow;
  uniform float uMaxAge;
  uniform mat4 uSceneFromCam;
  out float vAge;
  ${CLOUD_HIDE_GLSL}
  #endif
  // The cell's centre in the image (px), the map from a fragment's offset
  // (px) to its place on the cell's patch (cells), and the point's size (px).
  out vec2 vPc;
  flat out mat2 vToCell;
  flat out float vSize;
  void drop() {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vPc = vec2(0.0);
    vToCell = mat2(0.0);
    vSize = 0.0;
    #ifdef KEPT
    vAge = 0.0;
    #endif
  }
  float depthAt(ivec2 q) { return texelFetch(uDepth, q, 0).r; }
  // The depth's slope along one axis (m per cell), from the neighbours on
  // the cell's surface.
  float slope(float lo, float hi, float z) {
    float lim = ${CLOUD_JUMP.toFixed(4)} * z;
    bool a = lo > 0.0 && abs(lo - z) <= lim;
    bool b = hi > 0.0 && abs(hi - z) <= lim;
    return a && b ? 0.5 * (hi - lo) : a ? z - lo : b ? hi - z : 0.0;
  }
  void main() {
    int cols = int(uDepthSize.x);
    ivec2 q = ivec2(gl_VertexID % cols, gl_VertexID / cols);
    float z = depthAt(q);
    if (z <= 0.0) { drop(); return; }
    ivec2 top = ivec2(uDepthSize) - 1;
    float zx = slope(depthAt(ivec2(max(q.x - 1, 0), q.y)), depthAt(ivec2(min(q.x + 1, top.x), q.y)), z);
    float zy = slope(depthAt(ivec2(q.x, max(q.y - 1, 0))), depthAt(ivec2(q.x, min(q.y + 1, top.y))), z);
    vec2 r = (vec2(q) - uK.zw) / uK.xy;
    vec3 p = vec3(r * z, z);
    #ifdef KEPT
    ivec2 t = clamp(q / int(uTile), ivec2(0), textureSize(uTiles, 0) - 1);
    float seen = texelFetch(uTiles, t, 0).r;
    float age = max(0.0, uNow - seen);
    if (seen < 0.0 || age > uMaxAge || cloudHides((uSceneFromCam * vec4(p, 1.0)).xyz)) {
      drop();
      return;
    }
    vAge = age;
    #endif
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;
    // The patch's sides (one cell along x and y on the surface) in view
    // space, then on screen (px, y down).
    mat3 rot = mat3(modelViewMatrix);
    vec3 tu = rot * vec3(z / uK.x + r.x * zx, r.y * zx, zx);
    vec3 tv = rot * vec3(r.x * zy, z / uK.y + r.y * zy, zy);
    float w = max(-mv.z, 1.0e-3);
    vec2 su = uScale * vec2(tu.x * w + mv.x * tu.z, -(tu.y * w + mv.y * tu.z)) / (w * w);
    vec2 sv = uScale * vec2(tv.x * w + mv.x * tv.z, -(tv.y * w + mv.y * tv.z)) / (w * w);
    vec2 extent = abs(su) + abs(sv);
    // Seen at a grazing angle a patch gets long and thin: cap it.
    float square = z / uK.x * uScale / w;
    float size = min(max(extent.x, extent.y), ${CLOUD_MAX_STRETCH.toFixed(1)} * square) * uGrow;
    gl_PointSize = clamp(size, 1.0, uMaxPoint);
    mat2 J = mat2(su, sv);
    vToCell = abs(determinant(J)) > 1.0e-6 ? inverse(J) : mat2(0.0);
    vSize = gl_PointSize;
    vPc = (vec2(q) + 0.5) * uImageSize / uDepthSize - 0.5;
  }
`

/**
 * Where grid position `(x, y)` (cells; the grid's rectified intrinsics `K`)
 * lands in the camera's raw video eye, as fractions of its width and
 * height, or null outside it. The fragment shader's `lensUV` does the same;
 * `almond_axol/scene/clouds.py::video_uv` is the reference.
 */
export function lensUV(
  lens: VideoLens,
  K: readonly number[],
  x: number,
  y: number
): [number, number] | null {
  const rx = (x - K[2]) / K[0]
  const ry = (y - K[3]) / K[1]
  const R = lens.R
  const X = R[0] * rx + R[1] * ry + R[2]
  const Y = R[3] * rx + R[4] * ry + R[5]
  const Z = R[6] * rx + R[7] * ry + R[8]
  if (Z <= 1e-6) return null
  const nx = X / Z
  const ny = Y / Z
  const r2 = nx * nx + ny * ny
  if (r2 > lens.maxR2) return null
  const [k1, k2, p1, p2, k3, k4, k5, k6] = lens.dist
  const radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
  const dx = nx * radial + 2 * p1 * nx * ny + p2 * (r2 + 2 * nx * nx)
  const dy = ny * radial + p1 * (r2 + 2 * ny * ny) + 2 * p2 * nx * ny
  const u = (lens.K[0] * dx + lens.K[2] + 0.5) / lens.width
  const v = (lens.K[1] * dy + lens.K[3] + 0.5) / lens.height
  if (u < 0 || u > 1 || v < 0 || v > 1) return null
  return [u, v]
}

const fragmentShader = /* glsl */ `
  uniform sampler2D uImage;
  uniform vec2 uDepthSize;
  uniform vec2 uImageSize;
  uniform float uGrow;
  uniform float uShadePass;
  uniform vec4 uK;
  // Coloring from the video (lensUV in cloud-points.ts).
  uniform float uLensOn;
  uniform vec2 uLensSize;
  uniform vec4 uLensK;
  uniform vec4 uLensD0;
  uniform vec4 uLensD1;
  uniform mat3 uLensR;
  uniform float uLensMaxR2;
  vec2 lensUV(vec2 g) {
    vec3 ray = uLensR * vec3((g - uK.zw) / uK.xy, 1.0);
    if (ray.z <= 1.0e-6) return vec2(-1.0);
    vec2 n = ray.xy / ray.z;
    float r2 = dot(n, n);
    if (r2 > uLensMaxR2) return vec2(-1.0);
    float radial = (1.0 + r2 * (uLensD0.x + r2 * (uLensD0.y + r2 * uLensD1.x)))
      / (1.0 + r2 * (uLensD1.y + r2 * (uLensD1.z + r2 * uLensD1.w)));
    float p1 = uLensD0.z;
    float p2 = uLensD0.w;
    vec2 d = n * radial + vec2(
      2.0 * p1 * n.x * n.y + p2 * (r2 + 2.0 * n.x * n.x),
      p1 * (r2 + 2.0 * n.y * n.y) + 2.0 * p2 * n.x * n.y);
    vec2 uv = (uLensK.xy * d + uLensK.zw + 0.5) / uLensSize;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec2(-1.0);
    return uv;
  }
  in vec2 vPc;
  flat in mat2 vToCell;
  flat in float vSize;
  #ifdef KEPT
  in float vAge;
  ${AGE_GLSL}
  #endif
  out vec4 outColor;
  void main() {
    // Where this fragment lies on the cell's patch, in cells from its centre.
    vec2 c = vToCell * ((gl_PointCoord - 0.5) * vSize);
    if (max(abs(c.x), abs(c.y)) > 0.5 * uGrow) discard;
    vec2 px = vPc + c * uImageSize / uDepthSize;
    vec3 rgb;
    if (uLensOn > 0.5) {
      // px is a grid position here (the image size is the grid's).
      vec2 uv = lensUV(px);
      if (uv.x < 0.0) discard;
      rgb = texture(uImage, uv).rgb;
    } else {
      rgb = texture(uImage, (px + 0.5) / uImageSize).rgb;
    }
    #ifdef KEPT
    float shade;
    rgb = ageColor(rgb, vAge, shade);
    #endif
    outColor = vec4(rgb, 1.0 - uShadePass);
  }
`

/** What a cloud draws: a depth grid, its intrinsics and the image over it. */
export interface CloudData {
  width: number
  height: number
  /** Grid intrinsics `[fx, fy, cx, cy]`. */
  K: readonly number[]
  /** `T_scene_cam`, top three rows of the 4x4, row-major. */
  m: readonly number[]
  depth: Float32Array
  imageWidth: number
  imageHeight: number
}

/** The row-major 3x4 `m` as a 4x4. */
export function poseMatrix(m: readonly number[], out = new Matrix4()): Matrix4 {
  return out.set(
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
}

/**
 * The bounding sphere of a grid's points in the camera frame (every
 * `step`-th cell): centre and radius, or null without depth.
 */
export function cloudBounds(
  data: Pick<CloudData, "width" | "height" | "K" | "depth">,
  step = 4
): Sphere | null {
  const { width: w, height: h, K, depth } = data
  let n = 0
  const c = new Vector3()
  const pts: number[] = []
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const z = depth[y * w + x]
      if (!(z > 0)) continue
      const px = ((x - K[2]) / K[0]) * z
      const py = ((y - K[3]) / K[1]) * z
      pts.push(px, py, z)
      c.x += px
      c.y += py
      c.z += z
      n++
    }
  }
  if (!n) return null
  c.divideScalar(n)
  let r2 = 0
  for (let i = 0; i < pts.length; i += 3) {
    const dx = pts[i] - c.x
    const dy = pts[i + 1] - c.y
    const dz = pts[i + 2] - c.z
    r2 = Math.max(r2, dx * dx + dy * dy + dz * dz)
  }
  // The skipped cells and the points' own size lie a little farther out.
  return new Sphere(c, Math.sqrt(r2) * 1.05 + 0.05)
}

function noRaycast() {
  // Picking uses the scene's voxels, never these points.
}

/** The per-view uniforms every cloud shares: the drawing scale and the largest point. */
export interface CloudViewUniforms {
  [name: string]: { value: unknown }
  uScale: { value: number }
  uMaxPoint: { value: number }
  uGrow: { value: number }
}

export function cloudViewUniforms(): CloudViewUniforms {
  return { uScale: { value: 500 }, uMaxPoint: { value: 64 }, uGrow: { value: CLOUD_GROW } }
}

/**
 * Set the view uniforms for `camera` on a drawing buffer `bufferHeight`
 * device pixels tall: a length L at view distance z draws `L * uScale / z`
 * pixels.
 */
export function setCloudView(
  view: CloudViewUniforms,
  camera: Camera,
  bufferHeight: number,
  maxPoint: number
) {
  view.uScale.value = camera.projectionMatrix.elements[5] * bufferHeight * 0.5
  view.uMaxPoint.value = maxPoint
}

/**
 * One cloud as three.js points. `kept` draws a kept view: tiles, age and
 * hiding under the live clouds (`hide`).
 */
export class CloudPoints {
  readonly points: Points<BufferGeometry, ShaderMaterial>
  private depthTex: DataTexture | null = null
  private imageTex: Texture | null = null
  private tilesTex: DataTexture | null = null

  constructor(view: CloudViewUniforms, options: { kept?: boolean; hide?: CloudHideUniforms } = {}) {
    const kept = options.kept ?? false
    const geometry = new BufferGeometry()
    geometry.setDrawRange(0, 0)
    const uniforms: Record<string, { value: unknown }> = {
      uDepth: { value: null },
      uImage: { value: null },
      uDepthSize: { value: new Vector2(1, 1) },
      uImageSize: { value: new Vector2(1, 1) },
      uK: { value: new Vector4(1, 1, 0, 0) },
      uLensOn: { value: 0 },
      uLensSize: { value: new Vector2(1, 1) },
      uLensK: { value: new Vector4(1, 1, 0, 0) },
      uLensD0: { value: new Vector4() },
      uLensD1: { value: new Vector4() },
      uLensR: { value: new Matrix3() },
      uLensMaxR2: { value: 0 },
      uShadePass: SHADE_PASS,
      ...view,
    }
    if (kept) {
      Object.assign(uniforms, {
        uTiles: { value: null },
        uTile: { value: 16 },
        uNow: { value: 0 },
        uMaxAge: { value: Infinity },
        uSceneFromCam: { value: new Matrix4() },
        ...(options.hide ?? cloudHideUniforms()),
      })
    }
    const material = new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader,
      fragmentShader,
      uniforms,
      defines: kept ? { KEPT: 1 } : {},
    })
    this.points = new Points(geometry, material)
    this.points.matrixAutoUpdate = false
    this.points.raycast = noRaycast
    this.points.renderOrder = 2
    this.points.visible = false
    // Culled by the bounding sphere each grid sets (see setDepth).
    this.points.frustumCulled = kept
  }

  get uniforms() {
    return this.points.material.uniforms
  }

  /** The depth texture, for hiding what this cloud covers. */
  get depthTexture(): DataTexture | null {
    return this.depthTex
  }

  /** Show a new depth grid and pose. The image comes with {@link setImage}. */
  setDepth(data: CloudData) {
    const { width: w, height: h } = data
    let tex = this.depthTex
    if (!tex || tex.image.width !== w || tex.image.height !== h) {
      tex?.dispose()
      tex = new DataTexture(new Float32Array(w * h), w, h, RedFormat, FloatType)
      tex.minFilter = NearestFilter
      tex.magFilter = NearestFilter
      tex.generateMipmaps = false
      this.depthTex = tex
    }
    ;(tex.image.data as Float32Array).set(data.depth)
    tex.needsUpdate = true
    const u = this.uniforms
    u.uDepth.value = tex
    ;(u.uDepthSize.value as Vector2).set(w, h)
    if (u.uLensOn.value) (u.uImageSize.value as Vector2).set(w, h)
    else (u.uImageSize.value as Vector2).set(data.imageWidth, data.imageHeight)
    ;(u.uK.value as Vector4).set(data.K[0], data.K[1], data.K[2], data.K[3])
    this.points.geometry.setDrawRange(0, w * h)
    if (this.points.frustumCulled) {
      this.points.geometry.boundingSphere = cloudBounds(data) ?? new Sphere(new Vector3(), 0)
    }
    poseMatrix(data.m, this.points.matrix)
    this.points.matrixWorldNeedsUpdate = true
    if (u.uSceneFromCam) (u.uSceneFromCam.value as Matrix4).copy(this.points.matrix)
  }

  /**
   * The image over the grid: a decoded JPEG, or with `lens` a raw video
   * frame (one eye) the lens maps the grid into. Call before
   * {@link setDepth}. The caller keeps the image until replaced.
   */
  setImage(image: CloudImage, lens: VideoLens | null = null) {
    const u = this.uniforms
    u.uLensOn.value = lens ? 1 : 0
    if (lens) {
      ;(u.uLensSize.value as Vector2).set(lens.width, lens.height)
      ;(u.uLensK.value as Vector4).set(lens.K[0], lens.K[1], lens.K[2], lens.K[3])
      const d = lens.dist
      ;(u.uLensD0.value as Vector4).set(d[0], d[1], d[2], d[3])
      ;(u.uLensD1.value as Vector4).set(d[4], d[5], d[6], d[7])
      const R = lens.R
      ;(u.uLensR.value as Matrix3).set(R[0], R[1], R[2], R[3], R[4], R[5], R[6], R[7], R[8])
      u.uLensMaxR2.value = lens.maxR2
    }
    this.imageTex?.dispose()
    const tex = new Texture(image as TexImageSource)
    tex.flipY = false
    tex.generateMipmaps = false
    tex.minFilter = LinearFilter
    tex.magFilter = LinearFilter
    tex.needsUpdate = true
    this.imageTex = tex
    this.uniforms.uImage.value = tex
  }

  /** A kept view's tile states: session seconds last seen, or < 0 not to draw. */
  setTiles(states: Float32Array, tilesX: number, tilesY: number, tile: number) {
    let tex = this.tilesTex
    if (!tex || tex.image.width !== tilesX || tex.image.height !== tilesY) {
      tex?.dispose()
      tex = new DataTexture(new Float32Array(tilesX * tilesY), tilesX, tilesY, RedFormat, FloatType)
      tex.minFilter = NearestFilter
      tex.magFilter = NearestFilter
      tex.generateMipmaps = false
      this.tilesTex = tex
    }
    ;(tex.image.data as Float32Array).set(states)
    tex.needsUpdate = true
    this.uniforms.uTiles.value = tex
    this.uniforms.uTile.value = tile
  }

  /** A kept view's clock: the session time and the oldest age shown (s). */
  setClock(now: number, maxAge: number) {
    if (!this.uniforms.uNow) return
    this.uniforms.uNow.value = now
    this.uniforms.uMaxAge.value = maxAge
  }

  get ready(): boolean {
    return this.depthTex !== null && this.imageTex !== null
  }

  dispose() {
    this.points.removeFromParent()
    this.points.geometry.dispose()
    this.points.material.dispose()
    this.depthTex?.dispose()
    this.imageTex?.dispose()
    this.tilesTex?.dispose()
    this.depthTex = this.imageTex = this.tilesTex = null
  }
}

/**
 * Each depth camera's live cloud as {@link CloudPoints}, kept in step with a
 * {@link LiveClouds}. The first {@link MAX_LIVE_CLOUDS} cameras (by slot)
 * also hide what they cover, through `hide`.
 */
export class LiveCloudPoints {
  readonly group = new Group()
  private readonly items = new Map<string, { points: CloudPoints; frame: CloudFrame | null }>()
  private readonly view: CloudViewUniforms
  private readonly hide: CloudHideUniforms

  constructor(view: CloudViewUniforms, hide: CloudHideUniforms) {
    this.view = view
    this.hide = hide
    this.group.name = "live-clouds"
  }

  get size(): number {
    return this.items.size
  }

  /** Match `store` at time `now` (ms, its clock): a stale camera's cloud hides. */
  sync(store: LiveClouds, now: number) {
    for (const [slot, item] of this.items) {
      if (!store.clouds.has(slot)) {
        item.points.dispose()
        this.items.delete(slot)
      }
    }
    for (const [slot, cloud] of store.clouds) {
      let item = this.items.get(slot)
      if (!item) {
        item = { points: new CloudPoints(this.view), frame: null }
        this.items.set(slot, item)
        this.group.add(item.points.points)
      }
      if (item.frame !== cloud.frame) {
        item.frame = cloud.frame
        item.points.setImage(cloud.image, cloud.fromVideo ? cloud.frame.lens : null)
        item.points.setDepth(cloud.frame)
      }
      item.points.points.visible = item.points.ready && store.fresh(slot, now)
    }
    const slots = [...this.items.keys()].sort()
    for (let i = 0; i < MAX_LIVE_CLOUDS; i++) {
      const item = i < slots.length ? this.items.get(slots[i]) : undefined
      setCloudHide(this.hide, i, item?.points ?? null)
    }
  }

  /** The drawn cloud of `slot`, if any. */
  get(slot: string): CloudPoints | undefined {
    return this.items.get(slot)?.points
  }

  dispose() {
    for (const item of this.items.values()) item.points.dispose()
    this.items.clear()
    for (let i = 0; i < MAX_LIVE_CLOUDS; i++) setCloudHide(this.hide, i, null)
    this.group.removeFromParent()
  }
}
