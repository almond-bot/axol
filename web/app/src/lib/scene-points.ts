/**
 * The GPU side of a {@link SceneCloud} on the control panel's Teleop page
 * (`components/teleop/scene-layer.tsx`): attributes over the cloud's own
 * buffers and the point shader. Uploads only the ranges that changed.
 *
 * Each point is drawn as a surface splat (`lib/scene-splat.ts`), lit from
 * its fitted normal (`surfaceLight` in `lib/depth-shading.ts`). Fresh
 * points (seen in the last few seconds) are drawn in full color; older ones
 * fade a little darker and greyer (mirrors `ageShade` in `lib/scene-cloud.ts`).
 * Points older than **Scene age** allows, parked points and points under the
 * live view (`LIVE_HIDE_GLSL`) are dropped in the vertex shader.
 *
 * With the cloud's `mesh` on, {@link ScenePointsGpu.mesh} draws the
 * triangles between fitted points (`lib/scene-mesh.ts`) over the same
 * buffers, lit and faded the same way, and the points inside a sheet drop
 * their discs: the discs remain only at the sheets' edges and where the
 * fit found no surface.
 */
import {
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  DynamicDrawUsage,
  Mesh,
  ShaderMaterial,
} from "three"
import type { SceneCloud } from "@/lib/scene-cloud"
import { LIVE_HIDE_GLSL, type LiveHideUniforms } from "@/lib/live-mesh"
import { SPLAT_FRAGMENT_GLSL, SPLAT_MAX_POINT, SPLAT_VERTEX_GLSL } from "@/lib/scene-splat"
import { SURFACE_LIGHT_GLSL } from "@/lib/depth-shading"
import { MAX_GRADIENT } from "@/lib/scene-surface"
import { AGE_SHADE_FLOOR } from "@/lib/scene-cloud"
import { MESH_INDICES_PER_CELL } from "@/lib/scene-mesh"

// Mirrors ageShade() in lib/scene-cloud.ts: color faded for its age.
const AGE_GLSL = /* glsl */ `
  vec3 ageColor(vec3 rgb, float age, out float shade) {
    float t = clamp((age - 3.0) / 177.0, 0.0, 1.0);
    shade = 1.0 - ${(1 - AGE_SHADE_FLOOR).toFixed(4)} * t * t * (3.0 - 2.0 * t);
    float grey = dot(rgb, vec3(0.299, 0.587, 0.114));
    return mix(vec3(grey), rgb, 0.3 + 0.7 * shade) * shade;
  }
`

const vertexShader = /* glsl */ `
  attribute vec3 rgb;
  attribute float seen;
  // The cell's level: its LOD plus one (see levelCode in lib/scene-cloud.ts).
  attribute float level;
  // Brightness change along the surface, 1 = MAX_GRADIENT (0-255) per cell.
  attribute vec3 grad;
  // 1: the point is inside a triangle sheet, which draws it.
  attribute float meshed;
  uniform float uNow;
  uniform float uMaxAge;
  uniform float uVoxel;
  varying vec3 vColor;
  varying float vShade;
  ${LIVE_HIDE_GLSL}
  ${SPLAT_VERTEX_GLSL}
  ${AGE_GLSL}
  void main() {
    float age = max(0.0, uNow - seen);
    // Parked points (see PARK_LIMIT in lib/scene-cloud.ts), points older
    // than Scene age allows, points a sheet draws and points under the live
    // view are dropped.
    if (position.x > 1.0e8 || age > uMaxAge || meshed > 0.5 || liveHides(position)) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float cell = uVoxel * 0.5 * exp2(level);
    vec3 gradient = grad * (${(MAX_GRADIENT / 255).toFixed(6)} / cell);
    gl_PointSize = splatVertex(mv.xyz, normal, gradient, cell, 1.0);
    float shade;
    vColor = ageColor(rgb, age, shade);
    vShade = shade;
  }
`

const meshVertexShader = /* glsl */ `
  attribute vec3 rgb;
  attribute float seen;
  uniform float uNow;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vScene;
  varying float vAge;
  ${AGE_GLSL}
  void main() {
    // A degenerate triangle points at a parked point: off screen.
    if (position.x > 1.0e8) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }
    vScene = position;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    // A fitted normal may face either way: turn the sheet's normals one way
    // (positive along the axis they face most) so they blend across it.
    vec3 a = abs(normal);
    float s = a.x >= a.y && a.x >= a.z ? sign(normal.x) : a.y >= a.z ? sign(normal.y) : sign(normal.z);
    vNormal = normalMatrix * (normal * s);
    vAge = max(0.0, uNow - seen);
    float shade;
    vColor = ageColor(rgb, vAge, shade);
  }
`

const meshFragmentShader = /* glsl */ `
  uniform float uMaxAge;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vScene;
  varying float vAge;
  ${LIVE_HIDE_GLSL}
  ${SURFACE_LIGHT_GLSL}
  void main() {
    if (vAge > uMaxAge || liveHides(vScene)) discard;
    gl_FragColor = vec4(vColor * surfaceLight(vNormal), 1.0);
  }
`

const fragmentShader = /* glsl */ `
  varying vec3 vColor;
  varying float vShade;
  ${SPLAT_FRAGMENT_GLSL}
  ${SURFACE_LIGHT_GLSL}
  void main() {
    // The brightness change across the splat carries over the age fade.
    float lift = splatFragment();
    gl_FragColor = vec4((vColor + vShade * lift) * surfaceLight(vSplatN), 1.0);
  }
`

export class ScenePointsGpu {
  readonly geometry = new BufferGeometry()
  readonly material: ShaderMaterial
  /** The triangle sheets, or null when the cloud has no `mesh`. */
  readonly mesh: Mesh<BufferGeometry, ShaderMaterial> | null
  private readonly index: BufferAttribute | null
  private readonly attrs: [BufferAttribute, number][]
  // -1: upload everything on the first frame (another layer may have taken
  // the dirty ranges, or the buffers are new to this geometry).
  private uploaded = -1

  constructor(cloud: SceneCloud, hide: LiveHideUniforms) {
    const position = new BufferAttribute(cloud.positions, 3)
    const rgb = new BufferAttribute(cloud.colors, 3, true)
    const seen = new BufferAttribute(cloud.seen, 1)
    const level = new BufferAttribute(cloud.levels, 1)
    const normal = new BufferAttribute(cloud.normals, 3, true)
    const grad = new BufferAttribute(cloud.gradients, 3, true)
    const meshed = new BufferAttribute(cloud.meshed, 1)
    this.attrs = [
      [position, 3],
      [rgb, 3],
      [seen, 1],
      [level, 1],
      [normal, 3],
      [grad, 3],
      [meshed, 1],
    ]
    for (const [a] of this.attrs) a.setUsage(DynamicDrawUsage)
    this.geometry.setAttribute("position", position)
    this.geometry.setAttribute("rgb", rgb)
    this.geometry.setAttribute("seen", seen)
    this.geometry.setAttribute("level", level)
    this.geometry.setAttribute("normal", normal)
    this.geometry.setAttribute("grad", grad)
    this.geometry.setAttribute("meshed", meshed)
    this.geometry.setDrawRange(0, 0)
    this.material = new ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        uNow: { value: 0 },
        uMaxAge: { value: Infinity },
        uVoxel: { value: cloud.voxel },
        uHalfHeight: { value: 400 },
        uMaxPoint: { value: SPLAT_MAX_POINT },
        ...hide,
      },
    })
    if (cloud.indices.length) {
      // The sheets share the points' buffers (uploaded once) and the
      // points' uniforms, so the clock and the age limit apply to both.
      const geometry = new BufferGeometry()
      geometry.setAttribute("position", position)
      geometry.setAttribute("rgb", rgb)
      geometry.setAttribute("seen", seen)
      geometry.setAttribute("normal", normal)
      this.index = new BufferAttribute(cloud.indices, 1).setUsage(DynamicDrawUsage)
      geometry.setIndex(this.index)
      geometry.setDrawRange(0, 0)
      const material = new ShaderMaterial({
        vertexShader: meshVertexShader,
        fragmentShader: meshFragmentShader,
        side: DoubleSide,
        uniforms: this.material.uniforms,
      })
      this.mesh = new Mesh(geometry, material)
      this.mesh.frustumCulled = false
      this.mesh.raycast = () => undefined
    } else {
      this.mesh = null
      this.index = null
    }
  }

  setMaxAge(seconds: number) {
    this.material.uniforms.uMaxAge.value = seconds
  }

  /** Upload what changed in the cloud since the last frame. */
  sync(cloud: SceneCloud) {
    if (this.uploaded === cloud.version) return
    const dirty = cloud.takeDirty()
    const all = dirty.full || this.uploaded === -1
    for (const [attr, size] of this.attrs) {
      attr.clearUpdateRanges()
      if (!all) for (const [a, b] of dirty.ranges) attr.addUpdateRange(a * size, (b - a) * size)
      if (all || dirty.ranges.length) attr.needsUpdate = true
    }
    const index = this.index
    if (index && this.mesh) {
      const k = MESH_INDICES_PER_CELL
      index.clearUpdateRanges()
      if (!all) for (const [a, b] of dirty.ranges) index.addUpdateRange(a * k, (b - a) * k)
      if (all || dirty.ranges.length) index.needsUpdate = true
      this.mesh.geometry.setDrawRange(0, cloud.used * k)
    }
    this.geometry.setDrawRange(0, cloud.used)
    this.uploaded = cloud.version
  }

  /**
   * The session clock, the LOD 0 cell size, half the drawing buffer's height
   * (px) and the largest point the GPU draws (px).
   */
  setView(now: number, voxel: number, halfHeight: number, maxPoint: number) {
    const u = this.material.uniforms
    u.uNow.value = now
    u.uVoxel.value = voxel
    u.uHalfHeight.value = halfHeight
    u.uMaxPoint.value = Math.min(SPLAT_MAX_POINT, maxPoint)
  }

  dispose() {
    this.geometry.dispose()
    this.material.dispose()
    this.mesh?.geometry.dispose()
    this.mesh?.material.dispose()
  }
}
