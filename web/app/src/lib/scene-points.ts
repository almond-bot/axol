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
 */
import { BufferAttribute, BufferGeometry, DynamicDrawUsage, ShaderMaterial } from "three"
import type { SceneCloud } from "@/lib/scene-cloud"
import { LIVE_HIDE_GLSL, type LiveHideUniforms } from "@/lib/live-mesh"
import { SPLAT_FRAGMENT_GLSL, SPLAT_MAX_POINT, SPLAT_VERTEX_GLSL } from "@/lib/scene-splat"
import { SURFACE_LIGHT_GLSL } from "@/lib/depth-shading"
import { MAX_GRADIENT } from "@/lib/scene-surface"
import { AGE_SHADE_FLOOR } from "@/lib/scene-cloud"

const vertexShader = /* glsl */ `
  attribute vec3 rgb;
  attribute float seen;
  // The cell's level: its LOD plus one (see levelCode in lib/scene-cloud.ts).
  attribute float level;
  // Brightness change along the surface, 1 = MAX_GRADIENT (0-255) per cell.
  attribute vec3 grad;
  uniform float uNow;
  uniform float uMaxAge;
  uniform float uVoxel;
  varying vec3 vColor;
  varying float vShade;
  ${LIVE_HIDE_GLSL}
  ${SPLAT_VERTEX_GLSL}
  void main() {
    float age = max(0.0, uNow - seen);
    // Parked points (see PARK_LIMIT in lib/scene-cloud.ts), points older
    // than Scene age allows and points under the live view are dropped.
    if (position.x > 1.0e8 || age > uMaxAge || liveHides(position)) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float cell = uVoxel * 0.5 * exp2(level);
    vec3 gradient = grad * (${(MAX_GRADIENT / 255).toFixed(6)} / cell);
    gl_PointSize = splatVertex(mv.xyz, normal, gradient, cell, 1.0);
    // Mirrors ageShade() in lib/scene-cloud.ts.
    float t = clamp((age - 3.0) / 177.0, 0.0, 1.0);
    float shade = 1.0 - ${(1 - AGE_SHADE_FLOOR).toFixed(4)} * t * t * (3.0 - 2.0 * t);
    float grey = dot(rgb, vec3(0.299, 0.587, 0.114));
    vColor = mix(vec3(grey), rgb, 0.3 + 0.7 * shade) * shade;
    vShade = shade;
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
    this.attrs = [
      [position, 3],
      [rgb, 3],
      [seen, 1],
      [level, 1],
      [normal, 3],
      [grad, 3],
    ]
    for (const [a] of this.attrs) a.setUsage(DynamicDrawUsage)
    this.geometry.setAttribute("position", position)
    this.geometry.setAttribute("rgb", rgb)
    this.geometry.setAttribute("seen", seen)
    this.geometry.setAttribute("level", level)
    this.geometry.setAttribute("normal", normal)
    this.geometry.setAttribute("grad", grad)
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
  }
}
