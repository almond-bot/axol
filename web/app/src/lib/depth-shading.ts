/**
 * Depth shading for a 3D view of the fused scene (eye-dome lighting): each
 * pixel is darkened by how far it sits behind its neighbours on screen, so
 * object outlines, depth steps and the shape of a surface read even where
 * the scene has no reliable normals or lighting of its own.
 *
 * The view draws as usual. Then the scene draws again into a depth texture
 * (same objects, same shaders: the splats' and the live view's depth comes
 * out of their own vertex shaders), and a full-screen pass multiplies the
 * screen by the shade. Drawing the scene into an off-screen target and
 * copying it would save the second pass, but three.js writes its own
 * materials linear into a target and the scene's shaders write display
 * colors, so the copy can't be right for both.
 *
 * The shade follows each step relative to the view distance (as in
 * Boucheny's EDL), so an edge looks the same near and far, and the
 * background (no depth) never darkens anything. Steps under
 * `DEPTH_SHADE_MIN_STEP` of the distance don't count: the scene's splats
 * each sit at one depth, so neighbouring splats of one surface differ by up
 * to a cell, and shading those would outline every splat.
 *
 * Captured views (`lib/view-mesh.ts`) are camera images: their own edges
 * and texture already show the shape, and the full shade on their depth
 * noise reads as a cartoon. While the depth pass draws, {@link SHADE_PASS}
 * is 1 and they write alpha 0; the shade on those pixels is
 * `DEPTH_SHADE_SOFT` as strong and ignores steps under
 * `DEPTH_SHADE_SOFT_MIN_STEP`.
 */
import {
  BufferGeometry,
  Camera,
  CustomBlending,
  DepthTexture,
  Float32BufferAttribute,
  FloatType,
  GLSL3,
  Mesh,
  NearestFilter,
  OrthographicCamera,
  PerspectiveCamera,
  Scene,
  ShaderMaterial,
  SrcColorFactor,
  Vector2,
  WebGLRenderTarget,
  ZeroFactor,
  type Object3D,
  type WebGLRenderer,
} from "three"

/** How dark the steps get: the shade is exp(-strength * mean relative step). */
export const DEPTH_SHADE_STRENGTH = 50
/** Steps smaller than this fraction of the view distance don't shade. */
export const DEPTH_SHADE_MIN_STEP = 0.03
/** How far (px, at device pixels) the shade looks for a nearer neighbour. */
export const DEPTH_SHADE_RADIUS = 1.6
/** The darkest a pixel gets, so dark outlines never hide the color under them. */
export const DEPTH_SHADE_FLOOR = 0.25
/** How strong the shade is on a captured view's pixels, as a share of the full shade. */
export const DEPTH_SHADE_SOFT = 0.35
/** On a captured view's pixels, steps smaller than this fraction of the view distance don't shade. */
export const DEPTH_SHADE_SOFT_MIN_STEP = 0.06

/**
 * 1 while the depth shading pass draws the scene, else 0. Shared as a
 * uniform by the materials that want a lighter shade (they write alpha 0
 * while it is 1).
 */
export const SHADE_PASS = { value: 0 }

/**
 * The shade of a pixel at view distance `z` (m) with neighbours at
 * `neighbours` (m; 0 or less: background). The fragment shader mirrors it.
 */
export function depthShade(
  z: number,
  neighbours: readonly number[],
  strength = DEPTH_SHADE_STRENGTH,
  minStep = DEPTH_SHADE_MIN_STEP,
  floor = DEPTH_SHADE_FLOOR
): number {
  let sum = 0
  for (const n of neighbours) if (n > 0) sum += Math.max(0, (z - n) / z - minStep)
  return Math.max(floor, Math.exp((-strength * sum) / Math.max(1, neighbours.length)))
}

const vertexShader = /* glsl */ `
  out vec2 vUv;
  void main() {
    vUv = position.xy * 0.5 + 0.5;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`

const fragmentShader = /* glsl */ `
  uniform sampler2D uDepth;
  uniform sampler2D uColor;
  uniform float uSoft;
  uniform float uSoftMinStep;
  uniform vec2 uTexel;
  uniform float uNear;
  uniform float uFar;
  uniform float uOrtho;
  uniform float uStrength;
  uniform float uMinStep;
  uniform float uRadius;
  uniform float uFloor;
  in vec2 vUv;
  out vec4 outColor;
  // The view distance at a depth buffer value; 0 for the background.
  float viewZ(float d) {
    if (d >= 1.0) return 0.0;
    return uOrtho > 0.5
      ? uNear + d * (uFar - uNear)
      : uNear * uFar / (uFar - d * (uFar - uNear));
  }
  void main() {
    float z = viewZ(texture(uDepth, vUv).r);
    if (z <= 0.0) discard;
    const vec2 dirs[8] = vec2[8](
      vec2(1.0, 0.0), vec2(0.7071, 0.7071), vec2(0.0, 1.0), vec2(-0.7071, 0.7071),
      vec2(-1.0, 0.0), vec2(-0.7071, -0.7071), vec2(0.0, -1.0), vec2(0.7071, -0.7071)
    );
    // A captured view's pixel (alpha 0 in the depth pass) takes a lighter shade.
    bool soft = texture(uColor, vUv).a < 0.5;
    float minStep = soft ? uSoftMinStep : uMinStep;
    float strength = soft ? uStrength * uSoft : uStrength;
    float sum = 0.0;
    for (int i = 0; i < 8; i++) {
      float n = viewZ(texture(uDepth, vUv + dirs[i] * uRadius * uTexel).r);
      if (n > 0.0) sum += max(0.0, (z - n) / z - minStep);
    }
    float shade = max(uFloor, exp(-strength * sum / 8.0));
    if (shade > 0.995) discard;
    outColor = vec4(vec3(shade), 1.0);
  }
`

/**
 * Draws a scene, then darkens it by its depth steps. Call {@link render}
 * in place of `renderer.render(scene, camera)`.
 */
export class DepthShading {
  /** Turn the shading off to draw the scene alone. */
  enabled = true
  private readonly target: WebGLRenderTarget
  private readonly quad: Mesh<BufferGeometry, ShaderMaterial>
  private readonly quadScene = new Scene()
  private readonly quadCamera = new OrthographicCamera(-1, 1, 1, -1, 0, 1)
  private readonly size = new Vector2()

  constructor(
    strength = DEPTH_SHADE_STRENGTH,
    minStep = DEPTH_SHADE_MIN_STEP,
    radius = DEPTH_SHADE_RADIUS,
    floor = DEPTH_SHADE_FLOOR
  ) {
    const depthTexture = new DepthTexture(1, 1, FloatType)
    depthTexture.minFilter = NearestFilter
    depthTexture.magFilter = NearestFilter
    this.target = new WebGLRenderTarget(1, 1, { depthTexture, depthBuffer: true })
    const geometry = new BufferGeometry()
    // One triangle over the whole screen.
    geometry.setAttribute(
      "position",
      new Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)
    )
    const material = new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader,
      fragmentShader,
      depthTest: false,
      depthWrite: false,
      transparent: true,
      // Multiply the screen by the shade.
      blending: CustomBlending,
      blendSrc: ZeroFactor,
      blendDst: SrcColorFactor,
      uniforms: {
        uDepth: { value: depthTexture },
        uColor: { value: this.target.texture },
        uSoft: { value: DEPTH_SHADE_SOFT },
        uSoftMinStep: { value: DEPTH_SHADE_SOFT_MIN_STEP },
        uTexel: { value: new Vector2(1, 1) },
        uNear: { value: 0.1 },
        uFar: { value: 100 },
        uOrtho: { value: 0 },
        uStrength: { value: strength },
        uMinStep: { value: minStep },
        uRadius: { value: radius },
        uFloor: { value: floor },
      },
    })
    this.quad = new Mesh(geometry, material)
    this.quad.frustumCulled = false
    this.quadScene.add(this.quad)
  }

  /** Draw `scene` from `camera` to the screen (or the current target), shaded. */
  render(renderer: WebGLRenderer, scene: Object3D, camera: Camera) {
    renderer.render(scene, camera)
    if (!this.enabled) return
    const out = renderer.getRenderTarget()
    renderer.getDrawingBufferSize(this.size)
    const w = Math.max(1, Math.floor(this.size.x))
    const h = Math.max(1, Math.floor(this.size.y))
    if (this.target.width !== w || this.target.height !== h) this.target.setSize(w, h)
    const u = this.quad.material.uniforms
    u.uTexel.value.set(1 / w, 1 / h)
    const cam = camera as PerspectiveCamera | OrthographicCamera
    u.uNear.value = cam.near
    u.uFar.value = cam.far
    u.uOrtho.value = (cam as OrthographicCamera).isOrthographicCamera ? 1 : 0
    const autoClear = renderer.autoClear
    renderer.setRenderTarget(this.target)
    renderer.autoClear = true
    SHADE_PASS.value = 1
    try {
      renderer.render(scene, camera)
    } finally {
      SHADE_PASS.value = 0
    }
    renderer.setRenderTarget(out)
    renderer.autoClear = false
    renderer.render(this.quadScene, this.quadCamera)
    renderer.autoClear = autoClear
  }

  dispose() {
    this.target.depthTexture?.dispose()
    this.target.dispose()
    this.quad.geometry.dispose()
    this.quad.material.dispose()
  }
}

/** How much of a surface's color the light takes away when it faces off the light. */
export const SURFACE_LIGHT = 0.15
/** The light's direction in view space: from above and a little left of the eye. */
export const SURFACE_LIGHT_DIR: readonly [number, number, number] = [-0.3, 0.55, 0.78]

/**
 * The brightness (0-1) of a surface with unit view-space normal `n`, lit
 * from {@link SURFACE_LIGHT_DIR}; a zero normal is lit as if it faced the
 * eye. The normal's sign doesn't matter: a fitted normal may face either
 * way. {@link SURFACE_LIGHT_GLSL} mirrors it.
 */
export function surfaceLight(n: readonly number[]): number {
  const [x, y, z] = SURFACE_LIGHT_DIR
  const len = Math.hypot(x, y, z)
  const has = Math.hypot(n[0], n[1], n[2]) > 0.5
  const ndl = has ? Math.abs(n[0] * x + n[1] * y + n[2] * z) / len : z / len
  return 1 - SURFACE_LIGHT + SURFACE_LIGHT * ndl
}

/** GLSL: `float surfaceLight(vec3 n)`, see {@link surfaceLight}. */
export const SURFACE_LIGHT_GLSL = /* glsl */ `
  float surfaceLight(vec3 n) {
    vec3 l = normalize(vec3(${SURFACE_LIGHT_DIR.map((v) => v.toFixed(4)).join(", ")}));
    float ndl = dot(n, n) > 0.25 ? abs(dot(normalize(n), l)) : l.z;
    return ${(1 - SURFACE_LIGHT).toFixed(4)} + ${SURFACE_LIGHT.toFixed(4)} * ndl;
  }
`
