/**
 * The live view as one three.js mesh: the head camera's newest depth map
 * (`lib/live-view.ts`) as a surface, colored from its video.
 *
 * One instanced draw call over the grid: each instance is a grid cell (two
 * triangles). The vertex shader reads the cell's corner depths from a float
 * texture, so a new frame uploads only the depth (256 KB at 320 x 200) and
 * the pose. A triangle without depth at a corner, or across a depth step
 * (`liveTriangleOk`), collapses to nothing. The fragment shader samples the
 * video at the vertex UVs from the setup, interpolated across the cell, so
 * the surface shows the camera image at full resolution.
 *
 * Each vertex is lit from its normal (`surfaceLight` in
 * `lib/depth-shading.ts`), taken across its neighbours two cells away on
 * each side, so the shape reads on top of the camera's own shading.
 *
 * The surface is pulled a little toward the viewer, so it draws over the
 * scene's points where it has data and the points show everywhere else.
 * `stride` draws every n-th grid cell (the headset uses 2).
 *
 * The scene's points are cell-sized squares at cell centres, which sit up to
 * a cell in front of the surface they belong to, so some still poke through
 * the surface as dots. While the surface shows, the scene's point shader
 * hides every point the head camera sees on or behind the surface
 * ({@link LIVE_HIDE_GLSL}, fed by {@link LiveHideUniforms}): the points show
 * only around the live view and in its holes.
 */
import {
  DataTexture,
  DoubleSide,
  Float32BufferAttribute,
  FloatType,
  GLSL3,
  InstancedBufferGeometry,
  Mesh,
  NearestFilter,
  RedFormat,
  RGFormat,
  ShaderMaterial,
  Matrix4,
  type Texture,
  Vector2,
  Vector4,
} from "three"
import { LIVE_JUMP, type LiveFrame, type LiveSetup, type LiveView } from "@/lib/live-view"
import { SURFACE_LIGHT_GLSL } from "@/lib/depth-shading"

/** The head camera's video element. `leftHalf`: a side-by-side stereo track. */
export interface HeadVideo {
  video: HTMLVideoElement
  leftHalf: boolean
}

/** How far (m) the surface is drawn toward the viewer, over the scene's 2 cm points. */
export const LIVE_LIFT = 0.015
/**
 * A scene point up to this far (m) in front of the live surface still counts
 * as on it and is hidden: half a 2 cm cell, the depth noise at 1-2 m and a
 * little pose disagreement between the scene and the live frame.
 */
export const LIVE_HIDE_MARGIN = 0.04

/** The uniforms a scene point shader needs to hide what the live view covers. */
export interface LiveHideUniforms {
  [name: string]: { value: unknown }
  uLiveOn: { value: number }
  uLiveDepth: { value: DataTexture | null }
  uLiveFromScene: { value: Matrix4 }
  uLiveK: { value: Vector4 }
  uLiveSize: { value: Vector2 }
  uLiveMargin: { value: number }
}

/** A fresh set of {@link LiveHideUniforms}, hiding nothing. */
export function liveHideUniforms(): LiveHideUniforms {
  return {
    uLiveOn: { value: 0 },
    uLiveDepth: { value: null },
    uLiveFromScene: { value: new Matrix4() },
    uLiveK: { value: new Vector4(1, 1, 0, 0) },
    uLiveSize: { value: new Vector2(1, 1) },
    uLiveMargin: { value: LIVE_HIDE_MARGIN },
  }
}

/**
 * GLSL for a scene point shader (with {@link LiveHideUniforms}):
 * `liveHides(p)` is true for a point `p` (in the scene frame, the frame the
 * live mesh's matrix is in) that the head camera sees on or behind the live
 * surface.
 */
export const LIVE_HIDE_GLSL = /* glsl */ `
  uniform float uLiveOn;
  uniform sampler2D uLiveDepth;
  uniform mat4 uLiveFromScene;
  uniform vec4 uLiveK;
  uniform vec2 uLiveSize;
  uniform float uLiveMargin;
  bool liveHides(vec3 p) {
    if (uLiveOn < 0.5) return false;
    vec4 c = uLiveFromScene * vec4(p, 1.0);
    if (c.z < 0.05) return false;
    vec2 px = vec2(uLiveK.x * c.x / c.z + uLiveK.z, uLiveK.y * c.y / c.z + uLiveK.w);
    if (px.x < -0.5 || px.y < -0.5 || px.x > uLiveSize.x - 0.5 || px.y > uLiveSize.y - 0.5)
      return false;
    float d = texture2D(uLiveDepth, (px + 0.5) / uLiveSize).r;
    return d > 0.0 && c.z > d - uLiveMargin;
  }
`

const vertexShader = /* glsl */ `
  uniform sampler2D uDepth;
  uniform sampler2D uUv;
  uniform vec4 uK;
  uniform int uCols;
  uniform int uStride;
  uniform float uJump;
  uniform float uLift;
  uniform vec4 uUvRect;
  out vec2 vUv;
  out vec3 vNormal;
  float depthAt(ivec2 p) { return texelFetch(uDepth, p, 0).r; }
  vec2 uvAt(ivec2 p) { return texelFetch(uUv, p, 0).rg; }
  vec3 gridPoint(ivec2 q, float d) {
    return vec3((float(q.x) - uK.z) / uK.x * d, (float(q.y) - uK.w) / uK.y * d, d);
  }
  // The grid point at q, or p (depth d) when q has no depth or is across a step.
  vec3 neighbour(ivec2 q, float d, vec3 p) {
    q = clamp(q, ivec2(0), textureSize(uDepth, 0) - 1);
    float dq = depthAt(q);
    if (dq <= 0.0 || abs(dq - d) > 2.0 * uJump * d) return p;
    return gridPoint(q, dq);
  }
  void main() {
    ivec2 cell = ivec2(gl_InstanceID % uCols, gl_InstanceID / uCols) * uStride;
    ivec2 s = ivec2(uStride);
    // position.xy: this vertex's corner of the cell; position.z: its triangle.
    ivec2 me = cell + ivec2(position.xy) * s;
    ivec2 a = position.z < 0.5 ? cell : cell + ivec2(s.x, 0);
    ivec2 b = position.z < 0.5 ? cell + ivec2(s.x, 0) : cell + s;
    ivec2 c = cell + ivec2(0, s.y);
    float da = depthAt(a);
    float db = depthAt(b);
    float dc = depthAt(c);
    float lo = min(da, min(db, dc));
    float hi = max(da, max(db, dc));
    float uvLo = min(min(uvAt(a).x, uvAt(b).x), uvAt(c).x);
    if (lo <= 0.0 || hi - lo > uJump * lo || uvLo < 0.0) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      vUv = vec2(0.0);
      vNormal = vec3(0.0);
      return;
    }
    float d = depthAt(me);
    vec3 p = gridPoint(me, d);
    ivec2 sx = ivec2(2 * uStride, 0);
    ivec2 sy = ivec2(0, 2 * uStride);
    vec3 n = cross(neighbour(me + sx, d, p) - neighbour(me - sx, d, p),
                   neighbour(me + sy, d, p) - neighbour(me - sy, d, p));
    vNormal = dot(n, n) > 1.0e-12 ? normalMatrix * normalize(n) : vec3(0.0);
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    mv.xyz *= max(0.0, 1.0 - uLift / max(length(mv.xyz), 1.0e-3));
    gl_Position = projectionMatrix * mv;
    vec2 uv = uvAt(me);
    // The video texture's rows run bottom up (flipY).
    vUv = vec2(uUvRect.x + uv.x * uUvRect.z, 1.0 - (uUvRect.y + uv.y * uUvRect.w));
  }
`

const fragmentShader = /* glsl */ `
  uniform sampler2D uVideo;
  in vec2 vUv;
  in vec3 vNormal;
  out vec4 outColor;
  ${SURFACE_LIGHT_GLSL}
  void main() {
    outColor = vec4(texture(uVideo, vUv).rgb * surfaceLight(vNormal), 1.0);
  }
`

// Two triangles per cell: (0,0) (1,0) (0,1) and (1,0) (1,1) (0,1).
const CORNERS = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1]

function noRaycast() {
  // Picking uses the scene's points, never this surface.
}

export class LiveMesh {
  readonly mesh: Mesh<InstancedBufferGeometry, ShaderMaterial>
  readonly stride: number
  /** Shared with the scene's point shader, see {@link LIVE_HIDE_GLSL}. */
  readonly hide: LiveHideUniforms
  private depthTex: DataTexture | null = null
  private uvTex: DataTexture | null = null
  private setupId = -1
  private frameSeq = -1
  private liveVersion = -1

  constructor(stride = 1, hide: LiveHideUniforms = liveHideUniforms()) {
    this.stride = Math.max(1, Math.round(stride))
    this.hide = hide
    const geometry = new InstancedBufferGeometry()
    geometry.setAttribute("position", new Float32BufferAttribute(CORNERS, 3))
    geometry.instanceCount = 0
    const material = new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader,
      fragmentShader,
      side: DoubleSide,
      uniforms: {
        uDepth: { value: null },
        uUv: { value: null },
        uVideo: { value: null },
        uK: { value: [1, 1, 0, 0] },
        uCols: { value: 0 },
        uStride: { value: this.stride },
        uJump: { value: LIVE_JUMP * this.stride },
        uLift: { value: LIVE_LIFT },
        uUvRect: { value: [0, 0, 1, 1] },
      },
    })
    this.mesh = new Mesh(geometry, material)
    this.mesh.matrixAutoUpdate = false
    this.mesh.frustumCulled = false
    this.mesh.raycast = noRaycast
    this.mesh.renderOrder = 2
    this.mesh.visible = false
  }

  /** Use a new grid: its UVs and intrinsics. */
  setSetup(setup: LiveSetup) {
    if (setup.setup === this.setupId) return
    this.setupId = setup.setup
    this.frameSeq = -1
    this.uvTex?.dispose()
    this.depthTex?.dispose()
    this.uvTex = floatTexture(setup.uv, setup.width, setup.height, 2)
    this.depthTex = floatTexture(
      new Float32Array(setup.width * setup.height),
      setup.width,
      setup.height,
      1
    )
    const cols = Math.floor((setup.width - 1) / this.stride)
    const rows = Math.floor((setup.height - 1) / this.stride)
    const u = this.mesh.material.uniforms
    u.uUv.value = this.uvTex
    u.uDepth.value = this.depthTex
    u.uK.value = [...setup.K]
    u.uCols.value = cols
    this.hide.uLiveDepth.value = this.depthTex
    this.hide.uLiveK.value.set(setup.K[0], setup.K[1], setup.K[2], setup.K[3])
    this.hide.uLiveSize.value.set(setup.width, setup.height)
    this.mesh.geometry.instanceCount = cols * rows
  }

  /** Show a frame: its depth and where the camera was. */
  setFrame(frame: LiveFrame) {
    const tex = this.depthTex
    if (!tex || frame.setup !== this.setupId || frame.seq === this.frameSeq) return
    this.frameSeq = frame.seq
    ;(tex.image.data as Float32Array).set(frame.depth)
    tex.needsUpdate = true
    const m = frame.m
    this.mesh.matrix.set(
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
    this.mesh.matrixWorldNeedsUpdate = true
    this.hide.uLiveFromScene.value.copy(this.mesh.matrix).invert()
  }

  /**
   * The head camera's video texture. `leftHalf`: a side-by-side stereo
   * track, whose left half is the left eye.
   */
  setVideo(texture: Texture | null, leftHalf: boolean) {
    const u = this.mesh.material.uniforms
    u.uVideo.value = texture
    u.uUvRect.value = [0, 0, leftHalf ? 0.5 : 1, 1]
  }

  /** Load the live view's setup and frame when they changed. */
  update(live: LiveView) {
    if (this.liveVersion === live.version) return
    this.liveVersion = live.version
    if (live.setup) this.setSetup(live.setup)
    if (live.frame) this.setFrame(live.frame)
  }

  /** Draw the surface when `want` and it has a frame and a video. */
  show(want: boolean) {
    this.mesh.visible = want && this.ready
    this.hide.uLiveOn.value = this.mesh.visible ? 1 : 0
  }

  get ready(): boolean {
    return this.frameSeq >= 0 && this.mesh.material.uniforms.uVideo.value !== null
  }

  dispose() {
    this.hide.uLiveOn.value = 0
    this.hide.uLiveDepth.value = null
    this.mesh.removeFromParent()
    this.mesh.geometry.dispose()
    this.mesh.material.dispose()
    this.uvTex?.dispose()
    this.depthTex?.dispose()
  }
}

function floatTexture(data: Float32Array, w: number, h: number, channels: 1 | 2): DataTexture {
  const tex = new DataTexture(data, w, h, channels === 1 ? RedFormat : RGFormat, FloatType)
  tex.minFilter = NearestFilter
  tex.magFilter = NearestFilter
  tex.generateMipmaps = false
  tex.needsUpdate = true
  return tex
}
