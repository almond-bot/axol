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
 * The surface is pulled a little toward the viewer, so it draws over the
 * scene's points where it has data and the points show everywhere else.
 * `stride` draws every n-th grid cell (the headset uses 2).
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
  type Texture,
} from "three"
import { LIVE_JUMP, type LiveFrame, type LiveSetup, type LiveView } from "@/lib/live-view"

/** The head camera's video element. `leftHalf`: a side-by-side stereo track. */
export interface HeadVideo {
  video: HTMLVideoElement
  leftHalf: boolean
}

/** How far (m) the surface is drawn toward the viewer, over the scene's 2 cm points. */
export const LIVE_LIFT = 0.015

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
  float depthAt(ivec2 p) { return texelFetch(uDepth, p, 0).r; }
  vec2 uvAt(ivec2 p) { return texelFetch(uUv, p, 0).rg; }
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
      return;
    }
    float d = depthAt(me);
    vec3 p = vec3((float(me.x) - uK.z) / uK.x * d, (float(me.y) - uK.w) / uK.y * d, d);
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
  out vec4 outColor;
  void main() {
    outColor = vec4(texture(uVideo, vUv).rgb, 1.0);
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
  private depthTex: DataTexture | null = null
  private uvTex: DataTexture | null = null
  private setupId = -1
  private frameSeq = -1
  private liveVersion = -1

  constructor(stride = 1) {
    this.stride = Math.max(1, Math.round(stride))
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
  }

  get ready(): boolean {
    return this.frameSeq >= 0 && this.mesh.material.uniforms.uVideo.value !== null
  }

  dispose() {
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
