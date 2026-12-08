/**
 * The fused RGB-D scene in the Teleop page's 3D view: one draw call for the
 * whole point budget, fed from a {@link SceneCloud} without going through
 * React. Each frame uploads only the point ranges that changed.
 *
 * Fresh points (seen in the last few seconds) are drawn in full color;
 * older ones fade darker and greyer, so the operator can tell what the
 * cameras see now from what they saw a while ago. **Scene age** hides
 * points older than its limit, in the shader, so switching it costs nothing.
 *
 * Mount it inside a group in the scene frame (the lidar map, or the base's
 * odometry frame). It also draws the depth cameras' view cones, the picked
 * point, and turns a click into a pick while `picking` is on.
 *
 * **Live view** draws the head camera's newest depth frame over the points
 * as a surface colored from the head camera's video (`lib/live-mesh.ts`),
 * from the feed the camera panels already play. It hides while its depth
 * or video is older than half a second. Picking still uses the points.
 */
import { useEffect, useMemo, useRef, useState } from "react"
import { invalidate, useFrame, useThree } from "@react-three/fiber"
import {
  BufferAttribute,
  BufferGeometry,
  DynamicDrawUsage,
  Float32BufferAttribute,
  Group,
  LineBasicMaterial,
  LineSegments,
  Matrix4,
  PerspectiveCamera,
  Raycaster,
  ShaderMaterial,
  Vector2,
  Vector3,
  VideoTexture,
} from "three"
import type { URDFRobot } from "urdf-loader"
import { SCENE_AGE_LIMIT, type SceneAge, type SceneCloud } from "@/lib/scene-cloud"
import type { SceneStream } from "@/lib/scene-stream"
import type { Feed } from "@/lib/camera-feeds"
import { LIVE_HIDE_GLSL, LiveMesh, liveHideUniforms, type LiveHideUniforms } from "@/lib/live-mesh"
import { LIVE_STALE_MS, type LiveView } from "@/lib/live-view"
import { estimateNormal, relativePose12 } from "@/lib/grasp"
import type { Vec3 } from "@/lib/jog"

/** A point picked on the scene, ready for `graspFromHit`. */
export interface ScenePick {
  /** Scene frame (m). */
  point: Vec3
  /** Unit normal, scene frame, pointing back toward the viewer. */
  normal: Vec3
  /** Scene frame to torso frame, top three rows of a 4x4. */
  T_torso_scene: number[]
  /** The server's full-resolution hit, or the page's own estimate. */
  source: "server" | "estimate"
}

// The view asks for coarser cells when it looks at the scene from this far (m).
const LOD1_DISTANCE = 8
// Pointer travel (px) that makes a press an orbit drag rather than a click.
const CLICK_SLOP = 5
const FRUSTUM_DEPTH = 0.15
const MAX_CAMERAS = 6
const PICK_COLOR = "#eff483"

const vertexShader = /* glsl */ `
  attribute vec3 rgb;
  attribute float seen;
  // The cell's level: its LOD plus one (see levelCode in lib/scene-cloud.ts).
  attribute float level;
  uniform float uNow;
  uniform float uMaxAge;
  uniform float uScale;
  uniform float uVoxel;
  varying vec3 vColor;
  ${LIVE_HIDE_GLSL}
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
    gl_PointSize = clamp(cell * uScale / max(-mv.z, 0.05), 1.0, 28.0);
    // Mirrors ageShade() in lib/scene-cloud.ts.
    float t = clamp((age - 3.0) / 177.0, 0.0, 1.0);
    float shade = 1.0 - 0.65 * t * t * (3.0 - 2.0 * t);
    float grey = dot(rgb, vec3(0.299, 0.587, 0.114));
    vColor = mix(vec3(grey), rgb, 0.3 + 0.7 * shade) * shade;
  }
`

const fragmentShader = /* glsl */ `
  varying vec3 vColor;
  void main() {
    gl_FragColor = vec4(vColor, 1.0);
  }
`

/**
 * The GPU side of a {@link SceneCloud}: attributes over the cloud's own
 * buffers, and the shader's uniforms. Uploads only what changed.
 */
class ScenePointsGpu {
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
    this.attrs = [
      [position, 3],
      [rgb, 3],
      [seen, 1],
      [level, 1],
    ]
    for (const [a] of this.attrs) a.setUsage(DynamicDrawUsage)
    this.geometry.setAttribute("position", position)
    this.geometry.setAttribute("rgb", rgb)
    this.geometry.setAttribute("seen", seen)
    this.geometry.setAttribute("level", level)
    this.geometry.setDrawRange(0, 0)
    this.material = new ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        uNow: { value: 0 },
        uMaxAge: { value: Infinity },
        uScale: { value: 500 },
        uVoxel: { value: cloud.voxel },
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

  /** The session clock, the LOD 0 cell size and how many pixels a metre covers at 1 m. */
  setView(now: number, voxel: number, pixelsPerMetre: number) {
    const u = this.material.uniforms
    u.uNow.value = now
    u.uVoxel.value = voxel
    u.uScale.value = pixelsPerMetre
  }

  dispose() {
    this.geometry.dispose()
    this.material.dispose()
  }
}

/** The point cloud itself. */
function ScenePoints({
  cloud,
  age,
  hide,
}: {
  cloud: SceneCloud
  age: SceneAge
  hide: LiveHideUniforms
}) {
  const gpu = useMemo(() => new ScenePointsGpu(cloud, hide), [cloud, hide])
  useEffect(() => () => gpu.dispose(), [gpu])
  useEffect(() => cloud.subscribe(() => invalidate()), [cloud])
  useEffect(() => {
    gpu.setMaxAge(SCENE_AGE_LIMIT[age])
    invalidate()
    // Fading and the age filter move with the clock: redraw now and then.
    const timer = setInterval(() => {
      if (cloud.count > 0) invalidate()
    }, 1000)
    return () => clearInterval(timer)
  }, [age, cloud, gpu])

  useFrame((three) => {
    gpu.sync(cloud)
    const fov = three.camera instanceof PerspectiveCamera ? three.camera.fov : 50
    gpu.setView(
      cloud.sessionNow(),
      cloud.voxel,
      (three.size.height * three.viewport.dpr) / (2 * Math.tan((fov * Math.PI) / 360))
    )
  })

  return (
    <points geometry={gpu.geometry} material={gpu.material} frustumCulled={false} renderOrder={1} />
  )
}

/**
 * A feed's stream in a muted <video> kept in the page (unseen) so the browser
 * keeps decoding it, as a texture, and when it last showed a new frame.
 */
class LiveVideo {
  readonly video: HTMLVideoElement
  readonly texture: VideoTexture
  /** When the video last showed a new frame (ms, performance.now()). */
  frameAt = -Infinity
  private stopped = true
  private handle = 0
  private timer: ReturnType<typeof setInterval> | null = null

  constructor() {
    const el = document.createElement("video")
    el.muted = true
    el.autoplay = true
    el.playsInline = true
    el.setAttribute("aria-hidden", "true")
    Object.assign(el.style, {
      position: "fixed",
      left: "0",
      top: "0",
      width: "2px",
      height: "2px",
      opacity: "0",
      pointerEvents: "none",
    })
    this.video = el
    this.texture = new VideoTexture(el)
  }

  /** Play `stream`; `onFrame` runs on each new video frame. */
  play(stream: MediaStream, onFrame: () => void) {
    const video = this.video
    this.stopped = false
    document.body.appendChild(video)
    video.srcObject = stream
    void video.play().catch(() => {
      // Muted autoplay is allowed; best effort.
    })
    const seen = () => {
      this.frameAt = performance.now()
      onFrame()
    }
    if (typeof video.requestVideoFrameCallback === "function") {
      const next = () => {
        seen()
        if (!this.stopped) this.handle = video.requestVideoFrameCallback(next)
      }
      this.handle = video.requestVideoFrameCallback(next)
    } else {
      let last = -1
      this.timer = setInterval(() => {
        if (video.currentTime !== last) {
          last = video.currentTime
          seen()
        }
      }, 33)
    }
  }

  stop() {
    this.stopped = true
    if (this.handle) this.video.cancelVideoFrameCallback(this.handle)
    this.handle = 0
    if (this.timer) clearInterval(this.timer)
    this.timer = null
    this.video.srcObject = null
    this.video.remove()
  }

  fresh(now: number): boolean {
    return now - this.frameAt <= LIVE_STALE_MS
  }

  dispose() {
    this.stop()
    this.texture.dispose()
  }
}

/**
 * The live view: the head camera's newest depth frame as a surface, colored
 * from the head camera's feed (the same stream the camera panels play).
 */
function LiveLayer({
  live,
  feed,
  hide,
}: {
  live: LiveView
  feed: Feed | null
  hide: LiveHideUniforms
}) {
  const mesh = useMemo(() => new LiveMesh(1, hide), [hide])
  useEffect(() => () => mesh.dispose(), [mesh])
  const stream = feed?.stream ?? null
  const leftHalf = feed?.leftHalf ?? false
  const source = useMemo(() => (stream ? new LiveVideo() : null), [stream])
  useEffect(() => {
    if (!source || !stream) return
    source.play(stream, () => invalidate())
    return () => source.dispose()
  }, [source, stream])
  useEffect(() => {
    mesh.setVideo(source?.texture ?? null, leftHalf)
    invalidate()
  }, [mesh, source, leftHalf])
  useEffect(() => live.subscribe(() => invalidate()), [live])
  // Look again now and then, so a view that stops updating hides.
  useEffect(() => {
    const timer = setInterval(() => {
      if (mesh.mesh.visible) invalidate()
    }, 250)
    return () => clearInterval(timer)
  }, [mesh])

  useFrame(() => {
    const now = performance.now()
    mesh.update(live)
    mesh.show(source !== null && source.fresh(now) && live.fresh(now))
  })
  return <primitive object={mesh.mesh} />
}

/** Each depth camera's view as a small wireframe cone, from the server's 2 Hz poses. */
function CameraFrusta({ stream }: { stream: SceneStream }) {
  const lines = useMemo(() => {
    const geometry = new BufferGeometry()
    geometry.setAttribute(
      "position",
      new Float32BufferAttribute(new Float32Array(MAX_CAMERAS * 16 * 3), 3).setUsage(
        DynamicDrawUsage
      )
    )
    geometry.setDrawRange(0, 0)
    const object = new LineSegments(
      geometry,
      new LineBasicMaterial({ color: "#7dd3fc", transparent: true, opacity: 0.7 })
    )
    object.frustumCulled = false
    object.raycast = () => undefined
    return object
  }, [])
  useEffect(
    () => () => {
      lines.geometry.dispose()
      ;(lines.material as LineBasicMaterial).dispose()
    },
    [lines]
  )
  const shown = useRef(-1)
  useFrame(() => {
    if (shown.current === stream.camerasVersion) return
    shown.current = stream.camerasVersion
    const attr = lines.geometry.getAttribute("position") as BufferAttribute
    const out = attr.array as Float32Array
    let n = 0
    const put = (m: number[], x: number, y: number, z: number) => {
      out[n * 3] = m[0] * x + m[1] * y + m[2] * z + m[3]
      out[n * 3 + 1] = m[4] * x + m[5] * y + m[6] * z + m[7]
      out[n * 3 + 2] = m[8] * x + m[9] * y + m[10] * z + m[11]
      n++
    }
    for (const cam of stream.cameras.slice(0, MAX_CAMERAS)) {
      const d = FRUSTUM_DEPTH
      const w = d * Math.tan((cam.fov[0] * Math.PI) / 360)
      const h = d * Math.tan((cam.fov[1] * Math.PI) / 360)
      // Optical frame: +X right, +Y down, +Z forward.
      const corners: [number, number][] = [
        [-w, -h],
        [w, -h],
        [w, h],
        [-w, h],
      ]
      corners.forEach(([x, y], i) => {
        put(cam.m, 0, 0, 0)
        put(cam.m, x, y, d)
        const [nx, ny] = corners[(i + 1) % 4]
        put(cam.m, x, y, d)
        put(cam.m, nx, ny, d)
      })
    }
    attr.needsUpdate = true
    lines.geometry.setDrawRange(0, n)
    invalidate()
  })
  // Poses arrive outside React: look for a new set twice a second.
  useEffect(() => {
    const timer = setInterval(() => {
      if (shown.current !== stream.camerasVersion) invalidate()
    }, 500)
    return () => clearInterval(timer)
  }, [stream])
  return <primitive object={lines} />
}

/** The picked point and which way the gripper will come in. */
function PickMarker({ pick }: { pick: Pick<ScenePick, "point" | "normal"> }) {
  const tail = useMemo(
    () =>
      new Float32Array([
        ...pick.point,
        pick.point[0] + pick.normal[0] * 0.1,
        pick.point[1] + pick.normal[1] * 0.1,
        pick.point[2] + pick.normal[2] * 0.1,
      ]),
    [pick]
  )
  useEffect(() => invalidate(), [pick])
  return (
    <>
      <mesh position={pick.point} renderOrder={7}>
        <sphereGeometry args={[0.012, 16, 12]} />
        <meshBasicMaterial color={PICK_COLOR} depthTest={false} />
      </mesh>
      <lineSegments renderOrder={7}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[tail, 3]} />
        </bufferGeometry>
        <lineBasicMaterial color={PICK_COLOR} depthTest={false} />
      </lineSegments>
    </>
  )
}

/**
 * Turns a click on the canvas into a pick on the scene: an instant hit on
 * the points here, then the server's full-resolution hit and normal. The
 * click is read from the canvas element, so the points never take part in
 * pointer events (raycasting the whole cloud on every move would stall).
 */
function ScenePicker({
  cloud,
  stream,
  robot,
  frame,
  onPending,
  onPick,
}: {
  cloud: SceneCloud
  stream: SceneStream
  robot: URDFRobot
  frame: React.RefObject<Group | null>
  onPending: (pick: Pick<ScenePick, "point" | "normal"> | null) => void
  onPick: (pick: ScenePick) => void
}) {
  const { gl, camera } = useThree()
  const callbacks = useRef({ onPending, onPick })
  useEffect(() => {
    callbacks.current = { onPending, onPick }
  })
  useEffect(() => {
    const el = gl.domElement
    let down: [number, number] | null = null
    const raycaster = new Raycaster()
    const onDown = (e: PointerEvent) => {
      down = e.button === 0 ? [e.clientX, e.clientY] : null
    }
    const onUp = async (e: PointerEvent) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > CLICK_SLOP) return
      down = null
      const group = frame.current
      if (!group) return
      const rect = el.getBoundingClientRect()
      const ndc = new Vector2(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1
      )
      raycaster.setFromCamera(ndc, camera)
      group.updateWorldMatrix(true, false)
      const toScene = new Matrix4().copy(group.matrixWorld).invert()
      const origin = raycaster.ray.origin.clone().applyMatrix4(toScene)
      const dir = raycaster.ray.direction.clone().transformDirection(toScene)
      const hit = cloud.pick(origin.toArray(), dir.toArray())
      if (!hit) {
        callbacks.current.onPending(null)
        return
      }
      const back: Vec3 = [-dir.x, -dir.y, -dir.z]
      const guess = estimateNormal(cloud.neighbours(hit.point, cloud.cellSize * 2.5), back)
      callbacks.current.onPending({ point: hit.point, normal: guess })
      const reply = await stream.pick(origin.toArray() as Vec3, dir.toArray() as Vec3)
      if (reply?.hit) {
        callbacks.current.onPick({
          point: reply.hit.point,
          normal: reply.hit.normal,
          T_torso_scene: reply.T_torso_scene,
          source: "server",
        })
        return
      }
      // No answer from the server: the page's own hit, posed from the view.
      const torso = robot.links.root
      if (!torso) return
      torso.updateWorldMatrix(true, false)
      group.updateWorldMatrix(true, false)
      callbacks.current.onPick({
        point: hit.point,
        normal: guess,
        T_torso_scene: relativePose12(torso.matrixWorld.elements, group.matrixWorld.elements),
        source: "estimate",
      })
    }
    el.addEventListener("pointerdown", onDown)
    el.addEventListener("pointerup", onUp)
    return () => {
      el.removeEventListener("pointerdown", onDown)
      el.removeEventListener("pointerup", onUp)
    }
  }, [gl, camera, cloud, stream, robot, frame])
  return null
}

/** Tells the server where the view looks and how much detail it can draw. */
function ViewReporter({
  cloud,
  stream,
  frame,
  live,
}: {
  cloud: SceneCloud
  stream: SceneStream
  frame: React.RefObject<Group | null>
  live: boolean
}) {
  const s = useMemo(() => ({ target: new Vector3(), inv: new Matrix4() }), [])
  useFrame((three) => {
    const group = frame.current
    const controls = three.controls as unknown as { target?: Vector3 } | null
    if (!group || !controls?.target) return
    group.updateWorldMatrix(true, false)
    s.inv.copy(group.matrixWorld).invert()
    const far = three.camera.position.distanceTo(controls.target) > LOD1_DISTANCE
    s.target.copy(controls.target).applyMatrix4(s.inv)
    stream.setView({
      lod: far ? 1 : 0,
      budget: cloud.capacity,
      focus: [s.target.x, s.target.y, s.target.z],
      fine: !far,
      live,
    })
  })
  return null
}

export function SceneLayer({
  cloud,
  stream,
  robot,
  age,
  frusta,
  live,
  liveFeed,
  picking,
  marker,
  onPick,
}: {
  cloud: SceneCloud
  stream: SceneStream
  /** The live robot, for the torso frame when the server can't answer a pick. */
  robot: URDFRobot
  age: SceneAge
  frusta: boolean
  /** Draw the live view: what the head camera sees now. */
  live: boolean
  /** The head camera's feed, which colors the live view. */
  liveFeed: Feed | null
  /** A click on the view picks a point on the scene. */
  picking: boolean
  /** The pick to show, once the page has it. */
  marker: ScenePick | null
  onPick: (pick: ScenePick) => void
}) {
  const frame = useRef<Group>(null)
  const [pending, setPending] = useState<Pick<ScenePick, "point" | "normal"> | null>(null)
  // A pick the page took over replaces the instant one.
  const [shownMarker, setShownMarker] = useState(marker)
  if (marker !== shownMarker) {
    setShownMarker(marker)
    setPending(null)
  }
  const shown = pending ?? marker
  // Shared by the points and the live view: the points hide under it.
  const hide = useMemo(() => liveHideUniforms(), [])
  return (
    <group ref={frame}>
      <ScenePoints cloud={cloud} age={age} hide={hide} />
      {live && liveFeed && <LiveLayer live={stream.live} feed={liveFeed} hide={hide} />}
      {frusta && <CameraFrusta stream={stream} />}
      {shown && <PickMarker pick={shown} />}
      <ViewReporter cloud={cloud} stream={stream} frame={frame} live={live && liveFeed !== null} />
      {picking && (
        <ScenePicker
          cloud={cloud}
          stream={stream}
          robot={robot}
          frame={frame}
          onPending={setPending}
          onPick={onPick}
        />
      )}
    </group>
  )
}
