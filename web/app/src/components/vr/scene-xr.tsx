/**
 * The robot's surroundings drawn around the operator in the headset: the
 * lidar map and the fused RGB-D scene from the depth cameras.
 *
 * Placement. At session start (and on **Reset screens**, B) the scene is
 * anchored so the head camera sits at the operator's head, facing where they
 * look. Without a head camera pose (no depth cameras), the robot's base is
 * put on the floor under the operator instead. The scene then stays fixed in
 * the room, like the camera screens, and a ring with an arrow marks where the
 * robot is on the map as it drives.
 *
 * Frames. The lidar map is in the map frame. The scene is in the map frame
 * too when the robot is on its map (`status.frame === "map"`), otherwise in
 * the robot's base frame, which the map pose places on the map.
 *
 * Cost. The scene is one point buffer (`lib/scene-cloud.ts`) drawn in one
 * call, uploading only the ranges that changed. The shader draws a share of
 * the points that fits the budget from `lib/vr-scene-lod.ts`, thinned again
 * with distance. The budget is capped for the Quest and lowered when frames
 * run long. Uploads pause while the head moves fast. Points fade darker and
 * greyer as they age, as on the control panel's Teleop page. Their positions
 * and colors come from the cloud's surface fit, like the panel's, but they
 * stay square sprites: the panel's disc splats (`lib/scene-splat.ts`) discard
 * pixels, which costs a tiled mobile GPU its early depth test.
 *
 * Live view. With **Live view** on, the head camera's newest depth frame is
 * drawn over the points as a surface colored from the head camera's video
 * (`lib/live-mesh.ts`), every second grid cell so it stays one small draw
 * call. The video texture is refreshed at most ten times a second, and the
 * server sends at most ten frames a second to a headset. The surface hides
 * when its depth or video is older than half a second.
 */
import { useEffect, useMemo, useRef, type RefObject } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import * as THREE from "three"
import { AGE_SHADE_FLOOR, type SceneCloud } from "@/lib/scene-cloud"
import {
  anchorMatrix,
  baseRef,
  cameraRef,
  chooseServerFine,
  chooseServerLod,
  MotionGate,
  pointCaps,
  PointBudgetGovernor,
  pose12ToMatrix,
  sceneKeepFraction,
  targetFrameMs,
  userYawOf,
  type AnchorRef,
  type SceneDetail,
} from "@/lib/vr-scene-lod"
import type { VrSideSockets } from "@/lib/vr-side-sockets"
import {
  LIVE_HIDE_GLSL,
  LiveMesh,
  liveHideUniforms,
  type HeadVideo,
  type LiveHideUniforms,
} from "@/lib/live-mesh"
import { LIVE_STALE_MS } from "@/lib/live-view"

/** Seconds between map point rebuilds. */
const MAP_REBUILD_S = 3
/** Map point size (m). */
const MAP_POINT_SIZE = 0.04
/** A base-anchored scene may switch to the head camera this long after anchoring (s). */
const UPGRADE_WINDOW_S = 5
/** The live view draws every n-th grid cell in the headset. */
const LIVE_STRIDE = 2
/** Least time between two uploads of the live view's video texture (s). */
const LIVE_VIDEO_S = 0.1
// The scene shader. The distance bands mirror strideForDistance(), the
// hash mirrors keepHash() and the size mirrors pointSizeFor() (all in
// lib/vr-scene-lod.ts). The age fade mirrors ageShade() in lib/scene-cloud.ts.
const sceneVertexShader = /* glsl */ `
  attribute vec3 rgb;
  attribute float seen;
  // The cell's level: its LOD plus one (levelCode in lib/scene-cloud.ts).
  attribute float level;
  uniform float uNow;
  uniform float uKeep;
  uniform float uVoxel;
  uniform float uHalfHeight;
  varying vec3 vColor;
  ${LIVE_HIDE_GLSL}
  float keepHash(uint h) {
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return float(h) / 4294967296.0;
  }
  void drop() {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
  }
  void main() {
    // Parked points (PARK_LIMIT in lib/scene-cloud.ts) and points under
    // the live view are dropped.
    if (position.x > 1.0e8 || liveHides(position)) { drop(); return; }
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    float d = length(mv.xyz);
    float stride = d < 2.5 ? 1.0 : d < 5.0 ? 2.0 : d < 10.0 ? 4.0 : 8.0;
    float keep = uKeep / stride;
    if (keepHash(uint(gl_VertexID)) >= keep) { drop(); return; }
    gl_Position = projectionMatrix * mv;
    float cell = uVoxel * 0.5 * exp2(level);
    float size = cell * 1.15 * inversesqrt(max(keep, 1.0e-4));
    gl_PointSize = clamp(size * projectionMatrix[1][1] * uHalfHeight / max(-mv.z, 0.05), 1.0, 24.0);
    float age = max(0.0, uNow - seen);
    float t = clamp((age - 3.0) / 177.0, 0.0, 1.0);
    float shade = 1.0 - ${(1 - AGE_SHADE_FLOOR).toFixed(4)} * t * t * (3.0 - 2.0 * t);
    float grey = dot(rgb, vec3(0.299, 0.587, 0.114));
    vColor = mix(vec3(grey), rgb, 0.3 + 0.7 * shade) * shade;
  }
`

const sceneFragmentShader = /* glsl */ `
  varying vec3 vColor;
  void main() {
    gl_FragColor = vec4(vColor, 1.0);
  }
`

/**
 * The GPU side of a {@link SceneCloud}: attributes over the cloud's buffers
 * and the scene shader. Uploads only the ranges that changed.
 */
class VrScenePoints {
  readonly points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>
  private readonly attrs: [THREE.BufferAttribute, number][]
  // -1: upload everything on the first sync.
  private uploaded = -1

  readonly cloud: SceneCloud

  constructor(cloud: SceneCloud, hide: LiveHideUniforms) {
    this.cloud = cloud
    const geometry = new THREE.BufferGeometry()
    const position = new THREE.BufferAttribute(cloud.positions, 3)
    const rgb = new THREE.BufferAttribute(cloud.colors, 3, true)
    const seen = new THREE.BufferAttribute(cloud.seen, 1)
    const level = new THREE.BufferAttribute(cloud.levels, 1)
    this.attrs = [
      [position, 3],
      [rgb, 3],
      [seen, 1],
      [level, 1],
    ]
    for (const [a] of this.attrs) a.setUsage(THREE.DynamicDrawUsage)
    geometry.setAttribute("position", position)
    geometry.setAttribute("rgb", rgb)
    geometry.setAttribute("seen", seen)
    geometry.setAttribute("level", level)
    geometry.setDrawRange(0, 0)
    const material = new THREE.ShaderMaterial({
      vertexShader: sceneVertexShader,
      fragmentShader: sceneFragmentShader,
      uniforms: {
        uNow: { value: 0 },
        uKeep: { value: 1 },
        uVoxel: { value: cloud.voxel },
        uHalfHeight: { value: 800 },
        ...hide,
      },
    })
    this.points = new THREE.Points(geometry, material)
    this.points.frustumCulled = false
    this.points.raycast = noRaycast
  }

  /** Upload what changed in the cloud since the last sync. */
  sync() {
    const cloud = this.cloud
    if (this.uploaded === cloud.version) return
    const dirty = cloud.takeDirty()
    const all = dirty.full || this.uploaded === -1
    for (const [attr, size] of this.attrs) {
      attr.clearUpdateRanges()
      if (!all) for (const [a, b] of dirty.ranges) attr.addUpdateRange(a * size, (b - a) * size)
      if (all || dirty.ranges.length) attr.needsUpdate = true
    }
    this.points.geometry.setDrawRange(0, cloud.used)
    this.uploaded = cloud.version
  }

  setView(keep: number, halfHeight: number) {
    const u = this.points.material.uniforms
    u.uNow.value = this.cloud.sessionNow()
    u.uKeep.value = keep
    u.uVoxel.value = this.cloud.voxel
    u.uHalfHeight.value = halfHeight
  }

  dispose() {
    this.points.removeFromParent()
    this.points.geometry.dispose()
    this.points.material.dispose()
  }
}

function noRaycast() {
  // Points never take controller rays: they'd cost a full scan per frame and
  // block the HUD's buttons.
}

export function SceneXR({
  side,
  detail,
  recenterSeq,
  live: liveOn = true,
  headVideo,
}: {
  side: VrSideSockets
  detail: SceneDetail
  /** Bumped by **Reset screens**: anchor again where the operator looks. */
  recenterSeq: number
  /** Draw the live view: what the head camera sees now. */
  live?: boolean
  /** The head camera's <video> from the camera feeds (null: none yet). */
  headVideo?: RefObject<HeadVideo | null>
}) {
  const { gl } = useThree()
  const rootRef = useRef<THREE.Group>(null)
  const sceneGroupRef = useRef<THREE.Group>(null)
  const robotRef = useRef<THREE.Group>(null)

  const mapPointsRef = useRef<THREE.Points>(null)
  // Mutable per-mount state, only touched from the frame loop and cleanup.
  const governorRef = useRef<PointBudgetGovernor | null>(null)
  const gateRef = useRef<MotionGate | null>(null)
  const scenePointsRef = useRef<VrScenePoints | null>(null)
  const liveRef = useRef<{ mesh: LiveMesh; texture: THREE.Texture | null } | null>(null)
  // Shared by the scene's points and the live view: the points hide under it.
  const liveHide = useMemo(() => liveHideUniforms(), [])

  // Per-session state the frame loop reads and writes.
  const live = useRef({
    anchor: null as null | { kind: "head" | "base"; at: number },
    recenterSeq,
    map: { generation: -1, count: -1, builtAt: -Infinity },
    // Live view: when the texture was last uploaded, and when the video's
    // time last moved.
    liveTexAt: -Infinity,
    videoTime: -1,
    videoAt: -Infinity,
  })

  const scratch = useMemo(
    () => ({
      wScene: new THREE.Matrix4(),
      sceneW: new THREE.Matrix4(),
      worldW: new THREE.Matrix4(),
      cam: new THREE.Matrix4(),
      pose: new THREE.Matrix4(),
      fwd: new THREE.Vector3(),
    }),
    []
  )

  useEffect(() => {
    const mapPoints = mapPointsRef.current
    return () => {
      scenePointsRef.current?.dispose()
      scenePointsRef.current = null
      liveRef.current?.mesh.dispose()
      liveRef.current?.texture?.dispose()
      liveRef.current = null
      // The frame loop swaps the geometry, so dispose whichever is current.
      mapPoints?.geometry.dispose()
    }
  }, [])

  useFrame((state, delta) => {
    const root = rootRef.current
    const sceneGroup = sceneGroupRef.current
    const robot = robotRef.current
    const mapPoints = mapPointsRef.current
    if (!root || !sceneGroup || !robot || !mapPoints) return
    governorRef.current ??= new PointBudgetGovernor(pointCaps("normal").scene)
    gateRef.current ??= new MotionGate()
    const governor = governorRef.current
    const gate = gateRef.current
    const session = gl.xr.getSession()
    if (!gl.xr.isPresenting || !session) {
      root.visible = false
      live.current.anchor = null
      gate.reset()
      return
    }
    const s = live.current
    const now = state.clock.elapsedTime
    const cam = gl.xr.getCamera()

    // Budget from frame time, and whether the head is moving too fast for
    // new geometry.
    const caps = pointCaps(detail)
    governor.setCap(caps.scene)
    const budget = governor.update(delta * 1000, targetFrameMs(session.frameRate))
    const mapBudget = Math.round((caps.map * budget) / governor.cap)
    const moving = gate.update(delta, cam.position, cam.quaternion)

    // The map pose, and the scene frame on the map ("W").
    const pose = side.map.pose
    const poseM = pose ? pose12ToMatrix(pose.m, scratch.pose) : null
    if (side.sceneStatus?.frame === "base" && poseM) scratch.wScene.copy(poseM)
    else scratch.wScene.identity()

    // Anchor once per session, again on Reset screens, and once more if the
    // head camera turns up shortly after a base anchor.
    const stream = side.sceneStream
    const cams = stream?.cameras ?? []
    const headCam = cams.find((c) => /overhead|head/i.test(c.slot)) ?? cams[0]
    const recenter = s.recenterSeq !== recenterSeq
    const upgrade =
      s.anchor?.kind === "base" && headCam != null && now - s.anchor.at < UPGRADE_WINDOW_S
    if (!s.anchor || recenter || upgrade) {
      let ref: AnchorRef | null = null
      let kind: "head" | "base" = "head"
      let target = { x: cam.position.x, y: cam.position.y, z: cam.position.z }
      if (headCam) {
        scratch.cam.multiplyMatrices(scratch.wScene, pose12ToMatrix(headCam.m, scratch.cam))
        ref = cameraRef(scratch.cam)
      } else if (poseM) {
        ref = baseRef(poseM)
        kind = "base"
        // local-floor puts the floor at y = 0; a seated "local" space doesn't.
        const floorY = cam.position.y > 0.8 ? 0 : cam.position.y - 1.5
        target = { x: cam.position.x, y: floorY, z: cam.position.z }
      }
      if (ref) {
        anchorMatrix(ref, target, userYawOf(cam.quaternion), root.matrix)
        root.matrixWorldNeedsUpdate = true
        s.anchor = { kind, at: now }
        s.recenterSeq = recenterSeq
      }
    }
    root.visible = s.anchor !== null
    if (!s.anchor) return

    sceneGroup.matrix.copy(scratch.wScene)
    sceneGroup.matrixWorldNeedsUpdate = true

    // Robot marker on the map.
    robot.visible = poseM !== null
    if (poseM) {
      robot.matrix.copy(poseM)
      robot.matrixWorldNeedsUpdate = true
    }

    // The view's focus, 1.5 m ahead of the head, in the scene frame.
    scratch.worldW.copy(root.matrix).invert()
    scratch.sceneW.copy(scratch.wScene).invert()
    const fwd = scratch.fwd
      .set(0, 0, -1)
      .applyQuaternion(cam.quaternion)
      .multiplyScalar(1.5)
      .add(cam.position)
      .applyMatrix4(scratch.worldW)
      .applyMatrix4(scratch.sceneW)

    // The scene cloud: one buffer per stream, uploaded while the head is
    // steady (the changed ranges wait in the cloud meanwhile).
    const cloud = stream?.cloud ?? null
    let scenePoints = scenePointsRef.current
    if (scenePoints && scenePoints.cloud !== cloud) {
      scenePoints.dispose()
      scenePoints = scenePointsRef.current = null
    }
    if (!scenePoints && cloud) {
      scenePoints = scenePointsRef.current = new VrScenePoints(cloud, liveHide)
      sceneGroup.add(scenePoints.points)
    }
    if (scenePoints && cloud) {
      if (!moving) scenePoints.sync()
      const eye = cam.cameras[0]?.viewport
      const halfHeight = eye && eye.w > 0 ? eye.w / 2 : (state.size.height * state.viewport.dpr) / 2
      scenePoints.setView(sceneKeepFraction(budget, cloud.count), halfHeight)
    }

    // The live view: the head camera's newest depth frame, colored from its video.
    const liveView = stream?.live ?? null
    const head = liveOn ? (headVideo?.current ?? null) : null
    let lv = liveRef.current
    if (head && liveView) {
      if (!lv) {
        lv = liveRef.current = { mesh: new LiveMesh(LIVE_STRIDE, liveHide), texture: null }
        sceneGroup.add(lv.mesh.mesh)
      }
      if (lv.texture?.image !== head.video) {
        lv.texture?.dispose()
        const texture = new THREE.Texture(head.video)
        texture.minFilter = THREE.LinearFilter
        texture.magFilter = THREE.LinearFilter
        texture.generateMipmaps = false
        lv.texture = texture
        lv.mesh.setVideo(texture, head.leftHalf)
      }
      lv.mesh.update(liveView)
      const ms = performance.now()
      const video = head.video
      if (video.currentTime !== s.videoTime) {
        s.videoTime = video.currentTime
        s.videoAt = ms
      }
      const shown =
        video.readyState >= 2 &&
        ms - s.videoAt <= LIVE_STALE_MS &&
        lv.mesh.ready &&
        liveView.fresh(ms)
      if (shown && now - s.liveTexAt >= LIVE_VIDEO_S) {
        lv.texture!.needsUpdate = true
        s.liveTexAt = now
      }
      lv.mesh.show(shown)
    } else if (lv) {
      lv.mesh.show(false)
    }

    // Map points: a decimated copy within the map budget, rebuilt now and
    // then (and at once when the map is replaced).
    const map = side.map
    const m = s.map
    const replaced = map.generation !== m.generation
    const grown = Math.abs(map.count - m.count) > Math.max(1000, m.count * 0.05)
    if (!moving && (replaced || (grown && now - m.builtAt > MAP_REBUILD_S))) {
      const stride = Math.max(1, Math.ceil(map.count / Math.max(1, mapBudget)))
      const n = Math.ceil(map.count / stride)
      const positions = new Float32Array(n * 3)
      const colors = new Float32Array(n * 3)
      for (let i = 0, j = 0; i < n; i++, j += stride) {
        positions.set(map.positions.subarray(j * 3, j * 3 + 3), i * 3)
        colors.set(map.colors.subarray(j * 3, j * 3 + 3), i * 3)
      }
      const old = mapPoints.geometry
      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3))
      geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3))
      mapPoints.geometry = geometry
      old.dispose()
      m.generation = map.generation
      m.count = map.count
      m.builtAt = now
    }
    mapPoints.visible = map.count > 0

    // Tell the server what to send. The stream only sends a real change, a
    // few times a second at most.
    stream?.setView({
      lod: chooseServerLod(detail, budget, governor.cap),
      budget,
      focus: [fwd.x, fwd.y, fwd.z],
      fine: chooseServerFine(detail, budget, governor.cap),
      live: head !== null,
    })
  })

  return (
    <group ref={rootRef} matrixAutoUpdate={false} visible={false}>
      <points ref={mapPointsRef} raycast={noRaycast} frustumCulled={false}>
        <bufferGeometry />
        <pointsMaterial
          size={MAP_POINT_SIZE}
          sizeAttenuation
          vertexColors
          transparent
          opacity={0.85}
        />
      </points>
      <group ref={sceneGroupRef} matrixAutoUpdate={false} />
      <group ref={robotRef} matrixAutoUpdate={false} visible={false}>
        <mesh position={[0, 0, 0.02]} raycast={noRaycast}>
          <ringGeometry args={[0.26, 0.3, 40]} />
          <meshBasicMaterial color="#eff483" side={THREE.DoubleSide} transparent opacity={0.8} />
        </mesh>
        <mesh position={[0.4, 0, 0.02]} rotation={[0, 0, -Math.PI / 2]} raycast={noRaycast}>
          <coneGeometry args={[0.06, 0.16, 16]} />
          <meshBasicMaterial color="#eff483" />
        </mesh>
      </group>
    </group>
  )
}
