/**
 * The fused RGB-D scene in the Teleop page's 3D view: one draw call for the
 * whole point budget, fed from a {@link SceneCloud} without going through
 * React. Each frame uploads only the point ranges that changed.
 *
 * Each point is drawn as a small disc lying on the surface fitted through
 * its cell and its neighbours (`lib/scene-points.ts`), so floors and walls
 * read as continuous surfaces. Fresh points (seen in the last few seconds)
 * are drawn in full color; older ones fade a little darker and greyer, so
 * the operator can tell what the cameras see now from what they saw a while
 * ago.
 *
 * While the scene shows, the whole view draws with depth shading
 * (`lib/depth-shading.ts`): edges and depth steps darken, so the operator
 * can judge what is in front of what without orbiting. **Scene age** hides
 * points older than its limit, in the shader, so switching it costs nothing.
 *
 * Mount it inside a group in the scene frame (the lidar map, or the base's
 * odometry frame). It also draws the depth cameras' view cones, the picked
 * point, and turns a click into a pick while `picking` is on.
 *
 * **Live view** draws every depth camera's newest frame as points in the
 * camera's own colors (`lib/cloud-points.ts`, from `lib/scene-clouds.ts`).
 * A camera's cloud hides once its newest frame is a second old.
 *
 * **Earlier views** draws the kept views (`lib/kept-views.ts`): what each
 * depth camera saw while it held still, as points in its colors, until a
 * newer view covers the same surface. **Scene age** hides the parts older
 * than its limit, like the voxels.
 *
 * The voxels fill in where no camera cloud covers: the voxel shader hides
 * what a live cloud shows or sees through and what a kept view shows. A
 * kept point hides the same way under a live cloud. Picking always uses the
 * voxels.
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
  Raycaster,
  Vector2,
  Vector3,
} from "three"
import type { URDFRobot } from "urdf-loader"
import { SCENE_AGE_LIMIT, type SceneAge, type SceneCloud } from "@/lib/scene-cloud"
import type { SceneStream } from "@/lib/scene-stream"
import {
  LiveCloudPoints,
  cloudHideUniforms,
  cloudViewUniforms,
  setCloudView,
  type CloudHideUniforms,
  type LiveHide,
  type CloudViewUniforms,
} from "@/lib/cloud-points"
import type { LiveClouds } from "@/lib/scene-clouds"
import { ScenePointsGpu } from "@/lib/scene-points"
import { KeptViews, viewHideUniforms, type ViewHideUniforms } from "@/lib/kept-views"
import type { CapturedViews } from "@/lib/scene-views"
import { DepthShading } from "@/lib/depth-shading"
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

/** The point cloud itself. */
function ScenePoints({
  cloud,
  age,
  hide,
  viewHide,
}: {
  cloud: SceneCloud
  age: SceneAge
  hide: CloudHideUniforms
  viewHide: ViewHideUniforms
}) {
  const gpu = useMemo(() => new ScenePointsGpu(cloud, hide, viewHide), [cloud, hide, viewHide])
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

  const maxPoint = useMaxPoint()

  useFrame((three) => {
    gpu.sync(cloud)
    gpu.setView(
      cloud.sessionNow(),
      cloud.voxel,
      (three.size.height * three.viewport.dpr) / 2,
      maxPoint
    )
  })

  return (
    <>
      <points
        geometry={gpu.geometry}
        material={gpu.material}
        frustumCulled={false}
        renderOrder={1}
      />
      {gpu.mesh && <primitive object={gpu.mesh} renderOrder={1} />}
    </>
  )
}

/**
 * Draws the whole view with depth shading. It takes over the canvas's
 * drawing while it is mounted (a positive `useFrame` priority).
 */
function DepthShade() {
  const shading = useMemo(() => new DepthShading(), [])
  useEffect(() => {
    invalidate()
    return () => {
      shading.dispose()
      invalidate()
    }
  }, [shading])
  useFrame((three) => shading.render(three.gl, three.scene, three.camera), 1)
  return null
}

/** The largest point the GPU draws (px). */
function useMaxPoint(): number {
  const gl = useThree((three) => three.gl)
  return useMemo(() => {
    const range = gl.getContext().getParameter(gl.getContext().ALIASED_POINT_SIZE_RANGE)
    return range?.[1] > 0 ? Number(range[1]) : 64
  }, [gl])
}

/** Keeps the camera clouds' shared view uniforms in step with the view. */
function CloudView({ view }: { view: CloudViewUniforms }) {
  const maxPoint = useMaxPoint()
  useFrame((three) => {
    setCloudView(view, three.camera, three.size.height * three.viewport.dpr, maxPoint)
  })
  return null
}

/**
 * The live view: each depth camera's newest frame as points, the wrist
 * cameras lined up with the head camera, and each surface drawn from the
 * nearest camera that sees it. The first
 * `MAX_LIVE_CLOUDS` cameras (by slot) also hide what they cover in the
 * voxels and the kept views.
 */
function LiveLayer({
  stream,
  clouds,
  view,
  hide,
}: {
  stream: SceneStream
  clouds: LiveClouds
  view: CloudViewUniforms
  hide: CloudHideUniforms
}) {
  const live = useMemo(() => new LiveCloudPoints(view, hide), [view, hide])
  useEffect(
    () => () => {
      live.dispose()
      invalidate()
    },
    [live]
  )
  useEffect(() => clouds.subscribe(() => invalidate()), [clouds])
  // Look again now and then, so a camera that stops sending hides.
  useEffect(() => {
    const timer = setInterval(() => {
      if (live.size) invalidate()
    }, 250)
    return () => clearInterval(timer)
  }, [live])
  useFrame(() => live.sync(clouds, performance.now(), stream.cameras))
  return <primitive object={live.group} />
}

/** Earlier views: what the depth cameras saw while they held still, as points. */
function KeptLayer({
  cloud,
  views,
  age,
  view,
  hide,
  cloudHide,
}: {
  cloud: SceneCloud
  views: CapturedViews
  age: SceneAge
  view: CloudViewUniforms
  hide: ViewHideUniforms
  cloudHide: CloudHideUniforms
}) {
  const kept = useMemo(
    () => new KeptViews(view, hide, { cloudHide, onReady: () => invalidate() }),
    [view, hide, cloudHide]
  )
  useEffect(() => () => kept.dispose(), [kept])
  useEffect(() => views.subscribe(() => invalidate()), [views])
  useFrame(() => {
    kept.sync(views)
    kept.setClock(cloud.sessionNow(), SCENE_AGE_LIMIT[age])
  })
  return <primitive object={kept.group} />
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
 * Why a click on the view picked nothing: no scene point under it
 * (`nothing`), no scene points yet (`empty`), or the robot in front of it.
 */
export type SceneMiss = "nothing" | "empty" | "robot"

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
  onMiss,
}: {
  cloud: SceneCloud
  stream: SceneStream
  robot: URDFRobot
  frame: React.RefObject<Group | null>
  onPending: (pick: Pick<ScenePick, "point" | "normal"> | null) => void
  onPick: (pick: ScenePick) => void
  onMiss?: (reason: SceneMiss) => void
}) {
  const { gl, camera } = useThree()
  const callbacks = useRef({ onPending, onPick, onMiss })
  useEffect(() => {
    callbacks.current = { onPending, onPick, onMiss }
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
        callbacks.current.onMiss?.(cloud.used ? "nothing" : "empty")
        return
      }
      // A click on the robot in front of the point is not a pick.
      const seen = new Vector3(...hit.point).applyMatrix4(group.matrixWorld)
      const body = raycaster.intersectObject(robot, true)[0]
      if (body && body.distance < raycaster.ray.origin.distanceTo(seen)) {
        callbacks.current.onMiss?.("robot")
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
  views,
}: {
  cloud: SceneCloud
  stream: SceneStream
  frame: React.RefObject<Group | null>
  live: boolean
  views: boolean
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
      clouds: live,
      views,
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
  views = false,
  picking,
  marker,
  onPick,
  onMiss,
  shared,
}: {
  cloud: SceneCloud
  stream: SceneStream
  /** The live robot, for the torso frame when the server can't answer a pick. */
  robot: URDFRobot
  age: SceneAge
  frusta: boolean
  /** Draw the live view: what each depth camera sees now. */
  live: boolean
  /** Draw the earlier views: what the depth cameras saw while they held still. */
  views?: boolean
  /** A click on the view picks a point on the scene. */
  picking: boolean
  /** The pick to show, once the page has it. */
  marker: ScenePick | null
  onPick: (pick: ScenePick) => void
  /** A click that picked nothing, and why. */
  onMiss?: (reason: SceneMiss) => void
  /** The live clouds' hiding, for layers outside the scene (the lidar map). */
  shared?: LiveHide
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
  // Shared by the voxels, the live clouds and the kept views: what a live
  // cloud covers hides in the other two.
  const own = useMemo(() => cloudHideUniforms(), [])
  const hide = shared?.uniforms ?? own
  useEffect(() => {
    const f = frame.current
    shared?.attach(f)
    // The fused scene hides the lidar map where it has points.
    const source = {
      points: () => [{ positions: cloud.positions, count: cloud.used }],
      frame: () => frame.current,
    }
    shared?.addSource("scene", source)
    return () => {
      shared?.detach(f)
      shared?.removeSource("scene", source)
    }
  }, [shared, cloud])
  // Shared by the voxels and the kept views: voxels hide under a kept view.
  const viewHide = useMemo(() => viewHideUniforms(), [])
  // The drawing scale every camera cloud shares.
  const cloudView = useMemo(() => cloudViewUniforms(), [])
  return (
    <group ref={frame}>
      <DepthShade />
      <ScenePoints cloud={cloud} age={age} hide={hide} viewHide={viewHide} />
      {(live || views) && <CloudView view={cloudView} />}
      {views && (
        <KeptLayer
          cloud={cloud}
          views={stream.views}
          age={age}
          view={cloudView}
          hide={viewHide}
          cloudHide={hide}
        />
      )}
      {live && <LiveLayer stream={stream} clouds={stream.clouds} view={cloudView} hide={hide} />}
      {frusta && <CameraFrusta stream={stream} />}
      {shown && <PickMarker pick={shown} />}
      <ViewReporter cloud={cloud} stream={stream} frame={frame} live={live} views={views} />
      {picking && (
        <ScenePicker
          cloud={cloud}
          stream={stream}
          robot={robot}
          frame={frame}
          onPending={setPending}
          onPick={onPick}
          onMiss={onMiss}
        />
      )}
    </group>
  )
}
