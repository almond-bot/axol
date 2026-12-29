/**
 * 3D view for the Teleop page: the robot's URDF at its live pose, a combined
 * move-and-turn gizmo on each arm's target gripper pose, and an orange ghost
 * of the arms: the planned move's solution with a dashed path from each
 * gripper, or, before a plan, the live IK preview of each target moved. Around it, the
 * lidar scan and map when the robot has a lidar, and the fused RGB-D scene
 * (see `scene-layer.tsx`) when the host builds one.
 *
 * **View from** puts the view at one of the robot's cameras instead (see
 * `CameraView`); orbiting, panning or zooming by hand goes back to the free
 * view.
 *
 * Every pose the page exchanges with the jog session is in Axol's torso frame
 * (the URDF's `root` link). The overlay group below follows that link, so
 * target, path and markers sit in the same frame IK uses wherever the lift
 * and base have put the torso.
 */
import {
  memo,
  type MutableRefObject,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react"
import { Canvas, invalidate, useFrame, useThree, type ThreeEvent } from "@react-three/fiber"
import { Line, OrbitControls, PivotControls } from "@react-three/drei"
import {
  Box3,
  Color,
  EdgesGeometry,
  Group,
  LineBasicMaterial,
  LineSegments,
  LoadingManager,
  MathUtils,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  Object3D,
  PerspectiveCamera,
  Plane,
  Quaternion,
  Sphere,
  Vector3,
  type BufferGeometry,
  type Material,
} from "three"
import URDFLoader, { type URDFRobot } from "urdf-loader"
import { Crosshair, Loader2, LocateFixed } from "lucide-react"
import { cn } from "@/lib/utils"
import {
  apiUrl,
  urdfUrl,
  type AxolModel,
  type GripperType,
  type JellyDesign,
  type WristCamera,
} from "@/lib/supervisor"
import {
  jointValuesFor,
  planArms,
  type JogArm,
  type JogPlan,
  type JogPose,
  type JogPreview,
  type JogState,
} from "@/lib/jog"
import { LidarMarker, LidarPoints } from "@/components/lidar/lidar-points"
import { MapGrid } from "@/components/lidar/map-grid"
import { MapPoints } from "@/components/lidar/map-points"
import { ObstacleCells } from "@/components/lidar/obstacle-cells"
import { floorAboveBase, type LidarCloud, type LidarMount, type LidarSettings } from "@/lib/lidar"
import { carryWithBase, planarPose, type PlanarPose } from "@/lib/follow-base"
import { poseMatrix, type LidarMap } from "@/lib/lidar-map"
import { NavLayer } from "@/components/nav/nav-layer"
import { type NavLayerInput } from "@/components/nav/use-nav-controller"
import type { SceneAge, SceneCloud } from "@/lib/scene-cloud"
import type { SceneStream } from "@/lib/scene-stream"
import { applyTorsoFix } from "@/lib/torso-fix"
import type { SceneFrame } from "@/lib/scene-protocol"
import { liveHide, type LiveHide } from "@/lib/cloud-points"
import { SceneLayer, type SceneMiss, type ScenePick } from "@/components/teleop/scene-layer"
import { opticalToThreeCamera, viewFov } from "@/lib/camera-view"

const PLAN_COLOR = "#ff9a3c"
const PATH_COLOR = "#eff483"
// How much of the live lidar scan hides the map under it (ms).
const LIVE_COVER_MS = 1500
const EDGE_COLOR = "#0d0f12"

/** What the orange ghost shows: each arm at a solution, and where its tip lands. */
export type Ghost = Partial<Record<JogArm, Pick<JogPreview, "joints" | "reached">>>

const ARMS = ["left", "right"] as const

/** The arms a ghost shows. */
function ghostArms(ghost: Ghost | null): JogArm[] {
  return ghost ? ARMS.filter((arm) => ghost[arm]) : []
}

interface LoadedRobot {
  /** Z-up URDF wrapped in a Y-up group. */
  scene: Group
  robot: URDFRobot
}

function loadRobot(
  model: AxolModel,
  gripper: GripperType,
  jelly: JellyDesign,
  camera: WristCamera,
  modelId: string
): Promise<URDFRobot> {
  return new Promise((resolve, reject) => {
    const manager = new LoadingManager()
    const loader = new URDFLoader(manager)
    loader.packages = { assembly: apiUrl("/api/urdf") }
    let robot: URDFRobot | null = null
    let failed = false
    manager.onError = (url) => {
      failed = true
      reject(new Error(`Couldn't load ${url} from the host.`))
    }
    // The manager reports the URDF loaded before the meshes are attached to
    // their links, so wait until every visual has its mesh.
    manager.onLoad = () => {
      const deadline = Date.now() + 15_000
      const check = () => {
        if (failed || !robot) return
        const visuals: Object3D[] = []
        robot.traverse((o) => {
          if ((o as { isURDFVisual?: boolean }).isURDFVisual) visuals.push(o as unknown as Object3D)
        })
        if (visuals.every((v) => v.children.length > 0)) resolve(robot)
        else if (Date.now() > deadline) reject(new Error("The robot model's meshes did not load."))
        else setTimeout(check, 50)
      }
      check()
    }
    loader.load(
      urdfUrl(model, gripper, jelly, camera, modelId),
      (value) => {
        robot = value
      },
      undefined,
      () => {
        failed = true
        reject(new Error("Couldn't load the robot model from the host."))
      }
    )
  })
}

function disposeMaterial(material: Material | Material[] | undefined) {
  if (Array.isArray(material)) material.forEach((m) => m.dispose())
  else material?.dispose()
}

/** Shaded solids with crease edges, like MoveIt's RViz robot display. */
function styleSolid(root: Group) {
  const meshes: Mesh[] = []
  root.traverse((object) => {
    if ((object as Mesh).isMesh) meshes.push(object as Mesh)
  })
  const edgeMaterial = new LineBasicMaterial({
    color: EDGE_COLOR,
    transparent: true,
    opacity: 0.55,
  })
  for (const mesh of meshes) {
    const source = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material
    const color = new Color((source as MeshStandardMaterial | undefined)?.color ?? "#a9b0b8")
    disposeMaterial(mesh.material)
    mesh.material = new MeshStandardMaterial({
      color,
      roughness: 0.55,
      metalness: 0.15,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    })
    mesh.castShadow = false
    const edges = new LineSegments(
      new EdgesGeometry(mesh.geometry as BufferGeometry, 28),
      edgeMaterial
    )
    edges.raycast = () => undefined
    mesh.add(edges)
  }
}

/** Translucent orange solids for the planned pose. */
function styleGhost(root: Group) {
  const material = new MeshBasicMaterial({
    color: PLAN_COLOR,
    transparent: true,
    opacity: 0.38,
    depthWrite: false,
  })
  root.traverse((object) => {
    const mesh = object as Mesh
    if (!mesh.isMesh) return
    disposeMaterial(mesh.material)
    mesh.material = material
    mesh.raycast = () => undefined
    mesh.renderOrder = 2
  })
}

function wrap(robot: URDFRobot): Group {
  const scene = new Group()
  // URDF is Z-up; three.js is Y-up.
  scene.rotation.x = -Math.PI / 2
  scene.add(robot as unknown as Parameters<Group["add"]>[0])
  return scene
}

/** Show only these arms' links of the planned-pose ghost; true if that changed anything. */
function showArmsOnly(robot: URDFRobot, arms: JogArm[]): boolean {
  let changed = false
  for (const [name, link] of Object.entries(robot.links)) {
    const visible = arms.some((arm) => name.startsWith(`${arm}_`))
    for (const child of link.children)
      if ((child as { isURDFVisual?: boolean }).isURDFVisual && child.visible !== visible) {
        child.visible = visible
        changed = true
      }
  }
  return changed
}

function applyJoints(robot: URDFRobot, values: Record<string, number>) {
  let changed = false
  for (const [name, value] of Object.entries(values))
    if (robot.joints[name]?.setJointValue(value)) changed = true
  if (!changed) return
  robot.updateMatrixWorld(true)
  // The canvas renders on demand, and only a pose that moved is a reason to
  // draw: state arrives at 20 Hz even when the robot is still, and every
  // needless frame delays the page's hold heartbeat.
  invalidate()
}

/** Where the base has driven to (Jelly's odometry), as the page reports it. */
interface BasePose {
  x: number
  y: number
  yaw: number
}

/** The joint values without the base's drive pose, and that pose if present. */
function splitBase(values: Record<string, number>): [Record<string, number>, BasePose | null] {
  const { base_x, base_y, base_yaw, ...joints } = values
  if (base_x === undefined || base_y === undefined || base_yaw === undefined) return [joints, null]
  return [joints, { x: base_x, y: base_y, yaw: base_yaw }]
}

// How the drawn base eases to each new drive pose (s), and how far (m) a pose
// has to jump to be drawn there at once.
const BASE_TAU = 0.06
const BASE_SNAP_M = 1.0

/**
 * Draws the base gliding between the page's 20 Hz drive poses, instead of
 * stepping, so the robot and the camera that follows it move smoothly.
 * Mounted first, so the overlays read the eased pose in the same frame.
 */
function BaseEase({
  robots,
  target,
  offset,
}: {
  robots: URDFRobot[]
  target: MutableRefObject<BasePose | null>
  /** A base move (m: forward, left) for every robot after the first: the
   * plan's ghost where a reach plan drives the base. */
  offset?: MutableRefObject<[number, number] | null>
}) {
  const offsetShown = useRef<[number, number] | null>(null)
  const shown = useRef<BasePose | null>(null)
  useFrame((three, delta) => {
    const t = target.current
    if (!t) return
    const s = shown.current
    const moved = offset?.current ?? null
    const offsetChanged =
      moved?.[0] !== offsetShown.current?.[0] || moved?.[1] !== offsetShown.current?.[1]
    offsetShown.current = moved
    let next: BasePose
    let settled = true
    if (!s || Math.hypot(t.x - s.x, t.y - s.y) > BASE_SNAP_M) {
      next = { ...t }
    } else {
      const a = 1 - Math.exp(-Math.min(delta, 0.1) / BASE_TAU)
      const turn = Math.atan2(Math.sin(t.yaw - s.yaw), Math.cos(t.yaw - s.yaw))
      next = { x: s.x + (t.x - s.x) * a, y: s.y + (t.y - s.y) * a, yaw: s.yaw + turn * a }
      settled = Math.hypot(t.x - next.x, t.y - next.y) < 1e-4 && Math.abs(turn) < 1e-4
      if (settled) next = { ...t }
    }
    shown.current = next
    robots.forEach((robot, i) => {
      let { x, y } = next
      if (i > 0 && moved) {
        const c = Math.cos(next.yaw)
        const sn = Math.sin(next.yaw)
        x += c * moved[0] - sn * moved[1]
        y += sn * moved[0] + c * moved[1]
      }
      let changed = false
      if (robot.joints.base_x?.setJointValue(x)) changed = true
      if (robot.joints.base_y?.setJointValue(y)) changed = true
      if (robot.joints.base_yaw?.setJointValue(next.yaw)) changed = true
      if (changed) robot.updateMatrixWorld(true)
    })
    if (!settled || offsetChanged) three.invalidate()
  })
  return null
}

/**
 * Draws each robot's lift column, torso and arms where the scene's floor fit
 * puts them (see `lib/torso-fix.ts`), so the arms line up with the scene they
 * reach into. Mounted after `BaseEase` and before the overlays, which read
 * the torso's pose in the same frame.
 */
function TorsoFix({ robots, stream }: { robots: URDFRobot[]; stream: SceneStream }) {
  const { status } = useSyncExternalStore(stream.subscribe, stream.getSnapshot)
  const fix = status?.floor?.fix ?? null
  const latest = useRef(fix)
  useEffect(() => {
    latest.current = fix
    invalidate()
  }, [fix])
  // Checked every frame, so a robot that is swapped in takes it at once.
  useFrame(() => {
    for (const robot of robots) {
      if (applyTorsoFix(robot, latest.current)) robot.updateMatrixWorld(true)
    }
  })
  useEffect(
    () => () => {
      for (const robot of robots) {
        if (applyTorsoFix(robot, null)) robot.updateMatrixWorld(true)
      }
      invalidate()
    },
    [robots]
  )
  return null
}

/** Frame the whole robot: fit its bounding sphere in the vertical field of view. */
function framing(scene: Group, fov: number) {
  scene.updateMatrixWorld(true)
  const box = new Box3().setFromObject(scene)
  const sphere = box.getBoundingSphere(new Sphere())
  const distance = (sphere.radius / Math.sin(((fov / 2) * Math.PI) / 180)) * 1.08
  const direction = new Vector3(1.0, 0.5, 0.9).normalize()
  return {
    target: sphere.center.clone(),
    camera: sphere.center.clone().addScaledVector(direction, distance),
    radius: sphere.radius,
    floor: box.min.y,
  }
}

const UP = new Vector3(0, 1, 0)

/** The centre of the robot's bounding sphere, as it stands now. */
function robotCentre(scene: Group, out: Vector3) {
  scene.updateMatrixWorld(true)
  return out.copy(new Box3().setFromObject(scene).getBoundingSphere(new Sphere()).center)
}

function poseFrom(matrix: Matrix4): JogPose {
  const p = new Vector3()
  const q = new Quaternion()
  matrix.decompose(p, q, new Vector3())
  return { position: [p.x, p.y, p.z], quaternion: [q.x, q.y, q.z, q.w] }
}

/** Group that tracks the URDF's torso link every frame. */
function TorsoFrame({ robot, children }: { robot: URDFRobot; children: React.ReactNode }) {
  const group = useRef<Group>(null)
  useFrame(() => {
    const root = robot.links.root
    const g = group.current
    if (!root || !g) return
    g.matrix.copy(root.matrixWorld)
    g.matrixWorldNeedsUpdate = true
  })
  return (
    <group ref={group} matrixAutoUpdate={false}>
      {children}
    </group>
  )
}

/** What the view needs to draw the live lidar scan, and the map if shown. */
export interface JogLidar {
  cloud: LidarCloud
  settings: LidarSettings
  mount: LidarMount | null
  map: LidarMap | null
  /** Waypoint pins, paths and the map tools, on a saved map (`useNavController`). */
  nav?: NavLayerInput | null
  /** Draw the map's points (false keeps only its pose, for the scene). */
  showMap?: boolean
  /** Draw the live scan. */
  showScan?: boolean
}

/** What the view needs to draw the fused RGB-D scene. */
export interface TeleopScene {
  cloud: SceneCloud
  stream: SceneStream
  /** The frame the scene is in: the lidar map, or the base's odometry frame. */
  frame: SceneFrame
  age: SceneAge
  /** Draw the depth cameras' view cones. */
  frusta: boolean
  /** Draw the live view: what each depth camera sees now. */
  live: boolean
  /** Draw the earlier views: what the depth cameras saw while they held still. */
  views?: boolean
  /** A click on the view picks a point on the scene. */
  picking: boolean
  marker: ScenePick | null
  onPick: (pick: ScenePick) => void
  /** A click that picked nothing, and why. */
  onMiss?: (reason: SceneMiss) => void
}

// How the map eases to each new pose (s), and how far off (m, or 1 - |q·q|
// for about 20°) a pose has to be to jump there instead (relocalized).
const MAP_TAU = 0.25
const MAP_SNAP_M = 0.5
const MAP_SNAP_DOT = 0.015

/**
 * The lidar map, fixed in the scene while the robot drives across it. Each
 * new pose on the map re-aims it from where the base is drawn, and it eases
 * there, so the base's own moves and the lidar's pose updates (each at their
 * own rate) don't shake it. Points above the lidar's **Hide above** height
 * are clipped, like the live scan.
 */
function MapLayer({
  map,
  base,
  floor = null,
  hideAbove,
  nav = null,
  showPoints = true,
  hide,
  children,
}: {
  map: LidarMap
  base: Object3D
  /** The floor link, when the base link's origin isn't on the floor. */
  floor?: Object3D | null
  hideAbove: number
  nav?: NavLayerInput | null
  /** Draw the map's points, grid and obstacles. */
  showPoints?: boolean
  /** Map points a live camera cloud covers are hidden. */
  hide?: LiveHide
  /** More to draw in the map frame (the scene). */
  children?: React.ReactNode
}) {
  const group = useRef<Group>(null)
  const clip = useMemo(() => [new Plane()], [])
  const state = useRef({
    last: null as LidarMap["pose"],
    pose: new Matrix4(),
    target: new Matrix4(),
    frame: new Matrix4(),
    lift: new Matrix4(),
    tPos: new Vector3(),
    tQuat: new Quaternion(),
    scale: new Vector3(),
    pos: new Vector3(),
    quat: new Quaternion(),
    one: new Vector3(1, 1, 1),
    up: new Vector3(),
    point: new Vector3(),
    started: false,
  })
  useFrame((three, delta) => {
    const g = group.current
    const s = state.current
    if (!g) return
    const pose = map.pose
    g.visible = Boolean(pose)
    if (!pose) {
      s.started = false
      s.last = null
      return
    }
    base.updateWorldMatrix(true, false)
    // The map's base frame has its origin on the floor.
    const up = floor ? floorAboveBase(base.matrixWorld.elements, floor.matrixWorld.elements) : 0
    s.frame.copy(base.matrixWorld).multiply(s.lift.makeTranslation(0, 0, up))
    if (pose !== s.last) {
      s.last = pose
      // The map in the scene: T_world_base · T_base_map (the pose's inverse).
      poseMatrix(pose.m, s.pose).invert()
      s.target.copy(s.frame).multiply(s.pose)
      s.target.decompose(s.tPos, s.tQuat, s.scale)
      const far =
        s.pos.distanceToSquared(s.tPos) > MAP_SNAP_M ** 2 ||
        1 - Math.abs(s.quat.dot(s.tQuat)) > MAP_SNAP_DOT
      if (!s.started || far) {
        s.pos.copy(s.tPos)
        s.quat.copy(s.tQuat)
        s.started = true
      }
    }
    const a = 1 - Math.exp(-Math.min(delta, 0.1) / MAP_TAU)
    s.pos.lerp(s.tPos, a)
    s.quat.slerp(s.tQuat, a)
    // The view draws on demand: keep drawing until the map settles.
    if (s.pos.distanceToSquared(s.tPos) > 1e-8 || 1 - Math.abs(s.quat.dot(s.tQuat)) > 1e-9)
      three.invalidate()
    g.matrix.compose(s.pos, s.quat, s.one)
    g.matrixWorldNeedsUpdate = true
    // Keep the map below Hide above, measured from the base's floor.
    s.up.setFromMatrixColumn(s.frame, 2).normalize()
    s.point.setFromMatrixPosition(s.frame).addScaledVector(s.up, hideAbove)
    clip[0].setFromNormalAndCoplanarPoint(s.up.negate(), s.point)
  })
  return (
    <group ref={group} matrixAutoUpdate={false} visible={false}>
      {showPoints && (
        <>
          <MapGrid map={map} />
          <MapPoints map={map} clip={clip} hide={hide} />
          <ObstacleCells map={map} />
        </>
      )}
      {nav && <NavLayer map={map} input={nav} />}
      {children}
    </group>
  )
}

/**
 * The lidar scan, in the frame of the base it is mounted on (Jelly, or the
 * Ox Cart), so it moves and turns with the base. Hidden on a model without one.
 */
function LidarLayer({
  robot,
  lidar,
  mapChildren,
  hide,
}: {
  robot: URDFRobot
  lidar: JogLidar
  /** More to draw in the map frame. */
  mapChildren?: React.ReactNode
  /** Map points a live camera cloud covers are hidden. */
  hide?: LiveHide
}) {
  const group = useRef<Group>(null)
  // Where the lidar sees from (its mount, in the scan's frame).
  const origin = useRef<Group>(null)
  const base = robot.links.jelly ?? robot.links.cart
  const floor = robot.links.floor
  const lift = useMemo(() => new Matrix4(), [])
  // The live scan hides the map where it has points (the last 1.5 s of it)
  // and where it sees past the map, while it is shown; the cover centres on
  // the robot's floor.
  const scanShown = lidar.showScan !== false
  useEffect(() => {
    if (!hide) return
    const source = {
      points: () => lidar.cloud.recent(LIVE_COVER_MS),
      frame: () => group.current,
      origin: () => origin.current,
    }
    hide.setCentre(group.current)
    if (scanShown) hide.addSource("lidar", source)
    return () => {
      hide.removeSource("lidar", source)
      hide.setCentre(null)
    }
  }, [hide, lidar.cloud, scanShown])
  useFrame(() => {
    const g = group.current
    if (!base || !g) return
    // Scans have their origin on the floor, which need not be the base link's.
    const up = floor ? floorAboveBase(base.matrixWorld.elements, floor.matrixWorld.elements) : 0
    g.matrix.copy(base.matrixWorld).multiply(lift.makeTranslation(0, 0, up))
    g.matrixWorldNeedsUpdate = true
  })
  if (!base) return null
  return (
    <>
      {lidar.map && (
        <MapLayer
          map={lidar.map}
          base={base}
          floor={floor}
          hideAbove={lidar.settings.hideAbove}
          nav={lidar.nav}
          showPoints={lidar.showMap !== false}
          hide={hide}
        >
          {mapChildren}
        </MapLayer>
      )}
      <group ref={group} matrixAutoUpdate={false} visible={lidar.showScan !== false}>
        <LidarPoints cloud={lidar.cloud} settings={lidar.settings} hide={hide} />
        {lidar.mount && <LidarMarker mount={lidar.mount} />}
        {lidar.mount && (
          <group
            ref={origin}
            position={[lidar.mount.x, lidar.mount.y, lidar.mount.z]}
            rotation={[
              MathUtils.degToRad(lidar.mount.roll),
              MathUtils.degToRad(lidar.mount.pitch),
              MathUtils.degToRad(lidar.mount.yaw),
              "ZYX",
            ]}
          />
        )}
      </group>
    </>
  )
}

function Triad({ size = 0.06, opacity = 1 }: { size?: number; opacity?: number }) {
  // Stable points, so a re-render doesn't rebuild the lines or force a frame.
  const axes = useMemo(
    (): [Vector3[], string][] => [
      [[new Vector3(), new Vector3(size, 0, 0)], "#ef4444"],
      [[new Vector3(), new Vector3(0, size, 0)], "#22c55e"],
      [[new Vector3(), new Vector3(0, 0, size)], "#3b82f6"],
    ],
    [size]
  )
  return (
    <>
      {axes.map(([points, color]) => (
        <Line
          key={color}
          points={points}
          color={color}
          lineWidth={2.5}
          transparent
          opacity={opacity}
          depthTest={false}
          renderOrder={5}
        />
      ))}
    </>
  )
}

/**
 * The combined move-and-turn gizmo. Memoised: drei's handles pass fresh
 * inline props on every render, and R3F draws a frame for each, so it must
 * not re-render with the overlay's 20 Hz state.
 */
/**
 * Which gizmo handles the 3D view shows besides the free-move ball: none,
 * the arrows and plane squares that slide the target along the gripper's
 * axes, or the rings that turn it.
 */
export type GizmoHandles = "ball" | "arrows" | "rings"

const TargetGizmo = memo(function TargetGizmo({
  matrix,
  handlers,
  handles,
}: {
  matrix: Matrix4
  handlers: TargetHandlers
  handles: Exclude<GizmoHandles, "ball">
}) {
  return (
    <PivotControls
      matrix={matrix}
      autoTransform={false}
      disableScaling
      disableAxes={handles !== "arrows"}
      disableSliders={handles !== "arrows"}
      disableRotations={handles !== "rings"}
      depthTest={false}
      fixed
      scale={120}
      lineWidth={5}
      onDragStart={handlers.dragStart}
      onDrag={handlers.drag}
      onDragEnd={handlers.dragEnd}
    />
  )
})

// The free-move handle's radius on screen (px), and how far one wheel step
// (deltaY 100, one notch on most mice) pushes it along the view, as a
// fraction of its distance from the camera.
const FREE_HANDLE_PX = 11
const FREE_WHEEL_STEP = 0.06
const FREE_HANDLE_COLOR = "#eff483"
const FREE_HANDLE_HOVER = "#ffffff"

/**
 * The ball at the centre of the gizmo: dragging it moves the target freely
 * in 3D from where the operator looks. The target slides in the plane facing
 * the view, through where it was grabbed, so it follows the pointer on
 * screen; scrolling during the drag pushes it away or pulls it closer along
 * the view. Orbiting between drags reaches every direction. The turn is kept.
 * Drawn at a constant size on screen, over everything else.
 */
const FreeMoveHandle = memo(function FreeMoveHandle({
  matrix,
  handlers,
}: {
  matrix: Matrix4
  handlers: TargetHandlers
}) {
  const mesh = useRef<Mesh>(null)
  const material = useRef<MeshBasicMaterial>(null)
  const get = useThree((three) => three.get)
  const drag = useRef({
    plane: new Plane(),
    normal: new Vector3(),
    offset: new Vector3(),
    hit: new Vector3(),
    world: new Vector3(),
    local: new Vector3(),
    pos: new Vector3(),
    turn: new Quaternion(),
    scale: new Vector3(),
    unit: new Vector3(1, 1, 1),
    parentInv: new Matrix4(),
    out: new Matrix4(),
    pointer: null as number | null,
  })
  const orbit = (enabled: boolean) => {
    const controls = get().controls as unknown as { enabled?: boolean } | null
    if (controls) controls.enabled = enabled
  }

  // Follow the target, at a constant size on screen.
  useFrame((three) => {
    const m = mesh.current
    if (!m) return
    const s = drag.current
    matrix.decompose(s.pos, s.turn, s.scale)
    m.position.copy(s.pos)
    m.updateWorldMatrix(true, false)
    m.getWorldPosition(s.world)
    const cam = three.camera
    const perPx =
      cam instanceof PerspectiveCamera
        ? (2 * cam.position.distanceTo(s.world) * Math.tan((cam.fov * Math.PI) / 360)) /
          Math.max(1, three.size.height)
        : 1 / Math.max(1, three.size.height)
    m.scale.setScalar(FREE_HANDLE_PX * perPx)
  })

  // Move the target so the handle's centre sits at ``world``.
  const moveTo = (world: Vector3) => {
    const m = mesh.current
    if (!m?.parent) return
    const s = drag.current
    m.parent.updateWorldMatrix(true, false)
    s.parentInv.copy(m.parent.matrixWorld).invert()
    s.local.copy(world).applyMatrix4(s.parentInv)
    matrix.decompose(s.pos, s.turn, s.scale)
    s.out.compose(s.local, s.turn, s.unit)
    handlers.drag(s.out)
    invalidate()
  }

  const setHover = (on: boolean) => {
    if (!material.current) return
    const lit = on || drag.current.pointer !== null
    material.current.color.set(lit ? FREE_HANDLE_HOVER : FREE_HANDLE_COLOR)
    invalidate()
  }

  const end = (event: ThreeEvent<PointerEvent>) => {
    const s = drag.current
    if (s.pointer !== event.pointerId) return
    event.stopPropagation()
    ;(event.target as Element | null)?.releasePointerCapture?.(event.pointerId)
    s.pointer = null
    orbit(true)
    setHover(false)
    handlers.dragEnd()
  }

  return (
    <mesh
      ref={mesh}
      renderOrder={7}
      onPointerOver={(event) => {
        event.stopPropagation()
        setHover(true)
      }}
      onPointerOut={() => setHover(false)}
      onPointerDown={(event) => {
        const m = mesh.current
        if (event.button !== 0 || !m) return
        event.stopPropagation()
        ;(event.target as Element | null)?.setPointerCapture?.(event.pointerId)
        const s = drag.current
        s.pointer = event.pointerId
        orbit(false)
        m.getWorldPosition(s.world)
        get().camera.getWorldDirection(s.normal)
        s.plane.setFromNormalAndCoplanarPoint(s.normal, s.world)
        if (event.ray.intersectPlane(s.plane, s.hit)) s.offset.subVectors(s.world, s.hit)
        else s.offset.set(0, 0, 0)
        setHover(true)
        handlers.dragStart()
      }}
      onPointerMove={(event) => {
        const s = drag.current
        if (s.pointer !== event.pointerId) return
        event.stopPropagation()
        if (!event.ray.intersectPlane(s.plane, s.hit)) return
        moveTo(s.world.copy(s.hit).add(s.offset))
      }}
      onPointerUp={end}
      onPointerCancel={end}
      onWheel={(event) => {
        const s = drag.current
        const m = mesh.current
        if (s.pointer === null || !m) return
        event.stopPropagation()
        m.getWorldPosition(s.world)
        const distance = get().camera.position.distanceTo(s.world)
        // Positive deltaY (scrolling down) pulls the target closer, as a
        // zoom out would; never past the camera's near side.
        const step = -(event.deltaY / 100) * FREE_WHEEL_STEP * distance
        const travel = Math.max(step, 0.05 - distance)
        s.world.addScaledVector(s.normal, travel)
        s.plane.setFromNormalAndCoplanarPoint(s.normal, s.world)
        moveTo(s.world)
      }}
    >
      <sphereGeometry args={[1, 20, 14]} />
      <meshBasicMaterial
        ref={material}
        color={FREE_HANDLE_COLOR}
        transparent
        opacity={0.95}
        depthTest={false}
      />
    </mesh>
  )
})

/**
 * One arm's target: the gizmo and the free-move ball on it. Follows the
 * target prop unless the operator is dragging it.
 */
function ArmTarget({
  arm,
  target,
  handles,
  callbacks,
}: {
  arm: JogArm
  target: JogPose
  handles: GizmoHandles
  callbacks: MutableRefObject<OverlayCallbacks>
}) {
  const [matrix] = useState(() => new Matrix4())
  const dragging = useRef(false)
  useEffect(() => {
    if (dragging.current) return
    const next = new Matrix4().compose(
      new Vector3(...target.position),
      new Quaternion(...target.quaternion),
      new Vector3(1, 1, 1)
    )
    // The page hands over a fresh target with every state message.
    if (next.equals(matrix)) return
    matrix.copy(next)
    invalidate()
  }, [target, matrix])
  const handlers = useMemo<TargetHandlers>(
    () => ({
      dragStart: () => {
        dragging.current = true
        callbacks.current.onDragging(true)
      },
      drag: (local: Matrix4) => {
        matrix.copy(local)
        callbacks.current.onTargetChange(arm, poseFrom(matrix))
      },
      dragEnd: () => {
        dragging.current = false
        callbacks.current.onDragging(false)
        callbacks.current.onTargetChange(arm, poseFrom(matrix))
      },
    }),
    [arm, matrix, callbacks]
  )
  return (
    <>
      {handles !== "ball" && <TargetGizmo matrix={matrix} handlers={handlers} handles={handles} />}
      <FreeMoveHandle matrix={matrix} handlers={handlers} />
    </>
  )
}

interface TargetHandlers {
  dragStart: () => void
  drag: (local: Matrix4) => void
  dragEnd: () => void
}

interface OverlayCallbacks {
  onTargetChange: (arm: JogArm, pose: JogPose) => void
  onSelectArm: (arm: JogArm) => void
  onDragging: (dragging: boolean) => void
}

/** A ghost arm's tip: where the solution puts it, with its axes. */
function GhostTip({ reached }: { reached: JogPose }) {
  const turn = useMemo(() => new Quaternion(...reached.quaternion), [reached])
  return (
    <group position={reached.position} quaternion={turn}>
      <Triad size={0.045} opacity={0.9} />
      <mesh renderOrder={6}>
        <sphereGeometry args={[0.012, 16, 12]} />
        <meshBasicMaterial color={PLAN_COLOR} depthTest={false} />
      </mesh>
    </group>
  )
}

function Overlay({
  robot,
  tips,
  plan,
  ghost,
  activeArm,
  targets,
  handles,
  onTargetChange,
  onSelectArm,
  onDragging,
}: {
  robot: URDFRobot
  tips: JogState["tips"]
  plan: JogPlan | null
  ghost: Ghost | null
  activeArm: JogArm
  targets: Partial<Record<JogArm, JogPose | null>>
  handles: GizmoHandles
  onTargetChange: (arm: JogArm, pose: JogPose) => void
  onSelectArm: (arm: JogArm) => void
  onDragging: (dragging: boolean) => void
}) {
  // The canvas draws on demand, and R3F counts a new handler or object prop
  // as a change worth a frame. State arrives at 20 Hz, so everything handed
  // to the scene below stays stable across renders: handlers reach the
  // latest callbacks through a ref.
  const callbacks = useRef<OverlayCallbacks>({ onTargetChange, onSelectArm, onDragging })
  useLayoutEffect(() => {
    callbacks.current = { onTargetChange, onSelectArm, onDragging }
  })
  const select = useMemo(
    () => ({
      left: (event: ThreeEvent<PointerEvent>) => {
        event.stopPropagation()
        callbacks.current.onSelectArm("left")
      },
      right: (event: ThreeEvent<PointerEvent>) => {
        event.stopPropagation()
        callbacks.current.onSelectArm("right")
      },
    }),
    []
  )
  const paths = useMemo(() => {
    const arms = plan ? planArms(plan) : {}
    return ARMS.flatMap((arm) => {
      const points = arms[arm]?.path.map((p) => new Vector3(...p)) ?? []
      return points.length > 1 ? [{ arm, points }] : []
    })
  }, [plan])
  // A reach plan's path and ghost are from where the lift and base end.
  const reach = plan && ghost && plan.reach ? plan.reach : null
  const reachShift: [number, number, number] = reach
    ? [reach.base[0], reach.base[1], reach.rise]
    : [0, 0, 0]
  return (
    <>
      <TorsoFrame robot={robot}>
        {/* One gizmo per arm moves and turns its target: the centre ball
          moves it freely from where the operator looks; the arrows and planes
          (sliding it along the gripper's own axes) or the rings (turning it)
          show only when the side panel asks for them. Dragging a handle
          pauses the orbit controls. */}
        {ARMS.map((arm) => {
          const target = targets[arm]
          return target ? (
            <ArmTarget
              key={arm}
              arm={arm}
              target={target}
              handles={handles}
              callbacks={callbacks}
            />
          ) : null
        })}
        {tips &&
          ARMS.map((arm) => (
            <mesh
              key={arm}
              position={tips[arm].position}
              // Only the other arm's marker is clickable (it picks the arm
              // the jog buttons move), so the active one never sits over the
              // gizmo's inner handles.
              onPointerDown={arm === activeArm ? undefined : select[arm]}
              renderOrder={4}
            >
              <sphereGeometry args={[arm === activeArm ? 0.022 : 0.03, 20, 14]} />
              <meshBasicMaterial
                color={arm === activeArm ? "#eff483" : "#9ca3af"}
                transparent
                opacity={arm === activeArm ? 0.9 : 0.55}
                depthTest={false}
              />
            </mesh>
          ))}
        <group position={reachShift}>
          {paths.map(({ arm, points }) => (
            <Line
              key={arm}
              points={points}
              color={PATH_COLOR}
              lineWidth={3}
              dashed
              dashSize={0.02}
              gapSize={0.012}
              depthTest={false}
              renderOrder={6}
            />
          ))}
          {ghostArms(ghost).map((arm) => (
            <GhostTip key={arm} reached={ghost![arm]!.reached} />
          ))}
        </group>
      </TorsoFrame>
    </>
  )
}

// How far (m) the view's centre may move off the robot before it counts as
// the operator panning away, which stops the follow.
const PAN_SLOP = 0.01

/** Finish any orbit or pan the controls are still easing out of, at once. */
function settleControls(controls: { enableDamping?: boolean; update?: () => boolean }) {
  if (!controls.update) return
  const damping = controls.enableDamping
  controls.enableDamping = false
  controls.update()
  controls.enableDamping = damping
}

/**
 * Keep the camera on the robot as the base drives, like a chase camera: it
 * moves and turns with the base, so the robot stays at the angle the operator
 * picked. Orbit and zoom keep the follow and set a new angle; panning the
 * view off the robot stops it. Bumping ``snap`` brings the view back to the
 * robot, at the current angle and distance, and follows again.
 */
function FollowBase({
  live,
  placed,
  start,
  following,
  onStop,
  snap,
}: {
  live: LoadedRobot
  /** The model that last showed the robot's reported pose. */
  placed: MutableRefObject<LoadedRobot | null>
  /** The first view: camera offset from the robot's centre, at the base heading ``yaw``. */
  start: { offset: Vector3; yaw: number }
  following: boolean
  onStop: () => void
  snap: MutableRefObject<number>
}) {
  const robot = live.robot
  const s = useRef({
    // The model the first view was framed on.
    framed: null as LoadedRobot | null,
    last: null as PlanarPose | null,
    now: { x: 0, z: 0, yaw: 0 } as PlanarPose,
    // Where the follow last left the view's centre.
    expected: null as Vector3 | null,
    snapped: snap.current,
    centre: new Vector3(),
    rel: new Vector3(),
  })
  useFrame((three) => {
    const base = robot.links.jelly ?? robot.links.cart ?? robot.links.root
    const controls = three.controls as unknown as {
      target?: Vector3
      enableDamping?: boolean
      update?: () => boolean
    } | null
    const target = controls?.target
    if (!base) return
    const st = s.current
    base.updateWorldMatrix(true, false)
    const prev = st.last
    const now = planarPose(base.matrixWorld, st.now)
    // Track the base even before the controls exist, so no move is missed.
    st.last = { ...now }
    if (!controls || !target) {
      // The orbit controls register after the first frame: try again.
      three.invalidate()
      return
    }
    if (st.framed !== live && placed.current === live) {
      // The first view, once the robot shows where it really is: the
      // framed angle, turned with the base, around the robot's centre.
      st.framed = live
      st.snapped = snap.current
      settleControls(controls)
      target.copy(robotCentre(live.scene, st.centre))
      st.rel.copy(start.offset).applyAxisAngle(UP, now.yaw - start.yaw)
      three.camera.position.copy(target).add(st.rel)
      three.camera.lookAt(target)
      st.expected = target.clone()
      three.invalidate()
      return
    }
    if (snap.current !== st.snapped) {
      st.snapped = snap.current
      // Drop what is left of the last pan first, or it drags the view off
      // the robot again (and reads as a new pan).
      settleControls(controls)
      robotCentre(live.scene, st.centre)
      three.camera.position.add(st.rel.copy(st.centre).sub(target))
      target.copy(st.centre)
      three.camera.lookAt(target)
      st.expected = target.clone()
      three.invalidate()
      return
    }
    if (!following) {
      st.expected = null
      return
    }
    if (st.expected && target.distanceTo(st.expected) > PAN_SLOP) {
      st.expected = null
      onStop()
      return
    }
    if (prev && (prev.x !== now.x || prev.z !== now.z || prev.yaw !== now.yaw)) {
      carryWithBase(three.camera.position, prev, now)
      carryWithBase(target, prev, now)
      // OrbitControls aims the camera in its own update, which ran before
      // this: aim it now, so the frame drawn next isn't a step behind.
      three.camera.lookAt(target)
      three.invalidate()
    }
    st.expected = target.clone()
  })
  return null
}

// How far (m) the camera may pull back while the lidar map is shown, and
// how far it then draws, so a whole floor fits on screen.
const MAP_MAX_DISTANCE = 60
const MAP_FAR = 250

/**
 * Orbit controls around the robot. Zooming out stops a few robot sizes away,
 * or much farther while the lidar map is shown.
 */
function CameraRig({ target, radius, wide }: { target: Vector3; radius: number; wide: boolean }) {
  const get = useThree((three) => three.get)
  useEffect(() => {
    const camera = get().camera
    if (!(camera instanceof PerspectiveCamera)) return
    camera.far = wide ? Math.max(radius * 60, MAP_FAR) : radius * 60
    camera.updateProjectionMatrix()
    invalidate()
  }, [get, radius, wide])
  return (
    <OrbitControls
      makeDefault
      target={target}
      enableDamping
      dampingFactor={0.12}
      minDistance={radius * 0.2}
      maxDistance={wide ? Math.max(radius * 8, MAP_MAX_DISTANCE) : radius * 8}
    />
  )
}

const FOV = 38

/** Everything the scene shows or reports that changes while it runs. */
interface SceneInput {
  state: JogState | null
  plan: JogPlan | null
  preview: Ghost | null
  activeArm: JogArm
  targets: Partial<Record<JogArm, JogPose | null>>
  handles: GizmoHandles
  onTargetChange: (arm: JogArm, pose: JogPose) => void
  onSelectArm: (arm: JogArm) => void
  onDragging: (dragging: boolean) => void
  armControls: boolean
  /** The fused RGB-D scene, or null for none. */
  scene: TeleopScene | null
  /** The gripper the camera follows (the headset is driving it), or null. */
  followArm: JogArm | null
  /** The robot camera the view looks from, or null for the free view. */
  viewCamera: ViewCamera | null
  /** The operator moved the view by hand: back to the free view. */
  onViewFree: () => void
}

/** A robot camera to look from: its optical link, and its field of view. */
export interface ViewCamera {
  /** The URDF link at the camera's lens (ROS optical convention). */
  link: string
  /** Horizontal and vertical field of view (degrees), read every frame. */
  fov: () => [number, number]
}

/**
 * Hands the scene its input without re-rendering the canvas. R3F's Canvas
 * draws a frame every time it re-renders, so the page's 20 Hz state must not
 * reach it as props; the scene inside subscribes here instead and draws only
 * when something it shows has moved.
 */
function createSceneStore(initial: SceneInput) {
  let value = initial
  const listeners = new Set<() => void>()
  return {
    get: () => value,
    set(next: SceneInput) {
      value = next
      for (const listener of listeners) listener()
    },
    subscribe(listener: () => void) {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
  }
}
type SceneStore = ReturnType<typeof createSceneStore>

/**
 * A group in the base's odometry frame: where Jelly's base frame was when
 * its odometry started (the base joints at zero), or the base itself on a
 * robot that doesn't drive. The scene is in this frame when there is no
 * lidar map to put it on.
 */
function OdometryFrame({ robot, children }: { robot: URDFRobot; children: React.ReactNode }) {
  const group = useRef<Group>(null)
  const s = useMemo(() => ({ origin: new Matrix4(), one: new Vector3(1, 1, 1) }), [])
  useFrame(() => {
    const g = group.current
    if (!g) return
    const joint = robot.joints.base_x as
      | (Object3D & { origPosition?: Vector3 | null; origQuaternion?: Quaternion | null })
      | undefined
    const parent = joint?.parent
    if (joint && parent) {
      parent.updateWorldMatrix(true, false)
      s.origin.compose(
        joint.origPosition ?? joint.position,
        joint.origQuaternion ?? joint.quaternion,
        s.one
      )
      g.matrix.multiplyMatrices(parent.matrixWorld, s.origin)
    } else {
      const base = robot.links.cart ?? robot.links.root
      if (!base) return
      base.updateWorldMatrix(true, false)
      g.matrix.copy(base.matrixWorld)
    }
    g.matrixWorldNeedsUpdate = true
  })
  return (
    <group ref={group} matrixAutoUpdate={false}>
      {children}
    </group>
  )
}

/** The fused scene, when it is in `frame`. Reads the page's input from the store. */
function SceneOverlay({
  store,
  robot,
  frame,
  shared,
}: {
  store: SceneStore
  robot: URDFRobot
  frame: SceneFrame
  shared: LiveHide
}) {
  const { scene } = useSyncExternalStore(store.subscribe, store.get)
  if (!scene || scene.frame !== frame) return null
  return (
    <SceneLayer
      cloud={scene.cloud}
      stream={scene.stream}
      robot={robot}
      age={scene.age}
      frusta={scene.frusta}
      live={scene.live}
      views={scene.views}
      picking={scene.picking}
      marker={scene.marker}
      onPick={scene.onPick}
      onMiss={scene.onMiss}
      shared={shared}
    />
  )
}

// Near plane while looking from a camera (m): clear of the camera's own housing.
const CAMERA_NEAR = 0.03
// Pointer travel (px) that turns a press on the view into an orbit or pan.
const ORBIT_SLOP = 5

/**
 * Looks from a robot camera: every frame the view camera sits at the
 * camera's optical link, with its field of view, as the arms, lift and base
 * move. Orbiting, panning or zooming by hand (not a click, and not a gizmo
 * drag) hands the view back to the free orbit as the operator left it.
 */
function CameraView({ robot, store }: { robot: URDFRobot; store: SceneStore }) {
  const { viewCamera } = useSyncExternalStore(store.subscribe, store.get)
  const get = useThree((three) => three.get)
  const controls = useThree((three) => three.controls) as unknown as {
    target?: Vector3
    enabled?: boolean
  } | null
  const gl = useThree((three) => three.gl)
  const s = useMemo(() => ({ pos: new Vector3(), quat: new Quaternion() }), [])
  const active = viewCamera !== null

  // Keep the free view, and go back to it on leaving: the same lens, and
  // the same angle and distance to the robot, wherever the base has driven
  // meanwhile.
  useEffect(() => {
    const three = get()
    const camera = three.camera
    if (!active || !(camera instanceof PerspectiveCamera)) return
    const base = robot.links.jelly ?? robot.links.cart ?? robot.links.root
    const basePose = () => {
      if (!base) return null
      base.updateWorldMatrix(true, false)
      return planarPose(base.matrixWorld)
    }
    const controlsNow = three.controls as unknown as { target?: Vector3 } | null
    const saved = {
      fov: camera.fov,
      near: camera.near,
      position: camera.position.clone(),
      target: controlsNow?.target?.clone() ?? null,
      base: basePose(),
    }
    invalidate()
    return () => {
      const now = basePose()
      if (saved.base && now) {
        carryWithBase(saved.position, saved.base, now)
        if (saved.target) carryWithBase(saved.target, saved.base, now)
      }
      camera.position.copy(saved.position)
      const target = (get().controls as unknown as { target?: Vector3 } | null)?.target
      if (target && saved.target) target.copy(saved.target)
      if (target) camera.lookAt(target)
      camera.fov = saved.fov
      camera.near = saved.near
      camera.updateProjectionMatrix()
      invalidate()
    }
  }, [active, get, robot])

  // Hand the view back on the operator's own orbit, pan or zoom.
  useEffect(() => {
    if (!active) return
    const el = gl.domElement
    let down: [number, number] | null = null
    const leave = () => {
      down = null
      store.get().onViewFree()
    }
    const onDown = (e: PointerEvent) => {
      down = [e.clientX, e.clientY]
    }
    const onMove = (e: PointerEvent) => {
      // A gizmo drag turns the orbit controls off while it lasts.
      if (!down || controls?.enabled === false) return
      if (Math.hypot(e.clientX - down[0], e.clientY - down[1]) > ORBIT_SLOP) leave()
    }
    const onUp = () => {
      down = null
    }
    // Scrolling during a gizmo drag moves the target, not the view.
    const onWheel = () => {
      if (controls?.enabled !== false) leave()
    }
    el.addEventListener("pointerdown", onDown)
    el.addEventListener("pointermove", onMove)
    el.addEventListener("pointerup", onUp)
    el.addEventListener("wheel", onWheel, { passive: true })
    return () => {
      el.removeEventListener("pointerdown", onDown)
      el.removeEventListener("pointermove", onMove)
      el.removeEventListener("pointerup", onUp)
      el.removeEventListener("wheel", onWheel)
    }
  }, [active, gl, controls, store])

  useFrame((three) => {
    const camera = three.camera
    if (!viewCamera || !(camera instanceof PerspectiveCamera)) return
    const link = robot.links[viewCamera.link]
    if (!link) return
    link.updateWorldMatrix(true, false)
    opticalToThreeCamera(link.matrixWorld, s.pos, s.quat)
    camera.position.copy(s.pos)
    camera.quaternion.copy(s.quat)
    camera.updateMatrixWorld()
    const fov = viewFov(viewCamera.fov(), three.size.width / Math.max(1, three.size.height))
    if (Math.abs(camera.fov - fov) > 0.01 || camera.near !== CAMERA_NEAR) {
      camera.fov = fov
      camera.near = CAMERA_NEAR
      camera.updateProjectionMatrix()
    }
  })
  return null
}

// How the view eases onto the followed gripper (s).
const FOLLOW_TAU = 0.15

/**
 * Keeps the view centred on one gripper while the headset drives it: the
 * orbit centre and the camera glide along with the gripper, so the angle
 * and distance the operator chose stay.
 */
function FollowGripper({ robot, tip }: { robot: URDFRobot; tip: JogPose | null }) {
  const s = useMemo(() => ({ world: new Vector3(), step: new Vector3() }), [])
  useFrame((three, delta) => {
    const controls = three.controls as unknown as { target?: Vector3 } | null
    const root = robot.links.root
    if (!tip || !root || !controls?.target) return
    root.updateWorldMatrix(true, false)
    s.world.set(...tip.position).applyMatrix4(root.matrixWorld)
    const a = 1 - Math.exp(-Math.min(delta, 0.1) / FOLLOW_TAU)
    s.step.subVectors(s.world, controls.target)
    if (s.step.lengthSq() < 1e-8) return
    s.step.multiplyScalar(a)
    controls.target.add(s.step)
    three.camera.position.add(s.step)
    three.camera.lookAt(controls.target)
    three.invalidate()
  })
  return null
}

function LiveScene({
  live,
  planned,
  store,
  onPlaced,
}: {
  live: LoadedRobot
  planned: LoadedRobot
  store: SceneStore
  /** Called once the model shows the robot's reported pose. */
  onPlaced: (live: LoadedRobot) => void
}) {
  const {
    state,
    plan,
    preview,
    activeArm,
    targets,
    handles,
    onTargetChange,
    onSelectArm,
    onDragging,
    armControls,
    followArm,
    viewCamera,
    scene,
  } = useSyncExternalStore(store.subscribe, store.get)
  const robots = useMemo(() => [live.robot, planned.robot], [live, planned])
  const sceneStream = scene?.stream ?? null
  const liftTravel = Number(live.robot.joints.lift?.limit?.upper ?? 0)
  const values = useMemo(() => jointValuesFor(state, liftTravel), [state, liftTravel])
  const baseTarget = useRef<BasePose | null>(null)
  useEffect(() => {
    const [joints, base] = splitBase(values)
    applyJoints(live.robot, joints)
    baseTarget.current = base
    if (base) invalidate()
    // The base itself moves there in BaseEase's next frame, which runs
    // before FollowBase's, so the first framing sees it in place.
    if (state) onPlaced(live)
  }, [live, values, state, onPlaced])
  const planGhost = useMemo(() => (plan ? planArms(plan) : null), [plan])
  const shown: Ghost | null = armControls
    ? (planGhost ?? (ghostArms(preview).length ? preview : null))
    : null
  // A reach plan's ghost stands where the base drives, at the lift's new height.
  const reach = shown && shown === planGhost ? (plan?.reach ?? null) : null
  const ghostOffset = useRef<[number, number] | null>(null)
  useEffect(() => {
    ghostOffset.current = reach ? reach.base : null
    invalidate()
  }, [reach])
  useEffect(() => {
    if (!shown) return
    if (showArmsOnly(planned.robot, ghostArms(shown))) invalidate()
    const lifted =
      reach?.lift != null && state?.lift
        ? { ...state, lift: { ...state.lift, raised: reach.lift } }
        : state
    applyJoints(planned.robot, splitBase(jointValuesFor(lifted, liftTravel, shown))[0])
    invalidate()
  }, [planned, shown, state, liftTravel, reach])
  return (
    <>
      <BaseEase robots={robots} target={baseTarget} offset={ghostOffset} />
      {sceneStream && <TorsoFix robots={robots} stream={sceneStream} />}
      {followArm && !viewCamera && (
        <FollowGripper robot={live.robot} tip={state?.tips?.[followArm] ?? null} />
      )}
      <primitive object={live.scene} />
      <primitive object={planned.scene} visible={Boolean(shown)} />
      {armControls && (
        <Overlay
          robot={live.robot}
          tips={state?.tips}
          plan={plan}
          ghost={shown}
          activeArm={activeArm}
          targets={targets}
          handles={handles}
          onTargetChange={onTargetChange}
          onSelectArm={onSelectArm}
          onDragging={onDragging}
        />
      )}
    </>
  )
}

const SceneCanvas = memo(function SceneCanvas({
  live,
  planned,
  store,
  lidar,
  following,
  onStopFollowing,
  snap,
}: {
  live: LoadedRobot
  planned: LoadedRobot
  store: SceneStore
  lidar: JogLidar | null
  following: boolean
  onStopFollowing: () => void
  snap: MutableRefObject<number>
}) {
  // What the live clouds cover hides in the lidar map too.
  const shared = useMemo(() => liveHide(), [])
  // Frame the whole robot once per model. FollowBase frames it again, at
  // the same angle to the base, once the robot's reported pose is shown.
  const view = useMemo(() => {
    const framed = framing(live.scene, FOV)
    const base = live.robot.links.jelly ?? live.robot.links.cart ?? live.robot.links.root
    const start = {
      offset: framed.camera.clone().sub(framed.target),
      yaw: base ? planarPose(base.matrixWorld).yaw : 0,
    }
    return { ...framed, start }
  }, [live])
  const placed = useRef<LoadedRobot | null>(null)
  const onPlaced = useCallback((robot: LoadedRobot) => {
    if (placed.current === robot) return
    placed.current = robot
    invalidate()
  }, [])
  return (
    <Canvas
      data-testid="jog-canvas"
      // Draw only when something changes, so the page's 50 ms hold
      // heartbeat never waits behind a busy render loop.
      frameloop="demand"
      camera={{
        fov: FOV,
        position: view.camera.toArray(),
        near: view.radius / 200,
        far: view.radius * 60,
      }}
      gl={{ antialias: true, preserveDrawingBuffer: true }}
      onCreated={({ gl }) => {
        gl.setClearColor("#0d0d0f", 1)
        // The map hides its points above Hide above with a clipping plane.
        gl.localClippingEnabled = true
      }}
    >
      <hemisphereLight args={["#f4f6f8", "#2a2d33", 1.15]} />
      <directionalLight position={[3, 5, 2]} intensity={1.5} />
      <directionalLight position={[-3, 2.5, -2]} intensity={0.45} />
      <LiveScene live={live} planned={planned} store={store} onPlaced={onPlaced} />
      {lidar && (
        <LidarLayer
          robot={live.robot}
          lidar={lidar}
          hide={shared}
          mapChildren={
            <SceneOverlay store={store} robot={live.robot} frame="map" shared={shared} />
          }
        />
      )}
      <OdometryFrame robot={live.robot}>
        <SceneOverlay store={store} robot={live.robot} frame="base" shared={shared} />
      </OdometryFrame>
      {/* With the lidar map on, its own grid covers the whole map. */}
      {!(lidar?.map && lidar.showMap !== false) && (
        <gridHelper
          args={[12, 48, "#3a3d44", "#24262b"]}
          position={[view.target.x, view.floor, view.target.z]}
        />
      )}
      <CameraRig target={view.target} radius={view.radius} wide={Boolean(lidar?.map)} />
      <FollowBase
        live={live}
        placed={placed}
        start={view.start}
        following={following}
        onStop={onStopFollowing}
        snap={snap}
      />
      {/* After FollowBase, so a camera view has the last word on the pose. */}
      <CameraView robot={live.robot} store={store} />
    </Canvas>
  )
})

export default function JogViewer({
  robotModel,
  gripper,
  jelly = "v1",
  camera = "zed_x_one_s",
  modelId = "",
  state,
  plan,
  preview = null,
  activeArm,
  targets,
  handles = "ball",
  onTargetChange,
  onSelectArm,
  onDragging = () => undefined,
  lidar = null,
  armControls = true,
  scene = null,
  followArm = null,
  viewCamera = null,
  onViewFree = () => undefined,
  onCameraLinks,
}: {
  robotModel: AxolModel
  gripper: GripperType
  /** Which Jelly the mobile Axol rides on (it has a URDF per Jelly). */
  jelly?: JellyDesign
  /** The camera on each parallel gripper (it has a URDF per camera). */
  camera?: WristCamera
  /** The calibrated robot model's id (the host has a URDF per calibration). */
  modelId?: string
  state: JogState | null
  plan: JogPlan | null
  /** The live IK preview of each moved target, shown as the ghost until there is a plan. */
  preview?: Ghost | null
  /** The arm the page's jog buttons move: its gripper marker is highlighted. */
  activeArm: JogArm
  /** Each arm's target, or null for an arm without one. */
  targets: Partial<Record<JogArm, JogPose | null>>
  /** The gizmo handles shown besides the free-move ball. */
  handles?: GizmoHandles
  onTargetChange: (arm: JogArm, pose: JogPose) => void
  onSelectArm: (arm: JogArm) => void
  onDragging?: (dragging: boolean) => void
  /** The live lidar scan to draw around the base, or null for none. */
  lidar?: JogLidar | null
  /** Show the arm target gizmo, gripper markers and planned move. */
  armControls?: boolean
  /** The fused RGB-D scene to draw, or null for none. */
  scene?: TeleopScene | null
  /** The gripper the headset is driving, which the view can follow. */
  followArm?: JogArm | null
  /** Look from this robot camera instead of the free orbit view. */
  viewCamera?: ViewCamera | null
  /** The operator moved the view by hand while it looked from a camera. */
  onViewFree?: () => void
  /** The robot model's link names, once it has loaded (which cameras it has). */
  onCameraLinks?: (links: string[]) => void
}) {
  const [following, setFollowing] = useState(true)
  const [followGripper, setFollowGripper] = useState(true)
  const gripperFollowed = followArm && followGripper ? followArm : null
  const snap = useRef(0)
  const stopFollowing = useCallback(() => setFollowing(false), [])
  const [live, setLive] = useState<LoadedRobot | null>(null)
  const [planned, setPlanned] = useState<LoadedRobot | null>(null)
  const [error, setError] = useState<string | null>(null)
  const input: SceneInput = {
    state,
    plan,
    preview,
    activeArm,
    targets,
    handles,
    onTargetChange,
    onSelectArm,
    onDragging,
    armControls,
    scene,
    followArm: gripperFollowed,
    viewCamera,
    onViewFree,
  }
  const [store] = useState(() => createSceneStore(input))
  useLayoutEffect(() => store.set(input))
  const linksCallback = useRef(onCameraLinks)
  useLayoutEffect(() => {
    linksCallback.current = onCameraLinks
  })

  useEffect(() => {
    // The page remounts the viewer (key) for another model, so loading
    // starts from empty state.
    let cancelled = false
    Promise.all([
      loadRobot(robotModel, gripper, jelly, camera, modelId),
      loadRobot(robotModel, gripper, jelly, camera, modelId),
    ])
      .then(([robot, ghostRobot]) => {
        if (cancelled) return
        const scene = wrap(robot)
        styleSolid(scene)
        const ghostScene = wrap(ghostRobot)
        styleGhost(ghostScene)
        setLive({ scene, robot })
        setPlanned({ scene: ghostScene, robot: ghostRobot })
        linksCallback.current?.(Object.keys(robot.links))
      })
      .catch((reason: Error) => {
        if (!cancelled) setError(reason.message)
      })
    return () => {
      cancelled = true
    }
  }, [robotModel, gripper, jelly, camera, modelId])

  if (error)
    return (
      <div className="flex h-full items-center justify-center p-6 text-center text-sm text-white/50">
        {error}
      </div>
    )
  if (!live || !planned)
    return (
      <div className="flex h-full items-center justify-center gap-2 text-sm text-white/45">
        <Loader2 className="size-4 animate-spin" /> Loading the robot model…
      </div>
    )
  // Only a robot on a base drives away from the view.
  const drives = Boolean(live.robot.links.jelly ?? live.robot.links.cart)
  return (
    <div className="relative h-full w-full">
      <SceneCanvas
        live={live}
        planned={planned}
        store={store}
        lidar={lidar}
        following={following && !gripperFollowed && !viewCamera}
        onStopFollowing={stopFollowing}
        snap={snap}
      />
      {/* Bottom left, clear of the page's toolbars and panels. On a small
          screen, over the agent's button on the right. */}
      <div className="pointer-events-none absolute bottom-3 left-(--edge-l) flex gap-1.5 compact:right-2 compact:bottom-[4.25rem] compact:left-auto phone:right-(--edge-r)">
        {followArm && !viewCamera && (
          <button
            type="button"
            aria-pressed={followGripper}
            onClick={() => {
              setFollowGripper((on) => !on)
              invalidate()
            }}
            title="Keep the view on the gripper the headset is driving"
            className={cn(
              "pointer-events-auto flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs backdrop-blur transition-colors",
              followGripper
                ? "border-[#eff483]/50 bg-[#eff483]/15 text-[#eff483]"
                : "border-white/15 bg-black/60 text-white/80 hover:bg-black/80 hover:text-white"
            )}
          >
            <Crosshair className="size-3.5" />
            Follow gripper
          </button>
        )}
        {drives && !following && !gripperFollowed && !viewCamera && (
          <button
            type="button"
            onClick={() => {
              snap.current += 1
              setFollowing(true)
              invalidate()
            }}
            title="Center the view on the robot and follow it"
            className="pointer-events-auto flex items-center gap-1.5 rounded-md border border-white/15 bg-black/60 px-2.5 py-1.5 text-xs text-white/80 backdrop-blur transition-colors hover:bg-black/80 hover:text-white compact:size-12 compact:justify-center compact:rounded-full compact:p-0"
          >
            <LocateFixed className="size-3.5 compact:size-5" />
            <span className="compact:sr-only">Follow robot</span>
          </button>
        )}
      </div>
    </div>
  )
}
