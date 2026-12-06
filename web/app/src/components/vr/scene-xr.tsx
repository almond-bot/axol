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
 * Cost. Points are drawn in blocks of 64 chunks with a distance LOD and a
 * point budget from `lib/vr-scene-lod.ts`, capped for the Quest and lowered
 * when frames run long. Uploads pause while the head moves fast.
 */
import { useEffect, useMemo, useRef } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import * as THREE from "three"
import { sceneCellSize, type SceneLod } from "@/lib/scene-protocol"
import {
  anchorMatrix,
  baseRef,
  cameraRef,
  chooseServerLod,
  MotionGate,
  permutationStep,
  planBlockDraws,
  pointCaps,
  PointBudgetGovernor,
  pointSizeFor,
  pose12ToMatrix,
  targetFrameMs,
  userYawOf,
  viewChanged,
  type AnchorRef,
  type BlockInfo,
  type SceneDetail,
} from "@/lib/vr-scene-lod"
import type { VrSideSockets } from "@/lib/vr-side-sockets"

/** Blocks rebuilt per frame at most, so uploads spread over frames. */
const REBUILDS_PER_FRAME = 2
/** Re-plan the block LOD every this many frames. */
const PLAN_EVERY = 10
/** Seconds between map point rebuilds. */
const MAP_REBUILD_S = 3
/** Map point size (m). */
const MAP_POINT_SIZE = 0.04
/** A base-anchored scene may switch to the head camera this long after anchoring (s). */
const UPGRADE_WINDOW_S = 5
/** Send a `view` request at most this often (s). */
const VIEW_EVERY_S = 1

function noRaycast() {
  // Points never take controller rays: they'd cost a full scan per frame and
  // block the HUD's buttons.
}

type Mesh = THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>

export function SceneXR({
  side,
  detail,
  recenterSeq,
}: {
  side: VrSideSockets
  detail: SceneDetail
  /** Bumped by **Reset screens**: anchor again where the operator looks. */
  recenterSeq: number
}) {
  const { gl } = useThree()
  const rootRef = useRef<THREE.Group>(null)
  const sceneGroupRef = useRef<THREE.Group>(null)
  const robotRef = useRef<THREE.Group>(null)

  const mapPointsRef = useRef<THREE.Points>(null)
  // Mutable per-mount state, only touched from the frame loop and cleanup.
  const governorRef = useRef<PointBudgetGovernor | null>(null)
  const gateRef = useRef<MotionGate | null>(null)
  const meshesRef = useRef(new Map<string, Mesh>())
  const materialsRef = useRef(new Map<string, THREE.PointsMaterial>())

  // Per-session state the frame loop reads and writes.
  const live = useRef({
    anchor: null as null | { kind: "head" | "base"; at: number },
    recenterSeq,
    frame: 0,
    lastView: null as null | { lod: SceneLod; budget: number; focus: [number, number, number] },
    lastViewAt: -Infinity,
    map: { generation: -1, count: -1, builtAt: -Infinity },
    sceneEpoch: -1,
  })

  const scratch = useMemo(
    () => ({
      wScene: new THREE.Matrix4(),
      sceneW: new THREE.Matrix4(),
      worldW: new THREE.Matrix4(),
      cam: new THREE.Matrix4(),
      pose: new THREE.Matrix4(),
      head: new THREE.Vector3(),
      fwd: new THREE.Vector3(),
    }),
    []
  )

  useEffect(() => {
    const meshes = meshesRef.current
    const materials = materialsRef.current
    const mapPoints = mapPointsRef.current
    return () => {
      for (const mesh of meshes.values()) {
        mesh.geometry.dispose()
        mesh.removeFromParent()
      }
      meshes.clear()
      for (const m of materials.values()) m.dispose()
      materials.clear()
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
    const meshes = meshesRef.current
    const materials = materialsRef.current
    const materialFor = (lod: SceneLod, stride: number, voxel: number) => {
      const key = `${lod}:${stride}`
      let m = materials.get(key)
      if (!m) {
        m = new THREE.PointsMaterial({
          size: pointSizeFor(sceneCellSize(lod, voxel), stride),
          sizeAttenuation: true,
          vertexColors: true,
        })
        materials.set(key, m)
      }
      return m
    }
    const session = gl.xr.getSession()
    if (!gl.xr.isPresenting || !session) {
      root.visible = false
      live.current.anchor = null
      gate.reset()
      return
    }
    const s = live.current
    const now = state.clock.elapsedTime
    s.frame++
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
    const cams = side.camerasRef.current?.items ?? []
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

    // Head (and a focus 1.5 m ahead) in the scene frame.
    scratch.worldW.copy(root.matrix).invert()
    scratch.sceneW.copy(scratch.wScene).invert()
    const head = scratch.head
      .copy(cam.position)
      .applyMatrix4(scratch.worldW)
      .applyMatrix4(scratch.sceneW)
    const fwd = scratch.fwd
      .set(0, 0, -1)
      .applyQuaternion(cam.quaternion)
      .multiplyScalar(1.5)
      .add(cam.position)
      .applyMatrix4(scratch.worldW)
      .applyMatrix4(scratch.sceneW)

    // A new scene epoch drops every block.
    const scene = side.scene
    if (scene.epoch !== s.sceneEpoch) {
      s.sceneEpoch = scene.epoch
      for (const [key, mesh] of meshes) {
        if (!scene.blocks.has(key)) {
          mesh.geometry.dispose()
          mesh.removeFromParent()
          meshes.delete(key)
        }
      }
    }

    // Rebuild a few dirty blocks while the head is steady.
    let rebuilt = false
    if (!moving && scene.dirty.size > 0) {
      let n = 0
      for (const key of scene.dirty) {
        if (n++ >= REBUILDS_PER_FRAME) break
        scene.dirty.delete(key)
        const old = meshes.get(key)
        const buf = scene.buildBlock(key, permutationStep)
        if (!buf) {
          if (old) {
            old.geometry.dispose()
            old.removeFromParent()
            meshes.delete(key)
          }
          continue
        }
        const geometry = new THREE.BufferGeometry()
        geometry.setAttribute("position", new THREE.BufferAttribute(buf.positions, 3))
        geometry.setAttribute("color", new THREE.BufferAttribute(buf.colors, 3))
        geometry.computeBoundingSphere()
        geometry.userData = { count: buf.count, lod: buf.lod }
        if (old) {
          old.geometry.dispose()
          old.geometry = geometry
        } else {
          const mesh = new THREE.Points(geometry, materialFor(buf.lod, 1, scene.voxel)) as Mesh
          mesh.raycast = noRaycast
          meshes.set(key, mesh)
          sceneGroup.add(mesh)
        }
        rebuilt = true
      }
    }

    // Distance LOD within the budget.
    if (!moving && (rebuilt || s.frame % PLAN_EVERY === 0)) {
      const infos: BlockInfo[] = []
      for (const [key, mesh] of meshes) {
        const [x, y, z] = scene.blockCenter(key)
        infos.push({
          key,
          count: mesh.geometry.userData.count as number,
          distance: Math.hypot(x - head.x, y - head.y, z - head.z),
        })
      }
      const plan = planBlockDraws(infos, budget)
      for (const [key, mesh] of meshes) {
        const draw = plan.get(key)
        const count = draw?.count ?? 0
        mesh.visible = count > 0
        mesh.geometry.setDrawRange(0, count)
        mesh.material = materialFor(
          mesh.geometry.userData.lod as SceneLod,
          draw?.stride ?? 1,
          scene.voxel
        )
      }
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

    // Tell the server what to send.
    if (now - s.lastViewAt >= VIEW_EVERY_S && side.sceneStatus) {
      const next = {
        lod: chooseServerLod(detail, budget, governor.cap),
        budget,
        focus: [fwd.x, fwd.y, fwd.z] as [number, number, number],
      }
      if (viewChanged(s.lastView, next)) {
        side.sendScene({ type: "view", ...next })
        s.lastView = next
      }
      s.lastViewAt = now
    }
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
