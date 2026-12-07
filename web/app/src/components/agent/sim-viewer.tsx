import { useMemo, useRef, useState, type MutableRefObject } from "react"
import { Canvas, useFrame } from "@react-three/fiber"
import { Grid, Html, OrbitControls } from "@react-three/drei"
import { DoubleSide, Group, Matrix4, Mesh } from "three"
import { useUrdfRobot } from "@/components/settings/urdf-robot"
import type { Rgb, SimObject, SimSnapshot, SimStream, SimWall, SimWorld } from "./sim-stream"

/**
 * The Agent page's 3D view of the simulator: the robot (from its URDF) at its
 * pose in the world, with the world's walls, furniture and items.
 */

const rgb = (c: Rgb) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`
const BASE_LINKS = ["floor", "jelly", "cart"]
// How quickly the drawn robot catches up with the latest snapshot (s).
const SMOOTH_TAU = 0.06

function SimRobot({
  robot: spec,
  latest,
}: {
  robot: NonNullable<SimStream["robot"]>
  latest: MutableRefObject<SimSnapshot | null>
}) {
  const { model } = useUrdfRobot(spec.model, spec.gripper, spec.jelly)
  const robot = model?.robot ?? null
  const group = useRef<Group>(null)
  const shown = useRef<{ joints: Record<string, number>; base: number[] } | null>(null)
  const scratch = useMemo(() => ({ rel: new Matrix4(), world: new Matrix4() }), [])
  const baseLink = useMemo(
    () => (robot ? (BASE_LINKS.find((name) => robot.links[name]) ?? null) : null),
    [robot]
  )

  useFrame((_, dt) => {
    const snap = latest.current
    const g = group.current
    if (!snap || !robot || !g) return
    const k = 1 - Math.exp(-Math.min(dt, 0.1) / SMOOTH_TAU)
    if (!shown.current) shown.current = { joints: { ...snap.joints }, base: [...snap.base] }
    const s = shown.current
    for (const [name, target] of Object.entries(snap.joints)) {
      const v = s.joints[name] ?? target
      s.joints[name] = v + (target - v) * k
      robot.joints[name]?.setJointValue(s.joints[name])
    }
    for (let i = 0; i < 3; i++) s.base[i] += (snap.base[i] - s.base[i]) * k
    let dyaw = snap.base[3] - s.base[3]
    dyaw = Math.atan2(Math.sin(dyaw), Math.cos(dyaw))
    s.base[3] += dyaw * k
    robot.updateMatrixWorld(true)
    // Put the base link (the floor under Axol on Jelly, the cart, or the
    // robot's root) at the base pose: world = T_world_base · T_link_root.
    scratch.rel.identity()
    const link = baseLink ? robot.links[baseLink] : null
    if (link) scratch.rel.copy(robot.matrixWorld).invert().multiply(link.matrixWorld).invert()
    scratch.world.makeRotationZ(s.base[3]).setPosition(s.base[0], s.base[1], s.base[2])
    g.matrix.copy(scratch.world).multiply(scratch.rel)
    g.matrixWorldNeedsUpdate = true
  })

  if (!robot) return null
  return (
    <group ref={group} matrixAutoUpdate={false}>
      <primitive object={robot} />
    </group>
  )
}

function Walls({ walls }: { walls: SimWall[] }) {
  return (
    <>
      {walls.map((w, i) => {
        const dx = w.end[0] - w.start[0]
        const dy = w.end[1] - w.start[1]
        const length = Math.hypot(dx, dy)
        if (length < 1e-3) return null
        return (
          <mesh
            key={i}
            position={[(w.start[0] + w.end[0]) / 2, (w.start[1] + w.end[1]) / 2, w.height / 2]}
            rotation={[0, 0, Math.atan2(dy, dx)]}
          >
            <boxGeometry args={[length, 0.06, w.height]} />
            <meshStandardMaterial
              color={rgb(w.color)}
              transparent
              opacity={0.28}
              depthWrite={false}
            />
          </mesh>
        )
      })}
    </>
  )
}

function Objects({
  objects,
  latest,
  held,
}: {
  objects: SimObject[]
  latest: MutableRefObject<SimSnapshot | null>
  held: SimSnapshot["held"]
}) {
  const meshes = useRef(new Map<string, Mesh>())
  const [hover, setHover] = useState<string | null>(null)
  const heldNames = new Set(Object.values(held).filter(Boolean))

  // Items in a gripper move with it between world updates.
  useFrame(() => {
    const carried = latest.current?.carried
    if (!carried) return
    for (const [name, p] of Object.entries(carried)) {
      const mesh = meshes.current.get(name)
      const obj = objects.find((o) => o.name === name)
      if (mesh && obj) mesh.position.set(p[0], p[1], p[2] + obj.size[2] / 2)
    }
  })

  const hovered = objects.find((o) => o.name === hover)
  return (
    <>
      {objects.map((o) => (
        <mesh
          key={o.name}
          ref={(m) => {
            if (m) meshes.current.set(o.name, m)
            else meshes.current.delete(o.name)
          }}
          position={[o.position[0], o.position[1], o.position[2] + o.size[2] / 2]}
          onPointerOver={(e) => {
            e.stopPropagation()
            setHover(o.name)
          }}
          onPointerOut={() => setHover((h) => (h === o.name ? null : h))}
        >
          <boxGeometry args={o.size} />
          <meshStandardMaterial
            color={rgb(o.color)}
            emissive={heldNames.has(o.name) ? "#eff483" : "#000000"}
            emissiveIntensity={heldNames.has(o.name) ? 0.25 : 0}
            roughness={o.movable ? 0.55 : 0.85}
          />
        </mesh>
      ))}
      {hovered && (
        <Html
          position={[
            hovered.position[0],
            hovered.position[1],
            hovered.position[2] + hovered.size[2] + 0.06,
          ]}
          center
          style={{ pointerEvents: "none" }}
        >
          <div className="rounded-md border border-white/15 bg-black/80 px-2 py-1 font-mono text-[0.7rem] whitespace-nowrap text-white/85">
            {hovered.name}
          </div>
        </Html>
      )}
    </>
  )
}

function Floor({ world }: { world: SimWorld }) {
  const { cx, cy, sx, sy } = useMemo(() => {
    const xs = [world.robot_start[0] - 3, world.robot_start[0] + 3]
    const ys = [world.robot_start[1] - 3, world.robot_start[1] + 3]
    for (const w of world.walls) {
      xs.push(w.start[0], w.end[0])
      ys.push(w.start[1], w.end[1])
    }
    for (const o of world.objects) {
      xs.push(o.position[0])
      ys.push(o.position[1])
    }
    const x0 = Math.min(...xs)
    const x1 = Math.max(...xs)
    const y0 = Math.min(...ys)
    const y1 = Math.max(...ys)
    return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, sx: x1 - x0 + 1, sy: y1 - y0 + 1 }
  }, [world])
  return (
    <mesh position={[cx, cy, -0.002]}>
      <planeGeometry args={[sx, sy]} />
      <meshStandardMaterial color={rgb(world.floor_color)} side={DoubleSide} roughness={1} />
    </mesh>
  )
}

/** The 3D view. Drag to orbit, scroll to zoom, right-drag to pan. */
export function SimScene({ stream }: { stream: SimStream }) {
  const { world, robot, latest, held } = stream
  const start = world?.robot_start ?? [0, 0, 0]
  // Start behind and above the robot, looking at its workspace.
  const yaw = start[2]
  const target: [number, number, number] = [
    start[0] + Math.cos(yaw) * 0.5,
    0.8,
    -(start[1] + Math.sin(yaw) * 0.5),
  ]
  const camera: [number, number, number] = [
    start[0] - Math.cos(yaw) * 2.2 + Math.sin(yaw) * 1.2,
    2.0,
    -(start[1] - Math.sin(yaw) * 2.2 - Math.cos(yaw) * 1.2),
  ]
  return (
    <Canvas camera={{ position: camera, fov: 45, near: 0.03, far: 200 }} dpr={[1, 2]}>
      <color attach="background" args={["#0b0c0e"]} />
      <ambientLight intensity={0.75} />
      <directionalLight position={[3, 6, 2]} intensity={1.5} />
      <directionalLight position={[-3, 3, -2]} intensity={0.45} />
      <Grid
        infiniteGrid
        position={[0, 0.001, 0]}
        cellSize={0.25}
        sectionSize={1}
        cellColor="#26292e"
        sectionColor="#3a3f46"
        fadeDistance={30}
        fadeStrength={1.5}
      />
      {/* The world is Z-up, three.js is Y-up. */}
      <group rotation={[-Math.PI / 2, 0, 0]}>
        {world && <Floor world={world} />}
        {world && <Walls walls={world.walls} />}
        {world && <Objects objects={world.objects} latest={latest} held={held} />}
        {robot && <SimRobot robot={robot} latest={latest} />}
      </group>
      <OrbitControls makeDefault target={target} maxPolarAngle={Math.PI * 0.495} />
    </Canvas>
  )
}
