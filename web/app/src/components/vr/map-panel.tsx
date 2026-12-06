/**
 * The headset's tabletop map: a 1:20 miniature of the robot's saved map in
 * front of the operator, with the robot, the waypoints and the planned path.
 *
 * - Pull the trigger on a waypoint pin or a floor spot to select it. The
 *   card shows the planned path's length and time, or why the robot can't
 *   get there. **Go** drives there.
 * - **Stop** (or X) stops the robot. **Retry** plans again while it waits.
 * - **Save position** saves where the robot is as a new waypoint. **Delete
 *   waypoint** removes the selected one.
 * - Left stick pans the map, right stick zooms.
 *
 * While the map is open the headset sends no controller poses (see
 * `lib/vr-map.ts`), so the arms hold still. Both grips engage them again
 * after the map closes.
 */
import { useEffect, useMemo, useRef, useState } from "react"
import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber"
import * as THREE from "three"
import { HudText } from "@/components/vr/hud-text"
import { mapStatusLine, navActive, type LidarMap } from "@/lib/lidar-map"
import {
  formatEta,
  headingOnTable,
  mapToTable,
  MAP_SCALE,
  MAX_MAP_SCALE,
  MIN_MAP_SCALE,
  PIN_PICK_RADIUS,
  resolvePick,
  tableToMap,
  TABLE_RADIUS,
  type MapView,
  type VrMap,
} from "@/lib/vr-map"
import type { VrSideSockets } from "@/lib/vr-side-sockets"

/** Map points drawn on the table at most. */
const TABLE_POINTS = 60_000
/** Table metres per second the left stick pans at full tilt. */
const PAN_SPEED = 0.25
const STICK_DEADZONE = 0.15
/** Seconds between point rebuilds while panning or zooming. */
const REBUILD_S = 0.25
/** Seconds between point rebuilds as the map grows. */
const GROW_REBUILD_S = 3
/** Heights above this (m) are left off the miniature, so ceilings don't hide the floor. */
const MAX_HEIGHT = 2.2

const CARD_W = 0.36
const CARD_Y = 0.17
const CARD_Z = -TABLE_RADIUS - 0.03

function noRaycast() {}

function poseOf(m: readonly number[]): { x: number; y: number; yaw: number } {
  return { x: m[3], y: m[7], yaw: Math.atan2(m[4], m[0]) }
}

function PanelButton({
  x,
  y,
  label,
  onClick,
  disabled = false,
  tone = "default",
  size = 0.016,
}: {
  x: number
  y: number
  label: string
  onClick: () => void
  disabled?: boolean
  tone?: "default" | "stop" | "go"
  size?: number
}) {
  const [hovered, setHovered] = useState(false)
  const bg = disabled
    ? "#111827"
    : tone === "stop"
      ? "#b91c1c"
      : tone === "go"
        ? "#166534"
        : "#1f2937"
  // Rough text width for the button face (Inter bold averages ~0.58 em).
  const w = label.length * size * 0.58 + 0.018
  const h = size * 1.9
  return (
    <group
      position={[x, y, 0.002]}
      onPointerOver={() => setHovered(true)}
      onPointerOut={() => setHovered(false)}
      onClick={(e: ThreeEvent<MouseEvent>) => {
        e.stopPropagation()
        if (!disabled) onClick()
      }}
    >
      <mesh renderOrder={1000}>
        <planeGeometry args={[w, h]} />
        <meshBasicMaterial
          color={hovered && !disabled ? "#374151" : bg}
          transparent
          opacity={0.95}
          depthTest={false}
          side={THREE.DoubleSide}
        />
      </mesh>
      <HudText
        position={[0, 0, 0.001]}
        fontSize={size}
        fontWeight="bold"
        color={disabled ? "#6b7280" : hovered ? "yellow" : "white"}
        anchorX="center"
        anchorY="middle"
        renderOrder={1001}
        material-depthTest={false}
      >
        {label}
      </HudText>
    </group>
  )
}

function CardLine({
  y,
  text,
  color = "white",
  size = 0.012,
}: {
  y: number
  text: string
  color?: string
  size?: number
}) {
  if (!text) return null
  return (
    <HudText
      position={[-CARD_W / 2 + 0.012, y, 0.002]}
      fontSize={size}
      color={color}
      anchorX="left"
      anchorY="top"
      maxWidth={CARD_W - 0.024}
      renderOrder={1001}
      material-depthTest={false}
    >
      {text}
    </HudText>
  )
}

/** A polyline on the table, in table coordinates (x, y, z per point). */
function TableLine({ points, color }: { points: Float32Array; color: string }) {
  const line = useMemo(() => {
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute("position", new THREE.BufferAttribute(points, 3))
    const material = new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true })
    const l = new THREE.Line(geometry, material)
    l.renderOrder = 1000
    l.raycast = noRaycast
    return l
  }, [points, color])
  useEffect(
    () => () => {
      line.geometry.dispose()
      line.material.dispose()
    },
    [line]
  )
  return <primitive object={line} />
}

/** Table coordinates of map path points (x, y per point), clipped to the disc. */
function pathOnTable(view: MapView, xy: readonly number[]): Float32Array {
  const out: number[] = []
  for (let i = 0; i + 1 < xy.length; i += 2) {
    const [tx, tz] = mapToTable(view, xy[i], xy[i + 1])
    if (Math.hypot(tx, tz) > TABLE_RADIUS) continue
    out.push(tx, 0.006, tz)
  }
  return new Float32Array(out)
}

function Marker({
  view,
  x,
  y,
  color,
  radius = 0.012,
}: {
  view: MapView
  x: number
  y: number
  color: string
  radius?: number
}) {
  const [tx, tz] = mapToTable(view, x, y)
  if (Math.hypot(tx, tz) > TABLE_RADIUS) return null
  return (
    <mesh
      position={[tx, 0.005, tz]}
      rotation={[-Math.PI / 2, 0, 0]}
      renderOrder={1000}
      raycast={noRaycast}
    >
      <ringGeometry args={[radius * 0.7, radius, 24]} />
      <meshBasicMaterial color={color} depthTest={false} side={THREE.DoubleSide} />
    </mesh>
  )
}

export function MapPanel({ side, vrMap }: { side: VrSideSockets; vrMap: VrMap }) {
  const { gl } = useThree()
  const panelRef = useRef<THREE.Group>(null)
  const tableRef = useRef<THREE.Group>(null)
  const hoverRef = useRef<THREE.Mesh>(null)
  const placedRef = useRef(false)
  const map: LidarMap = side.map
  const { mapStatus, navExtras } = side
  const nav = mapStatus?.nav ?? null
  const waypoints = useMemo(() => nav?.waypoints ?? [], [nav])

  // Open on the robot, its heading pointing away from the operator.
  const [view, setView] = useState<MapView>(() => {
    const p = map.pose ? poseOf(map.pose.m) : { x: 0, y: 0, yaw: 0 }
    return { cx: p.x, cy: p.y, up: p.yaw, scale: MAP_SCALE }
  })
  // The frame loop moves `viewRef` every frame; `view` follows it a few
  // times a second for the React-drawn pins and paths.
  const viewRef = useRef(view)
  const viewPushedAt = useRef(-Infinity)

  // Robot pose, refreshed from the frame loop a few times a second.
  const [robot, setRobot] = useState(() => (map.pose ? poseOf(map.pose.m) : null))

  const pointsRef = useRef<THREE.Points>(null)
  useEffect(() => {
    const points = pointsRef.current
    // The frame loop swaps the geometry, so dispose whichever is current.
    return () => points?.geometry.dispose()
  }, [])
  const built = useRef({ view: null as MapView | null, revision: -1, at: -Infinity, count: -1 })

  useFrame((state, delta) => {
    const panel = panelRef.current
    if (!panel || !gl.xr.isPresenting) return
    const now = state.clock.elapsedTime
    const cam = gl.xr.getCamera()

    // Place the table once, half a metre ahead and below the eyes.
    if (!placedRef.current) {
      placedRef.current = true
      const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(cam.quaternion)
      fwd.y = 0
      if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1)
      fwd.normalize()
      panel.position.copy(cam.position).addScaledVector(fwd, 0.5)
      panel.position.y = cam.position.y - 0.45
      panel.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.atan2(-fwd.x, -fwd.z))
    }

    // Sticks pan and zoom (the headset sends no poses while the map is open).
    const session = gl.xr.getSession()
    const sources = session ? Array.from(session.inputSources) : []
    const axis = (hand: "left" | "right", i: number) => {
      const v = sources.find((s) => s.handedness === hand)?.gamepad?.axes[i] ?? 0
      return Math.abs(v) < STICK_DEADZONE ? 0 : v
    }
    const lx = axis("left", 2)
    const ly = axis("left", 3)
    const ry = axis("right", 3)
    if (lx || ly || ry) {
      const v = viewRef.current
      // Pushing the stick moves the view that way, so the map slides back.
      const [mx, my] = tableToMap(v, lx * PAN_SPEED * delta, ly * PAN_SPEED * delta)
      const scale = Math.min(
        MAX_MAP_SCALE,
        Math.max(MIN_MAP_SCALE, v.scale * Math.exp(ry * delta * 1.2))
      )
      viewRef.current = { ...v, cx: mx, cy: my, scale }
    }
    // Re-render the pins and paths at most ~15 times a second while panning.
    if (viewRef.current !== view && now - viewPushedAt.current > 1 / 15) {
      viewPushedAt.current = now
      setView(viewRef.current)
    }

    // Robot marker.
    const pose = map.pose ? poseOf(map.pose.m) : null
    if (
      (pose === null) !== (robot === null) ||
      (pose &&
        robot &&
        (Math.hypot(pose.x - robot.x, pose.y - robot.y) > 0.05 ||
          Math.abs(pose.yaw - robot.yaw) > 0.03))
    ) {
      setRobot(pose)
    }

    // Rebuild the miniature's points when the view or the map changed.
    const b = built.current
    const v = viewRef.current
    const viewMoved = b.view !== v && now - b.at > REBUILD_S
    const mapGrew =
      map.revision !== b.revision && map.count !== b.count && now - b.at > GROW_REBUILD_S
    const points = pointsRef.current
    if (points && (viewMoved || mapGrew || b.view === null)) {
      const stride = Math.max(1, Math.ceil(map.count / (TABLE_POINTS * 3)))
      const pos: number[] = []
      const col: number[] = []
      const r2 = TABLE_RADIUS * TABLE_RADIUS
      for (let i = 0; i < map.count && pos.length < TABLE_POINTS * 3; i += stride) {
        const z = map.positions[i * 3 + 2]
        if (z > MAX_HEIGHT) continue
        const [tx, tz] = mapToTable(v, map.positions[i * 3], map.positions[i * 3 + 1])
        if (tx * tx + tz * tz > r2) continue
        pos.push(tx, Math.max(0, z) / v.scale, tz)
        col.push(map.colors[i * 3], map.colors[i * 3 + 1], map.colors[i * 3 + 2])
      }
      const old = points.geometry
      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3))
      geometry.setAttribute("color", new THREE.Float32BufferAttribute(col, 3))
      points.geometry = geometry
      old.dispose()
      b.view = v
      b.revision = map.revision
      b.count = map.count
      b.at = now
    }
  })

  const tablePoint = (e: ThreeEvent<PointerEvent | MouseEvent>): [number, number] | null => {
    const table = tableRef.current
    if (!table) return null
    const local = table.worldToLocal(e.point.clone())
    if (Math.hypot(local.x, local.z) > TABLE_RADIUS) return null
    return [local.x, local.z]
  }

  const onTableClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation()
    const t = tablePoint(e)
    if (!t) return
    const [x, y] = tableToMap(viewRef.current, t[0], t[1])
    vrMap.pick(resolvePick(x, y, waypoints, PIN_PICK_RADIUS * viewRef.current.scale))
  }

  const onTableMove = (e: ThreeEvent<PointerEvent>) => {
    const hover = hoverRef.current
    if (!hover) return
    const t = tablePoint(e)
    hover.visible = t !== null
    if (t) hover.position.set(t[0], 0.007, t[1])
  }

  // ---- card text
  const status = mapStatusLine(mapStatus)
  const active = navActive(nav)
  const blocked = nav?.state === "blocked"
  const queue = navExtras?.queue ?? []
  const progress: string[] = []
  if (nav && active) {
    progress.push(nav.goal ? `Going to ${nav.goal}` : "Going to the selected spot")
    const eta = formatEta(navExtras?.eta ?? 0)
    progress.push(`${nav.remaining.toFixed(1)} m left${eta ? `, ${eta}` : ""}`)
    if (queue.length > 1) progress.push(`Stop ${navExtras!.stop + 1} of ${queue.length}`)
    if (blocked) {
      const waited = navExtras?.waited
      progress.push(
        `${nav.message || "Waiting for the way to clear."}${waited ? ` Waiting ${Math.round(waited)} s.` : ""}`
      )
    }
  } else if (nav?.message && nav.state !== "idle") {
    progress.push(nav.message)
  }

  const sel = vrMap.selection
  const selLines: string[] = []
  if (sel) {
    selLines.push(sel.kind === "waypoint" ? `Selected: ${sel.name}` : "Selected: a spot on the map")
    const pv = vrMap.preview
    if (!pv) selLines.push("Planning the path…")
    else if (pv.ok)
      selLines.push(`Path ${pv.length.toFixed(1)} m${pv.eta > 0 ? `, ${formatEta(pv.eta)}` : ""}`)
    else selLines.push(pv.message ?? "The robot can't get there. Pick another spot.")
  } else if (!active) {
    selLines.push("Point at a waypoint or the floor and pull the trigger.")
  }
  const blocker = nav?.driveBlocker ?? null
  const error = side.navError?.message || nav?.error || null

  const previewPath = useMemo(() => {
    const pv = vrMap.preview
    if (!pv || !pv.ok) return null
    return pathOnTable(view, pv.path.flat())
  }, [vrMap.preview, view])
  const navPath = useMemo(
    () => (nav && active ? pathOnTable(view, nav.path) : null),
    [nav, active, view]
  )

  const lines: { text: string; color?: string; size?: number }[] = [
    {
      text: status.text,
      color: status.tone === "bad" ? "#f87171" : status.tone === "wait" ? "#fbbf24" : "#4ade80",
    },
    ...progress.map((text) => ({ text, color: blocked ? "#fbbf24" : "white" })),
    ...selLines.map((text) => ({ text, color: "#e5e7eb" })),
    ...(blocker ? [{ text: blocker, color: "#fbbf24" }] : []),
    ...(error ? [{ text: error, color: "#f87171" }] : []),
  ]
  const lineH = 0.019
  const textTop = -0.032
  const buttonsY = textTop - lines.length * lineH - 0.02
  const cardH = -buttonsY + 0.075

  const robotOnTable = robot ? mapToTable(view, robot.x, robot.y) : null
  const selectedWaypoint = sel?.kind === "waypoint" ? sel.name : null

  return (
    <group ref={panelRef}>
      <group ref={tableRef}>
        {/* Table disc: the pointer target. */}
        <mesh rotation={[-Math.PI / 2, 0, 0]} onClick={onTableClick} onPointerMove={onTableMove}>
          <circleGeometry args={[TABLE_RADIUS, 64]} />
          <meshBasicMaterial color="#0b0f14" transparent opacity={0.85} side={THREE.DoubleSide} />
        </mesh>
        <mesh position={[0, 0.001, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={noRaycast}>
          <ringGeometry args={[TABLE_RADIUS - 0.003, TABLE_RADIUS, 64]} />
          <meshBasicMaterial color="#374151" side={THREE.DoubleSide} />
        </mesh>
        <points ref={pointsRef} raycast={noRaycast} frustumCulled={false}>
          <bufferGeometry />
          <pointsMaterial size={0.0025} sizeAttenuation vertexColors />
        </points>
        <mesh
          ref={hoverRef}
          visible={false}
          rotation={[-Math.PI / 2, 0, 0]}
          renderOrder={1000}
          raycast={noRaycast}
        >
          <ringGeometry args={[0.006, 0.009, 20]} />
          <meshBasicMaterial color="white" depthTest={false} side={THREE.DoubleSide} />
        </mesh>
        {navPath && navPath.length >= 6 && <TableLine points={navPath} color="#eff483" />}
        {previewPath && previewPath.length >= 6 && (
          <TableLine points={previewPath} color="#38bdf8" />
        )}
        {robot && robotOnTable && Math.hypot(robotOnTable[0], robotOnTable[1]) <= TABLE_RADIUS && (
          <group
            position={[robotOnTable[0], 0.008, robotOnTable[1]]}
            rotation={[0, headingOnTable(view, robot.yaw), 0]}
          >
            <mesh rotation={[-Math.PI / 2, 0, 0]} renderOrder={1000} raycast={noRaycast}>
              <coneGeometry args={[0.008, 0.024, 12]} />
              <meshBasicMaterial color="#eff483" depthTest={false} />
            </mesh>
          </group>
        )}
        {waypoints.map((w) => {
          const [tx, tz] = mapToTable(view, w.x, w.y)
          if (Math.hypot(tx, tz) > TABLE_RADIUS) return null
          const selected = w.name === selectedWaypoint
          return (
            <group key={w.name} position={[tx, 0, tz]}>
              <mesh position={[0, 0.012, 0]} raycast={noRaycast}>
                <cylinderGeometry args={[0.0015, 0.0015, 0.024, 6]} />
                <meshBasicMaterial color={selected ? "#38bdf8" : "#e5e7eb"} />
              </mesh>
              <mesh position={[0, 0.026, 0]} raycast={noRaycast}>
                <sphereGeometry args={[selected ? 0.006 : 0.0045, 12, 12]} />
                <meshBasicMaterial color={selected ? "#38bdf8" : "#f472b6"} />
              </mesh>
              <group rotation={[0, headingOnTable(view, w.yaw), 0]}>
                <mesh
                  position={[0, 0.003, -0.012]}
                  rotation={[-Math.PI / 2, 0, 0]}
                  raycast={noRaycast}
                >
                  <coneGeometry args={[0.003, 0.008, 8]} />
                  <meshBasicMaterial color={selected ? "#38bdf8" : "#f472b6"} />
                </mesh>
              </group>
              <HudText
                position={[0, 0.036, 0]}
                rotation={[-0.4, 0, 0]}
                fontSize={0.009}
                color="white"
                anchorX="center"
                anchorY="bottom"
                renderOrder={1001}
                material-depthTest={false}
                outlineWidth={0.0012}
                outlineColor="black"
              >
                {w.name}
              </HudText>
            </group>
          )
        })}
        {sel?.kind === "spot" && <Marker view={view} x={sel.x} y={sel.y} color="#38bdf8" />}
        {navExtras?.blockedAt && (
          <Marker
            view={view}
            x={navExtras.blockedAt[0]}
            y={navExtras.blockedAt[1]}
            color="#f87171"
            radius={0.018}
          />
        )}
      </group>

      {/* Card behind the table, tilted toward the operator. */}
      <group position={[0, CARD_Y, CARD_Z]} rotation={[-0.25, 0, 0]}>
        <mesh
          position={[0, -cardH / 2 + 0.012, 0]}
          renderOrder={999}
          onClick={(e) => e.stopPropagation()}
        >
          <planeGeometry args={[CARD_W, cardH]} />
          <meshBasicMaterial
            color="black"
            transparent
            opacity={0.9}
            depthTest={false}
            side={THREE.DoubleSide}
          />
        </mesh>
        <HudText
          position={[-CARD_W / 2 + 0.012, 0.002, 0.002]}
          fontSize={0.016}
          fontWeight="bold"
          color="white"
          anchorX="left"
          anchorY="top"
          renderOrder={1001}
          material-depthTest={false}
        >
          Map
        </HudText>
        <PanelButton
          x={CARD_W / 2 - 0.045}
          y={-0.006}
          label="Close map"
          size={0.012}
          onClick={() => vrMap.setOpen(false)}
        />
        {lines.map((l, i) => (
          <CardLine key={i} y={textTop - i * lineH} text={l.text} color={l.color} size={l.size} />
        ))}
        <PanelButton
          x={-0.12}
          y={buttonsY}
          label="Go"
          tone="go"
          disabled={!sel || blocker !== null || (vrMap.preview !== null && !vrMap.preview.ok)}
          onClick={vrMap.go}
        />
        <PanelButton
          x={-0.035}
          y={buttonsY}
          label="Stop"
          tone="stop"
          size={0.02}
          onClick={vrMap.stop}
        />
        {blocked && <PanelButton x={0.07} y={buttonsY} label="Retry" onClick={vrMap.retry} />}
        <PanelButton
          x={-0.09}
          y={buttonsY - 0.04}
          label="Save position"
          size={0.012}
          disabled={!robot}
          onClick={() => vrMap.savePosition(waypoints)}
        />
        {selectedWaypoint && (
          <PanelButton
            x={0.06}
            y={buttonsY - 0.04}
            label="Delete waypoint"
            size={0.012}
            onClick={() => vrMap.deleteWaypoint(selectedWaypoint)}
          />
        )}
      </group>
    </group>
  )
}
