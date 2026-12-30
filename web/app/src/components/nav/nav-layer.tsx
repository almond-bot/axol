/**
 * Navigation drawn on the lidar map in the 3D view: waypoint pins with a
 * heading arrow and a name, the planned path while driving, a dashed
 * preview before driving, the spot being placed, a red marker where the
 * robot is blocked, and the viewpoints of a tour of the map being updated
 * with the route through those still to visit. It also takes the clicks and
 * drags of the tools: place a
 * spot and drag its heading, drag a pin to move it, drag its arrow to turn
 * it.
 *
 * Lives in the map frame (Z up, floor at z = 0): put it inside the group
 * that carries the map. All state comes from a {@link NavLayerInput}
 * (`useNavController`).
 */
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react"
import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber"
import { Html, Line } from "@react-three/drei"
import { type Group, type Mesh, Vector3 } from "three"
import { type LidarMap } from "@/lib/lidar-map"
import { type NavStatus, type NavTour } from "@/lib/nav-protocol"
import { dragHeading, type NavDraft } from "@/lib/nav-ui"
import { type NavLayerInput } from "./use-nav-controller"

const NAV_COLOR = "#34d399"
const WAYPOINT_COLOR = "#7dd3fc"
const SELECTED_COLOR = "#f8fafc"
const DRAFT_COLOR = "#fbbf24"
const BLOCKED_COLOR = "#f87171"
const TOUR_COLORS = { todo: "#c4b5fd", done: NAV_COLOR, skipped: "#94a3b8" } as const
// Pointer travel (px) that makes a press a drag rather than a click.
const CLICK_SLOP = 5
const Z = 0.03

type Controls = { enabled: boolean; target?: Vector3; update?: () => void }

interface PinDrag {
  name: string
  mode: "move" | "turn"
  x: number
  y: number
  yaw: number
  /** Screen position of the press, to tell a click from a drag. */
  sx: number
  sy: number
  moved: boolean
}

function pathPoints(flat: number[], z = Z): Vector3[] {
  const points: Vector3[] = []
  for (let i = 0; i + 1 < flat.length; i += 2) points.push(new Vector3(flat[i], flat[i + 1], z))
  return points
}

/** A heading arrow: a cone pointing along +x of its group. */
function Arrow({ color, length = 0.32 }: { color: string; length?: number }) {
  return (
    <>
      <mesh position={[length / 2, 0, 0]} rotation={[0, 0, -Math.PI / 2]} renderOrder={6}>
        <cylinderGeometry args={[0.015, 0.015, length, 8]} />
        <meshBasicMaterial color={color} depthTest={false} />
      </mesh>
      <mesh position={[length, 0, 0]} rotation={[0, 0, -Math.PI / 2]} renderOrder={6}>
        <coneGeometry args={[0.06, 0.14, 12]} />
        <meshBasicMaterial color={color} depthTest={false} />
      </mesh>
    </>
  )
}

function Pin({
  x,
  y,
  yaw,
  color,
  label,
  selected,
  onPress,
  onTurn,
}: {
  x: number
  y: number
  yaw: number
  color: string
  label: string
  selected: boolean
  onPress?: (e: ThreeEvent<PointerEvent>) => void
  /** Press on the arrow tip, to turn the pin. */
  onTurn?: (e: ThreeEvent<PointerEvent>) => void
}) {
  return (
    <group position={[x, y, Z]} rotation={[0, 0, yaw]}>
      <mesh renderOrder={5} onPointerDown={onPress}>
        <circleGeometry args={[selected ? 0.16 : 0.12, 28]} />
        <meshBasicMaterial color={color} depthTest={false} transparent opacity={0.85} />
      </mesh>
      {selected && (
        <mesh renderOrder={5}>
          <ringGeometry args={[0.19, 0.24, 32]} />
          <meshBasicMaterial color={SELECTED_COLOR} depthTest={false} transparent opacity={0.9} />
        </mesh>
      )}
      <Arrow color={color} />
      {onTurn && (
        <mesh position={[0.4, 0, 0]} renderOrder={7} onPointerDown={onTurn}>
          <sphereGeometry args={[0.07, 16, 12]} />
          <meshBasicMaterial color={SELECTED_COLOR} depthTest={false} />
        </mesh>
      )}
      <Html
        center
        position={[0, 0, 0.3]}
        // Below the controls that float over the map.
        zIndexRange={[10, 0]}
        style={{ pointerEvents: "none" }}
      >
        <span
          className={
            selected
              ? "rounded bg-white/90 px-1.5 py-0.5 font-mono text-[0.65rem] whitespace-nowrap text-black"
              : "rounded bg-black/65 px-1.5 py-0.5 font-mono text-[0.6rem] whitespace-nowrap text-sky-200"
          }
        >
          {label}
        </span>
      </Html>
    </group>
  )
}

/** A tour's viewpoints, numbered in driving order, and the route through
 * those still to visit. */
function TourMarks({ tour }: { tour: NavTour }) {
  const going = tour.state === "driving" || tour.state === "planning"
  const route = useMemo(() => {
    if (!going) return []
    return tour.viewpoints
      .slice(tour.next ?? 0)
      .filter((v) => v.state === "todo")
      .map((v) => new Vector3(v.x, v.y, Z))
  }, [tour, going])
  return (
    <>
      {route.length > 1 && (
        <Line
          points={route}
          color={TOUR_COLORS.todo}
          lineWidth={2}
          dashed
          dashSize={0.2}
          gapSize={0.12}
          depthTest={false}
          renderOrder={4}
        />
      )}
      {tour.viewpoints.map((v, i) => (
        <group key={i} position={[v.x, v.y, Z]}>
          <mesh renderOrder={5}>
            <ringGeometry args={[0.08, 0.13, 24]} />
            <meshBasicMaterial
              color={TOUR_COLORS[v.state]}
              depthTest={false}
              transparent
              opacity={0.9}
            />
          </mesh>
          <Html
            center
            position={[0, 0, 0.25]}
            zIndexRange={[10, 0]}
            style={{ pointerEvents: "none" }}
          >
            <span className="rounded bg-black/65 px-1 py-0.5 font-mono text-[0.6rem] text-violet-200">
              {i + 1}
            </span>
          </Html>
        </group>
      ))}
    </>
  )
}

/** Red rings that pulse where the robot is blocked. */
function BlockedMarker({ x, y }: { x: number; y: number }) {
  const ring = useRef<Mesh>(null)
  useFrame((three) => {
    const m = ring.current
    if (!m) return
    const t = three.clock.getElapsedTime()
    const s = 1 + 0.35 * (0.5 + 0.5 * Math.sin(t * 4))
    m.scale.set(s, s, 1)
    three.invalidate()
  })
  return (
    <group position={[x, y, Z + 0.01]}>
      <mesh ref={ring} renderOrder={8}>
        <ringGeometry args={[0.18, 0.26, 32]} />
        <meshBasicMaterial color={BLOCKED_COLOR} depthTest={false} transparent opacity={0.9} />
      </mesh>
      <mesh renderOrder={8}>
        <circleGeometry args={[0.07, 16]} />
        <meshBasicMaterial color={BLOCKED_COLOR} depthTest={false} />
      </mesh>
    </group>
  )
}

export function NavLayer({ map, input }: { map: LidarMap; input: NavLayerInput }) {
  const subscribe = useCallback((listener: () => void) => map.subscribe(listener), [map])
  const nav: NavStatus | null = useSyncExternalStore(subscribe, () => map.nav)
  const invalidate = useThree((s) => s.invalidate)
  const get = useThree((s) => s.get)
  const root = useRef<Group>(null)
  // The pin being dragged: a ref for the handlers, state for drawing it.
  const dragRef = useRef<PinDrag | null>(null)
  const [drag, setDragView] = useState<PinDrag | null>(null)
  // The press that placed a spot, and the spot so far, while its heading is dragged.
  const placing = useRef<{ x: number; y: number } | null>(null)
  // A press with no tool on: a click there is Go here, a drag turns the view.
  const pressed = useRef<{ x: number; y: number; sx: number; sy: number } | null>(null)
  const placed = useRef<NavDraft | null>(null)
  const latest = useRef(input)
  useEffect(() => {
    latest.current = input
  })
  const { tool, selected, draft, previewPath, route, editable, focus } = input
  useEffect(() => invalidate(), [nav, input, drag, invalidate])

  const setDrag = useCallback((d: PinDrag | null) => {
    dragRef.current = d
    setDragView(d)
  }, [])

  const place = useCallback((d: NavDraft, done: boolean) => {
    placed.current = done ? null : d
    latest.current.onPlace(d, done)
  }, [])

  const setControls = useCallback(
    (enabled: boolean) => {
      const controls = get().controls as unknown as Controls | null
      if (controls) controls.enabled = enabled
    },
    [get]
  )

  const local = useCallback((e: ThreeEvent<PointerEvent>) => {
    const g = root.current
    const p = e.point.clone()
    return g ? g.worldToLocal(p) : p
  }, [])

  // Fly the view to a waypoint picked in the list. Moving the orbit centre
  // off the robot also stops the view following it.
  const flown = useRef(0)
  useEffect(() => {
    const g = root.current
    if (!focus || focus.seq === flown.current || !g) return
    flown.current = focus.seq
    const three = get()
    const controls = three.controls as unknown as Controls | null
    if (!controls?.target) return
    g.updateWorldMatrix(true, false)
    const world = g.localToWorld(new Vector3(focus.x, focus.y, 0))
    const delta = world.clone().sub(controls.target)
    three.camera.position.add(delta)
    controls.target.copy(world)
    controls.update?.()
    three.invalidate()
  }, [focus, get])

  /** End a pin drag or a placement. Safe to call twice. */
  const release = useCallback(
    (final?: { x: number; y: number }) => {
      const d = dragRef.current
      if (d) {
        setDrag(null)
        setControls(true)
        if (d.moved) latest.current.onMoveWaypoint(d.name, d.x, d.y, d.yaw)
        else if (d.mode === "move") latest.current.onSelect(d.name)
        return
      }
      const start = placing.current
      if (!start) return
      placing.current = null
      setControls(true)
      const yaw = (final ? dragHeading(start, final) : null) ?? placed.current?.yaw ?? null
      place({ ...start, yaw }, true)
    },
    [setDrag, setControls, place]
  )

  // A release outside the canvas still ends the drag.
  useEffect(() => {
    const up = () => {
      release()
      pressed.current = null
    }
    window.addEventListener("pointerup", up)
    return () => window.removeEventListener("pointerup", up)
  }, [release])

  const pressPin = (name: string, mode: PinDrag["mode"]) => (e: ThreeEvent<PointerEvent>) => {
    if (tool !== "select" || e.button !== 0) return
    e.stopPropagation()
    const wp = nav?.waypoints.find((w) => w.name === name)
    if (!wp) return
    if (!editable) {
      input.onSelect(name)
      return
    }
    setControls(false)
    setDrag({
      name,
      mode,
      x: wp.x,
      y: wp.y,
      yaw: wp.yaw,
      sx: e.nativeEvent.clientX,
      sy: e.nativeEvent.clientY,
      moved: false,
    })
  }

  const onPlaneDown = (e: ThreeEvent<PointerEvent>) => {
    if (tool === "select" && e.button === 0 && !dragRef.current && input.clickGo) {
      const p = local(e)
      pressed.current = { x: p.x, y: p.y, sx: e.nativeEvent.clientX, sy: e.nativeEvent.clientY }
      return
    }
    if (tool === "select" || e.button !== 0 || dragRef.current) return
    e.stopPropagation()
    setControls(false)
    const p = local(e)
    placing.current = { x: p.x, y: p.y }
    place({ x: p.x, y: p.y, yaw: null }, false)
  }

  const onPlaneMove = (e: ThreeEvent<PointerEvent>) => {
    const d = dragRef.current
    if (d) {
      const p = local(e)
      const far =
        Math.hypot(e.nativeEvent.clientX - d.sx, e.nativeEvent.clientY - d.sy) > CLICK_SLOP
      if (!d.moved && !far) return
      if (d.mode === "move") setDrag({ ...d, x: p.x, y: p.y, moved: true })
      else setDrag({ ...d, yaw: Math.atan2(p.y - d.y, p.x - d.x), moved: true })
      return
    }
    const start = placing.current
    if (!start) return
    const yaw = dragHeading(start, local(e))
    if (yaw !== null) place({ ...start, yaw }, false)
  }

  const onPlaneUp = (e: ThreeEvent<PointerEvent>) => {
    const press = pressed.current
    pressed.current = null
    if (press && !dragRef.current && !placing.current) {
      const still =
        Math.hypot(e.nativeEvent.clientX - press.sx, e.nativeEvent.clientY - press.sy) <= CLICK_SLOP
      if (still && latest.current.clickGo) latest.current.onClickGo(press.x, press.y)
      return
    }
    if (!dragRef.current && !placing.current) return
    const p = local(e)
    release({ x: p.x, y: p.y })
  }

  const active = Boolean(nav?.goal)
  const livePath = useMemo(() => (active ? pathPoints(nav?.path ?? []) : []), [active, nav?.path])
  const preview = useMemo(() => pathPoints(previewPath, Z + 0.005), [previewPath])
  const goal = livePath.length > 0 ? livePath[livePath.length - 1] : null
  const blocked = nav?.state === "blocked" ? nav.blockedAt : null

  return (
    <group ref={root}>
      {livePath.length > 1 && (
        <Line points={livePath} color={NAV_COLOR} lineWidth={3} depthTest={false} renderOrder={5} />
      )}
      {goal && (
        <mesh position={goal} renderOrder={5}>
          <ringGeometry args={[0.12, 0.18, 32]} />
          <meshBasicMaterial color={NAV_COLOR} depthTest={false} transparent opacity={0.9} />
        </mesh>
      )}
      {preview.length > 1 && (
        <Line
          points={preview}
          color={DRAFT_COLOR}
          lineWidth={2.5}
          dashed
          dashSize={0.15}
          gapSize={0.1}
          depthTest={false}
          renderOrder={5}
        />
      )}
      {nav?.waypoints.map((w) => {
        const moving = drag?.name === w.name ? drag : null
        const order = route.indexOf(w.name)
        const label = order >= 0 ? `${order + 1}. ${w.name}` : w.name
        const isSelected = w.name === selected
        return (
          <Pin
            key={w.name}
            x={moving?.x ?? w.x}
            y={moving?.y ?? w.y}
            yaw={moving?.yaw ?? w.yaw}
            color={isSelected ? SELECTED_COLOR : WAYPOINT_COLOR}
            label={label}
            selected={isSelected}
            onPress={pressPin(w.name, "move")}
            onTurn={
              isSelected && editable && tool === "select" ? pressPin(w.name, "turn") : undefined
            }
          />
        )
      })}
      {draft && (
        <group position={[draft.x, draft.y, Z]} rotation={[0, 0, draft.yaw ?? 0]}>
          <mesh renderOrder={6}>
            <ringGeometry args={[0.12, 0.18, 32]} />
            <meshBasicMaterial color={DRAFT_COLOR} depthTest={false} transparent opacity={0.95} />
          </mesh>
          {draft.yaw !== null && <Arrow color={DRAFT_COLOR} />}
        </group>
      )}
      {nav?.tour && nav.tour.viewpoints.length > 0 && <TourMarks tour={nav.tour} />}
      {blocked && <BlockedMarker x={blocked[0]} y={blocked[1]} />}
      {/* Takes the tools' presses and the drags; invisible. */}
      <mesh
        position={[0, 0, 0]}
        onPointerDown={onPlaneDown}
        onPointerMove={onPlaneMove}
        onPointerUp={onPlaneUp}
      >
        <planeGeometry args={[400, 400]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>
    </group>
  )
}
