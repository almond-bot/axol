import { useEffect, useRef, useState, type MutableRefObject } from "react"
import type { AxolModel, GripperType, JellyDesign } from "@/lib/supervisor"
import { simSocketUrl, type AgentStatus } from "@/lib/agent-api"

/**
 * Follows the simulator for the Agent page over /api/agent/sim/ws: the joints
 * and base pose about 15 times a second, the world only when it changes.
 * Kept apart from the 3D view so the page loads three.js only when it draws.
 */

export type Rgb = [number, number, number]

export interface SimWall {
  start: [number, number]
  end: [number, number]
  height: number
  color: Rgb
}

export interface SimObject {
  name: string
  shape: "box"
  position: [number, number, number]
  size: [number, number, number]
  color: Rgb
  movable: boolean
}

export interface SimWorld {
  name: string
  description: string
  walls: SimWall[]
  objects: SimObject[]
  ceiling: number
  floor_color: Rgb
  robot_start: [number, number, number]
  source: string
}

export interface SimSnapshot {
  model: AxolModel
  gripper: GripperType
  jelly: JellyDesign
  urdf: string
  /** The base frame in the world: x, y, z (m) and yaw (rad). */
  base: [number, number, number, number]
  joints: Record<string, number>
  tips: Partial<Record<"left" | "right", [number, number, number]>>
  held: Partial<Record<"left" | "right", string | null>>
  carried: Record<string, [number, number, number]>
  worldVersion: number
  moving: boolean
  world?: SimWorld
}

export interface SimStream {
  connected: boolean
  status: AgentStatus["sim"] | null
  world: SimWorld | null
  robot: { model: AxolModel; gripper: GripperType; jelly: JellyDesign } | null
  held: SimSnapshot["held"]
  moving: boolean
  latest: MutableRefObject<SimSnapshot | null>
}

/** Follow the simulator over its WebSocket while `enabled`. */
export function useSimStream(enabled: boolean): SimStream {
  const latest = useRef<SimSnapshot | null>(null)
  const [connected, setConnected] = useState(false)
  const [status, setStatus] = useState<AgentStatus["sim"] | null>(null)
  const [world, setWorld] = useState<SimWorld | null>(null)
  const [robot, setRobot] = useState<SimStream["robot"]>(null)
  const [held, setHeld] = useState<SimSnapshot["held"]>({})
  const [moving, setMoving] = useState(false)

  useEffect(() => {
    if (!enabled) return
    let ws: WebSocket | null = null
    let retry: ReturnType<typeof setTimeout> | undefined
    let closed = false
    const robotKey = { current: "" }
    const heldKey = { current: "" }
    const connect = () => {
      ws = new WebSocket(simSocketUrl())
      ws.onopen = () => setConnected(true)
      ws.onmessage = (ev) => {
        let msg: { type: string; status?: AgentStatus["sim"] } & Partial<SimSnapshot>
        try {
          msg = JSON.parse(ev.data as string)
        } catch {
          return
        }
        if (msg.type === "status") {
          setStatus(msg.status ?? null)
          latest.current = null
          return
        }
        if (msg.type !== "snapshot") return
        const snap = msg as unknown as SimSnapshot
        latest.current = snap
        setStatus((s) =>
          s && s.running
            ? s
            : { ...(s ?? ({} as AgentStatus["sim"])), running: true, starting: false }
        )
        if (snap.world) setWorld(snap.world)
        const key = `${snap.model}/${snap.gripper}/${snap.jelly}`
        if (key !== robotKey.current) {
          robotKey.current = key
          setRobot({ model: snap.model, gripper: snap.gripper, jelly: snap.jelly })
        }
        const h = JSON.stringify(snap.held ?? {})
        if (h !== heldKey.current) {
          heldKey.current = h
          setHeld(snap.held ?? {})
        }
        setMoving(Boolean(snap.moving))
      }
      ws.onclose = () => {
        setConnected(false)
        if (!closed) retry = setTimeout(connect, 1500)
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(retry)
      ws?.close()
    }
  }, [enabled])

  return { connected, status, world, robot, held, moving, latest }
}
