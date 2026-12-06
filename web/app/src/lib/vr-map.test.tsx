import { act, createElement, useRef, type RefObject } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { NavWaypoint } from "./lidar-map"
import {
  formatEta,
  MIN_FREEZE_MS,
  gotoMessage,
  headingOnTable,
  mapToTable,
  nextWaypointName,
  resolvePick,
  stepHold,
  tableToMap,
  useVrMap,
  type MapView,
  type VrMap,
} from "./vr-map"
import type { NavPreviewReply, VrNavMessage } from "./vr-side-sockets"

// AxolVRClient runs in R3F's frame loop. Drive it by hand: capture its frame
// callback and hand it a fake XR session.
const frameCallbacks: (() => void)[] = []
const fakeGl = {
  xr: {
    getSession: () => null as unknown,
    getFrame: () => null as unknown,
    getReferenceSpace: () => null as unknown,
  },
}
vi.mock("@react-three/fiber", () => ({
  useThree: () => ({ gl: fakeGl }),
  useFrame: (cb: () => void) => {
    frameCallbacks.push(cb)
  },
}))

const { AxolVRClient } = await import("@almond/axol-vr-client")

const WAYPOINTS: NavWaypoint[] = [
  { name: "bench", x: 2, y: 1, yaw: 0 },
  { name: "door", x: -3, y: 4, yaw: 1.2 },
]

describe("table placement", () => {
  const view: MapView = { cx: 1, cy: -2, up: 0.6, scale: 20 }

  it("round-trips map points through the table", () => {
    for (const [x, y] of [
      [1, -2],
      [3, 0],
      [-4.5, 7.25],
    ]) {
      const [tx, tz] = mapToTable(view, x, y)
      const [mx, my] = tableToMap(view, tx, tz)
      expect(mx).toBeCloseTo(x, 9)
      expect(my).toBeCloseTo(y, 9)
    }
  })

  it("puts the map centre at the table centre and `up` away from the operator", () => {
    const [cx, cz] = mapToTable(view, 1, -2)
    expect(Math.hypot(cx, cz)).toBe(0)
    // 2 m along `up` is 10 cm away from the operator (-Z) at 1:20.
    const [tx, tz] = mapToTable(view, 1 + 2 * Math.cos(0.6), -2 + 2 * Math.sin(0.6))
    expect(tx).toBeCloseTo(0, 9)
    expect(tz).toBeCloseTo(-0.1, 9)
    // 2 m to the left of `up` is 10 cm to the operator's left (-X).
    const [lx, lz] = mapToTable(view, 1 - 2 * Math.sin(0.6), -2 + 2 * Math.cos(0.6))
    expect(lx).toBeCloseTo(-0.1, 9)
    expect(lz).toBeCloseTo(0, 9)
    expect(headingOnTable(view, 0.6)).toBe(0)
  })
})

describe("picking", () => {
  it("picks the nearest waypoint within the radius, else the spot", () => {
    expect(resolvePick(2.2, 1.1, WAYPOINTS, 0.4)).toEqual({
      kind: "waypoint",
      name: "bench",
      x: 2,
      y: 1,
    })
    expect(resolvePick(0, 0, WAYPOINTS, 0.4)).toEqual({ kind: "spot", x: 0, y: 0 })
  })

  it("drives to a waypoint by name and to a spot by position", () => {
    expect(gotoMessage({ kind: "waypoint", name: "bench", x: 2, y: 1 })).toEqual({
      type: "nav-goto",
      targets: [{ waypoint: "bench" }],
      loop: false,
    })
    expect(gotoMessage({ kind: "spot", x: 1.5, y: -0.5 })).toEqual({
      type: "nav-goto",
      targets: [{ x: 1.5, y: -0.5 }],
      loop: false,
    })
  })

  it("names a saved position after the first free number", () => {
    expect(nextWaypointName([])).toBe("Waypoint 1")
    expect(nextWaypointName([{ name: "Waypoint 1" }, { name: "Waypoint 3" }])).toBe("Waypoint 2")
  })

  it("says how long a drive takes", () => {
    expect(formatEta(0)).toBe("")
    expect(formatEta(20.4)).toBe("about 20 s")
    expect(formatEta(240)).toBe("about 4 min")
  })
})

describe("stepHold", () => {
  it("tells a short press from a long one", () => {
    const s = { downAt: null, fired: false }
    expect(stepHold(s, true, 0)).toBe(null)
    expect(stepHold(s, true, 300)).toBe(null)
    expect(stepHold(s, false, 350)).toBe("short")
    expect(stepHold(s, true, 1000)).toBe(null)
    expect(stepHold(s, true, 1600)).toBe("long")
    expect(stepHold(s, true, 2500)).toBe(null)
    expect(stepHold(s, false, 2600)).toBe(null)
    expect(stepHold(s, false, 2700)).toBe(null)
  })
})

describe("useVrMap", () => {
  let root: Root
  let sent: VrNavMessage[]
  const probe: { map: VrMap | null } = { map: null }

  function Probe({ preview, available }: { preview: NavPreviewReply | null; available: boolean }) {
    probe.map = useVrMap((m) => sent.push(m), preview, available)
    return null
  }
  const render = (preview: NavPreviewReply | null = null, available = true) =>
    act(async () => root.render(<Probe preview={preview} available={available} />))

  beforeEach(() => {
    ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    vi.useFakeTimers()
    sent = []
    probe.map = null
    root = createRoot(document.createElement("div"))
  })
  afterEach(async () => {
    await act(async () => root.unmount())
    vi.useRealTimers()
  })

  it("freezes arm tracking while the map is open", async () => {
    await render()
    const m = () => probe.map!
    expect(m().open).toBe(false)
    expect(m().frozenRef.current).toBe(false)

    // The freeze is in the ref before React re-renders, so the very next
    // XR frame sends no pose.
    act(() => m().setOpen(true))
    expect(m().frozenRef.current).toBe(true)
    expect(m().open).toBe(true)
    expect(m().reengageHintUntil).toBe(null)

    vi.advanceTimersByTime(MIN_FREEZE_MS)
    act(() => m().toggle())
    expect(m().frozenRef.current).toBe(false)
    expect(m().open).toBe(false)
    expect(m().openRef.current).toBe(false)
    // Closing asks for both grips.
    expect(m().reengageHintUntil).toBeGreaterThan(Date.now())
  })

  it("stays frozen until the host has disengaged the arms after a quick open and close", async () => {
    await render()
    act(() => probe.map!.setOpen(true))
    vi.advanceTimersByTime(200)
    act(() => probe.map!.setOpen(false))
    expect(probe.map!.open).toBe(false)
    expect(probe.map!.frozenRef.current).toBe(true)
    vi.advanceTimersByTime(MIN_FREEZE_MS - 200)
    expect(probe.map!.frozenRef.current).toBe(false)
    expect(MIN_FREEZE_MS).toBeGreaterThan(500)
  })

  it("closes, and unfreezes, when the map goes away", async () => {
    await render()
    act(() => probe.map!.setOpen(true))
    await render(null, false)
    expect(probe.map!.open).toBe(false)
    vi.advanceTimersByTime(MIN_FREEZE_MS)
    expect(probe.map!.frozenRef.current).toBe(false)
  })

  it("unfreezes when it unmounts", async () => {
    await render()
    act(() => probe.map!.setOpen(true))
    const ref = probe.map!.frozenRef
    await act(async () => root.unmount())
    expect(ref.current).toBe(false)
    root = createRoot(document.createElement("div"))
  })

  it("previews a picked spot, then Go sends nav-goto", async () => {
    await render()
    act(() => probe.map!.setOpen(true))
    act(() => probe.map!.pick(resolvePick(1.5, -0.5, WAYPOINTS, 0.4)))
    expect(sent).toEqual([{ type: "nav-preview", seq: 1, target: { x: 1.5, y: -0.5 } }])
    expect(probe.map!.preview).toBe(null)

    // A reply to an older pick is ignored, the matching one is shown.
    const reply = (seq: number): NavPreviewReply => ({
      type: "nav-preview",
      seq,
      ok: true,
      path: [
        [0, 0],
        [1.5, -0.5],
      ],
      length: 1.6,
      eta: 4,
      message: null,
    })
    await render(reply(0))
    expect(probe.map!.preview).toBe(null)
    await render(reply(1))
    expect(probe.map!.preview?.length).toBe(1.6)

    act(() => probe.map!.go())
    expect(sent[1]).toEqual({ type: "nav-goto", targets: [{ x: 1.5, y: -0.5 }], loop: false })
  })

  it("Go on a picked waypoint drives to it by name", async () => {
    await render()
    act(() => probe.map!.pick(resolvePick(-2.9, 4.1, WAYPOINTS, 0.4)))
    act(() => probe.map!.go())
    expect(sent).toEqual([
      { type: "nav-preview", seq: 1, target: { waypoint: "door" } },
      { type: "nav-goto", targets: [{ waypoint: "door" }], loop: false },
    ])
  })

  it("Go does nothing without a selection", async () => {
    await render()
    act(() => probe.map!.go())
    expect(sent).toEqual([])
  })

  it("sends Stop, Retry, Save position and Delete waypoint", async () => {
    await render()
    act(() => probe.map!.pick(resolvePick(2, 1, WAYPOINTS, 0.4)))
    act(() => probe.map!.stop())
    act(() => probe.map!.retry())
    act(() => probe.map!.savePosition(WAYPOINTS))
    act(() => probe.map!.deleteWaypoint("bench"))
    expect(sent.slice(1)).toEqual([
      { type: "nav-stop" },
      { type: "nav-retry" },
      { type: "nav-save-waypoint", name: "Waypoint 1" },
      { type: "nav-delete-waypoint", name: "bench" },
    ])
    // Deleting the selected waypoint drops the selection.
    expect(probe.map!.selection).toBe(null)
  })
})

describe("AxolVRClient pause", () => {
  class FakeSocket {
    static OPEN = 1
    readyState = 1
    bufferedAmount = 0
    onmessage: ((e: MessageEvent) => void) | null = null
    sent: string[] = []
    send(data: string) {
      this.sent.push(data)
    }
    addEventListener() {}
  }

  const pose = {
    transform: {
      position: { x: 0, y: 1, z: 0 },
      orientation: { x: 0, y: 0, z: 0, w: 1 },
      matrix: new Float32Array(16),
    },
  }
  const source = (handedness: string) => ({
    handedness,
    targetRaySpace: {},
    gamepad: {
      buttons: Array.from({ length: 6 }, () => ({ pressed: false, value: 0 })),
      axes: [0, 0, 0, 0],
    },
    profiles: [],
  })

  let root: Root
  beforeEach(() => {
    ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    vi.stubGlobal("WebSocket", FakeSocket)
    frameCallbacks.length = 0
    const session = { inputSources: [source("left"), source("right")] }
    const frame = { getPose: () => pose, body: { get: () => ({}) } }
    fakeGl.xr.getSession = () => session
    fakeGl.xr.getFrame = () => frame
    fakeGl.xr.getReferenceSpace = () => ({})
    root = createRoot(document.createElement("div"))
  })
  afterEach(async () => {
    await act(async () => root.unmount())
    vi.unstubAllGlobals()
  })

  it("sends no pose while the map is open, and resumes after", async () => {
    const ws = new FakeSocket()
    const wsRef = { current: ws as unknown as WebSocket }
    const paused: { ref: RefObject<boolean> | null } = { ref: null }
    function Host() {
      const pausedRef = useRef(false)
      paused.ref = pausedRef
      return createElement(AxolVRClient, { wsRef, pausedRef })
    }
    await act(async () => root.render(<Host />))
    const tick = () => frameCallbacks[frameCallbacks.length - 1]()

    // First frame attaches the listener; the host then announces its pose config.
    tick()
    ws.onmessage!({
      data: JSON.stringify({ type: "pose_mode", value: "relative" }),
    } as MessageEvent)
    ws.onmessage!({
      data: JSON.stringify({ type: "pose_source_kind", value: null }),
    } as MessageEvent)
    const poses = () => ws.sent.filter((s) => JSON.parse(s).l_ee !== undefined).length

    tick()
    expect(poses()).toBe(1)

    paused.ref!.current = true
    tick()
    tick()
    expect(poses()).toBe(1)

    paused.ref!.current = false
    tick()
    expect(poses()).toBe(2)
  })
})
