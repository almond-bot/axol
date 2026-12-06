import { act, type RefObject } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { permutationStep } from "./vr-scene-lod"
import {
  blockKeyOf,
  parseNavExtras,
  parseNavPreviewReply,
  parseSceneAnnounce,
  sideSocketUrl,
  useSceneAnnounce,
  useVrSideSockets,
  VrSceneBuffer,
  type VrSideSockets,
} from "./vr-side-sockets"
import { parseSceneChunk, SCENE_FLAG_DELETE_CHUNK, SCENE_FLAG_REPLACE_ALL } from "./scene-protocol"

/** An SCN1 chunk (see scene-protocol.ts). */
function chunk({
  epoch = 1,
  flags = 0,
  c = [0, 0, 0],
  lod = 0,
  cells = [] as number[],
}: {
  epoch?: number
  flags?: number
  c?: number[]
  lod?: number
  cells?: number[]
} = {}): ArrayBuffer {
  const n = cells.length
  const buf = new ArrayBuffer(28 + 7 * n)
  const v = new DataView(buf)
  v.setUint32(0, 0x314e4353, true)
  v.setUint32(4, epoch, true)
  v.setUint32(8, flags, true)
  v.setInt16(12, c[0], true)
  v.setInt16(14, c[1], true)
  v.setInt16(16, c[2], true)
  v.setUint8(18, lod)
  v.setUint32(20, 1, true)
  v.setUint32(24, n, true)
  cells.forEach((idx, i) => {
    v.setUint16(28 + 2 * i, idx, true)
    v.setUint8(28 + 2 * n + 3 * i, 255)
    v.setUint16(28 + 5 * n + 2 * i, 7, true)
  })
  return buf
}

const apply = (scene: VrSceneBuffer, buf: ArrayBuffer) => scene.apply(parseSceneChunk(buf)!)

describe("announce", () => {
  it("reads the scene announce and ignores anything else", () => {
    expect(
      parseSceneAnnounce({
        type: "scene",
        value: { scene: "/scene/ws", lidar: "/lidar/ws", nav: true },
      })
    ).toEqual({ scene: "/scene/ws", lidar: "/lidar/ws", nav: true })
    expect(parseSceneAnnounce({ type: "scene", value: { scene: null, lidar: null } })).toEqual({
      scene: null,
      lidar: null,
      nav: false,
    })
    expect(parseSceneAnnounce({ type: "scene", value: { scene: "http://evil" } })?.scene).toBe(null)
    expect(parseSceneAnnounce({ type: "settings", value: {} })).toBe(null)
    expect(parseSceneAnnounce(null)).toBe(null)
  })

  it("builds side socket URLs on the VR port", () => {
    expect(sideSocketUrl("robot.local", "/scene/ws", "lod=1")).toBe(
      "wss://robot.local:8000/scene/ws?lod=1"
    )
    expect(sideSocketUrl("https://box.ts.net", "/lidar/ws", "map=1")).toBe(
      "wss://box.ts.net:443/lidar/ws?map=1"
    )
  })
})

describe("nav protocol (local copy)", () => {
  it("reads the 3.5 status additions", () => {
    expect(
      parseNavExtras({
        queue: [{ name: "bench", x: 1, y: 2 }, { name: null, x: 3, y: 4 }, { x: "bad" }],
        loop: true,
        stop: 1,
        eta: 12.5,
        blockedAt: [0.5, 0.25],
        waited: 3,
        localization: { state: "ok", match: 0.8 },
      })
    ).toEqual({
      queue: [
        { name: "bench", x: 1, y: 2 },
        { name: null, x: 3, y: 4 },
      ],
      loop: true,
      stop: 1,
      eta: 12.5,
      blockedAt: [0.5, 0.25],
      waited: 3,
      localization: { state: "ok", match: 0.8 },
    })
    // An older server's nav status has none of them.
    expect(parseNavExtras({ state: "idle" })).toEqual({
      queue: [],
      loop: false,
      stop: 0,
      eta: null,
      blockedAt: null,
      waited: null,
      localization: { state: "searching", match: null },
    })
    expect(parseNavExtras(null)).toBe(null)
  })

  it("reads a preview reply", () => {
    expect(
      parseNavPreviewReply({
        type: "nav-preview",
        seq: 3,
        ok: false,
        message: "No path to that spot.",
      })
    ).toEqual({
      type: "nav-preview",
      seq: 3,
      ok: false,
      path: [],
      length: 0,
      eta: 0,
      message: "No path to that spot.",
    })
    expect(parseNavPreviewReply({ type: "nav-preview" })).toBe(null)
  })
})

describe("VrSceneBuffer", () => {
  it("groups chunks into blocks of 4x4x4 and marks them dirty", () => {
    const s = new VrSceneBuffer()
    apply(s, chunk({ c: [0, 0, 0], cells: [0, 1, 2] }))
    apply(s, chunk({ c: [3, 3, 3], cells: [5] }))
    apply(s, chunk({ c: [-1, 0, 4], cells: [5, 6] }))
    expect(s.total).toBe(6)
    expect(blockKeyOf(3, 3, 3)).toBe("0,0,0")
    expect(blockKeyOf(-1, 0, 4)).toBe("-1,0,1")
    expect([...s.blocks.keys()].sort()).toEqual(["-1,0,1", "0,0,0"])
    expect(s.blockCount("0,0,0")).toBe(4)
    expect([...s.dirty].sort()).toEqual(["-1,0,1", "0,0,0"])
    // Block centre: 4 chunks x 32 cells x 2 cm = 2.56 m per side.
    expect(s.blockCenter("0,0,0")).toEqual([1.28, 1.28, 1.28])
  })

  it("replaces a chunk, deletes one, and clears on a new epoch", () => {
    const s = new VrSceneBuffer()
    apply(s, chunk({ c: [0, 0, 0], cells: [0, 1, 2] }))
    apply(s, chunk({ c: [0, 0, 0], cells: [9] }))
    expect(s.total).toBe(1)
    apply(s, chunk({ c: [1, 0, 0], cells: [3] }))
    apply(s, chunk({ c: [1, 0, 0], flags: SCENE_FLAG_DELETE_CHUNK }))
    expect(s.total).toBe(1)
    apply(s, chunk({ epoch: 2, c: [5, 5, 5], cells: [1] }))
    expect(s.epoch).toBe(2)
    expect([...s.chunks.keys()]).toEqual(["5,5,5"])
    apply(s, chunk({ epoch: 2, flags: SCENE_FLAG_REPLACE_ALL | SCENE_FLAG_DELETE_CHUNK }))
    expect(s.total).toBe(0)
    expect(s.chunks.size).toBe(0)
  })

  it("builds a block whose every prefix spreads over its points", () => {
    const s = new VrSceneBuffer()
    const cells = Array.from({ length: 1000 }, (_, i) => i)
    apply(s, chunk({ c: [0, 0, 0], cells }))
    const b = s.buildBlock("0,0,0", permutationStep)!
    expect(b.count).toBe(1000)
    // All points present once.
    const xs = new Set<number>()
    for (let i = 0; i < 1000; i++)
      xs.add(
        Math.round(b.positions[i * 3] * 1000) * 100000 + Math.round(b.positions[i * 3 + 1] * 1000)
      )
    expect(xs.size).toBe(1000)
    // White in sRGB is white in linear.
    expect(b.colors[0]).toBeCloseTo(1)
    // The first 100 points reach the last row of cells (y index 31 = 0.63 m).
    let maxY = 0
    for (let i = 0; i < 100; i++) maxY = Math.max(maxY, b.positions[i * 3 + 1])
    expect(maxY).toBeGreaterThan(0.5)
    expect(s.buildBlock("9,9,9", permutationStep)).toBe(null)
  })
})

class FakeWebSocket {
  static CONNECTING = 0
  static OPEN = 1
  static instances: FakeWebSocket[] = []
  readyState = 1
  binaryType = ""
  url: string
  sent: string[] = []
  listeners: ((e: MessageEvent) => void)[] = []
  onopen: (() => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  onmessage: ((e: MessageEvent) => void) | null = null
  closed = false
  constructor(url: string) {
    this.url = url
    FakeWebSocket.instances.push(this)
  }
  send(data: string) {
    this.sent.push(data)
  }
  close() {
    this.closed = true
    this.onclose?.()
  }
  addEventListener(_: string, fn: (e: MessageEvent) => void) {
    this.listeners.push(fn)
  }
  removeEventListener(_: string, fn: (e: MessageEvent) => void) {
    this.listeners = this.listeners.filter((f) => f !== fn)
  }
}

describe("useVrSideSockets", () => {
  let root: Root
  const probe: { side: VrSideSockets | null } = { side: null }
  function Probe(props: { hostname: string; scenePath: string | null; lidarPath: string | null }) {
    probe.side = useVrSideSockets(props)
    return null
  }

  beforeEach(() => {
    ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    vi.useFakeTimers()
    FakeWebSocket.instances = []
    vi.stubGlobal("WebSocket", FakeWebSocket)
    root = createRoot(document.createElement("div"))
  })
  afterEach(async () => {
    await act(async () => root.unmount())
    vi.unstubAllGlobals()
    vi.useRealTimers()
  })

  it("opens nothing without an announce (a robot with no lidar or depth cameras)", async () => {
    await act(async () =>
      root.render(<Probe hostname="robot.local" scenePath={null} lidarPath={null} />)
    )
    expect(FakeWebSocket.instances).toEqual([])
    // Sending is harmless.
    probe.side!.sendNav({ type: "nav-stop" })
    probe.side!.sendScene({ type: "reset" })
    expect(probe.side!.mapStatus).toBe(null)
    expect(probe.side!.sceneStatus).toBe(null)
  })

  it("opens both sockets on the VR port and carries nav requests", async () => {
    await act(async () =>
      root.render(<Probe hostname="robot.local" scenePath="/scene/ws" lidarPath="/lidar/ws" />)
    )
    const urls = FakeWebSocket.instances.map((w) => w.url).sort()
    expect(urls).toEqual([
      "wss://robot.local:8000/lidar/ws?map=1&points=4000",
      "wss://robot.local:8000/scene/ws?lod=1",
    ])
    const lidar = FakeWebSocket.instances.find((w) => w.url.includes("lidar"))!
    const scene = FakeWebSocket.instances.find((w) => w.url.includes("scene"))!
    act(() => {
      lidar.onopen!()
      scene.onopen!()
    })
    probe.side!.sendNav({ type: "nav-goto", targets: [{ waypoint: "bench" }], loop: false })
    expect(JSON.parse(lidar.sent[0])).toEqual({
      type: "nav-goto",
      targets: [{ waypoint: "bench" }],
      loop: false,
    })

    // Status with a saved map and nav.
    act(() =>
      lidar.onmessage!({
        data: JSON.stringify({
          type: "status",
          state: "streaming",
          map: { source: "office", state: "ok", nav: { state: "idle", waypoints: [], eta: 3 } },
        }),
      } as MessageEvent)
    )
    expect(probe.side!.mapStatus?.source).toBe("office")
    expect(probe.side!.navExtras?.eta).toBe(3)

    // A scene chunk lands in the buffer.
    act(() => scene.onmessage!({ data: chunk({ cells: [1, 2] }) } as MessageEvent))
    expect(probe.side!.scene.total).toBe(2)

    // Turning the scene off closes its socket and drops the scene.
    await act(async () =>
      root.render(<Probe hostname="robot.local" scenePath={null} lidarPath="/lidar/ws" />)
    )
    expect(scene.closed).toBe(true)
    expect(lidar.closed).toBe(false)
    expect(probe.side!.scene.total).toBe(0)
  })

  it("reconnects a dropped socket", async () => {
    await act(async () =>
      root.render(<Probe hostname="robot.local" scenePath={null} lidarPath="/lidar/ws" />)
    )
    expect(FakeWebSocket.instances).toHaveLength(1)
    act(() => FakeWebSocket.instances[0].onclose!())
    await act(async () => vi.advanceTimersByTime(2100))
    expect(FakeWebSocket.instances).toHaveLength(2)
  })
})

describe("useSceneAnnounce", () => {
  let root: Root
  const probe: { value: ReturnType<typeof useSceneAnnounce> | undefined } = { value: undefined }
  function Probe({ wsRef, connected }: { wsRef: RefObject<WebSocket | null>; connected: boolean }) {
    probe.value = useSceneAnnounce(wsRef, connected)
    return null
  }
  beforeEach(() => {
    ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    vi.stubGlobal("WebSocket", FakeWebSocket)
    root = createRoot(document.createElement("div"))
  })
  afterEach(async () => {
    await act(async () => root.unmount())
    vi.unstubAllGlobals()
  })

  it("asks for a replay, reads the announce, and forgets it on disconnect", async () => {
    const ws = new FakeWebSocket("wss://robot.local:8000/ws")
    const wsRef = { current: ws as unknown as WebSocket }
    await act(async () => root.render(<Probe wsRef={wsRef} connected />))
    expect(ws.sent.map((s) => JSON.parse(s))).toEqual([{ type: "session-config-request" }])
    expect(probe.value).toBe(null)
    act(() =>
      ws.listeners.forEach((fn) =>
        fn({
          data: JSON.stringify({
            type: "scene",
            value: { scene: "/scene/ws", lidar: null, nav: false },
          }),
        } as MessageEvent)
      )
    )
    expect(probe.value).toEqual({ scene: "/scene/ws", lidar: null, nav: false })
    await act(async () => root.render(<Probe wsRef={wsRef} connected={false} />))
    expect(probe.value).toBe(null)
    expect(ws.listeners).toHaveLength(0)
  })
})
