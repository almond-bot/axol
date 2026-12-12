import { describe, expect, it } from "vitest"
import type { CloudVideo } from "./cloud-video"
import { SceneCloud } from "./scene-cloud"
import { LiveClouds } from "./scene-clouds"
import { SurfaceModel } from "./scene-surface"
import {
  cameraPanelNotices,
  SceneStream,
  sceneStatusLine,
  PICK_TIMEOUT_MS,
  VIEW_MIN_INTERVAL_MS,
} from "./scene-stream"

class FakeSocket {
  binaryType: BinaryType = "blob"
  readyState = 0
  sent: unknown[] = []
  onopen: ((ev: Event) => unknown) | null = null
  onclose: ((ev: CloseEvent) => unknown) | null = null
  onerror: ((ev: Event) => unknown) | null = null
  onmessage: ((ev: MessageEvent) => unknown) | null = null
  send(data: string) {
    this.sent.push(JSON.parse(data))
  }
  close() {
    this.readyState = 3
    this.onclose?.({} as CloseEvent)
  }
  open() {
    this.readyState = 1
    this.onopen?.({} as Event)
  }
  message(data: unknown) {
    this.onmessage?.({ data } as MessageEvent)
  }
}

function harness(cloud = new SceneCloud(1000), clouds?: LiveClouds) {
  let now = 0
  const timers: { at: number; fn: () => void; id: number }[] = []
  let nextId = 1
  const sockets: FakeSocket[] = []
  const stream = new SceneStream({
    url: "ws://host/api/scene/ws",
    cloud,
    clouds,
    open: () => {
      const s = new FakeSocket()
      sockets.push(s)
      return s
    },
    now: () => now,
    setTimer: (fn, ms) => {
      const id = nextId++
      timers.push({ at: now + ms, fn, id })
      return id
    },
    clearTimer: (id) => {
      const i = timers.findIndex((t) => t.id === id)
      if (i >= 0) timers.splice(i, 1)
    },
  })
  const advance = (ms: number) => {
    now += ms
    for (;;) {
      const due = timers.filter((t) => t.at <= now).sort((a, b) => a.at - b.at)[0]
      if (!due) break
      timers.splice(timers.indexOf(due), 1)
      due.fn()
    }
  }
  return { stream, sockets, advance }
}

const status = (patch: Record<string, unknown> = {}) =>
  JSON.stringify({
    type: "status",
    state: "live",
    message: null,
    frame: "base",
    epoch: 1,
    voxels: 12000,
    pose: { source: "fixed", quality: "ok" },
    cameras: [{ slot: "overhead", name: "ZED X Mini", depth: true, state: "live", fps: 3 }],
    ...patch,
  })

function chunkBuffer(epoch: number, n: number, cx = 0): ArrayBuffer {
  const buf = new ArrayBuffer(28 + n * 7)
  const v = new DataView(buf)
  ;[0x53, 0x43, 0x4e, 0x31].forEach((b, i) => v.setUint8(i, b))
  v.setUint32(4, epoch, true)
  v.setInt16(12, cx, true)
  v.setUint32(20, 1, true)
  v.setUint32(24, n, true)
  for (let i = 0; i < n; i++) v.setUint16(28 + i * 2, i, true)
  return buf
}

describe("SceneStream", () => {
  it("routes chunks to the cloud and status to the snapshot", () => {
    const { stream, sockets } = harness()
    let changes = 0
    stream.subscribe(() => changes++)
    stream.start()
    expect(stream.getSnapshot().link).toBe("connecting")
    sockets[0].open()
    expect(sockets[0].binaryType).toBe("arraybuffer")
    sockets[0].message(chunkBuffer(4, 5))
    expect(stream.cloud.count).toBe(5)
    sockets[0].message(status())
    expect(stream.getSnapshot()).toMatchObject({ link: "open", status: { state: "live" } })
    const seen = changes
    // The same status again doesn't wake React.
    sockets[0].message(status())
    expect(changes).toBe(seen)
    sockets[0].message(
      JSON.stringify({
        type: "cameras",
        items: [{ slot: "overhead", m: Array(12).fill(0), fov: [90, 60] }],
      })
    )
    expect(stream.cameras).toHaveLength(1)
    expect(changes).toBe(seen)
  })

  it("sends a view only when it changes enough, a few times a second", () => {
    const { stream, sockets, advance } = harness()
    stream.start()
    stream.setView({ lod: 0, budget: 1000, focus: [0, 0, 0], fine: true })
    sockets[0].open()
    expect(sockets[0].sent).toEqual([
      {
        type: "view",
        lod: 0,
        budget: 1000,
        focus: [0, 0, 0],
        fine: true,
        live: false,
        clouds: false,
        views: false,
        video: [],
      },
    ])
    // A small move of the focus is not worth a message.
    stream.setView({ lod: 0, budget: 1000, focus: [0.1, 0, 0], fine: true })
    advance(1000)
    expect(sockets[0].sent).toHaveLength(1)
    // A real change waits out the interval, and only the latest goes.
    stream.setView({ lod: 1, budget: 1000, focus: [0, 0, 0], fine: true })
    expect(sockets[0].sent).toHaveLength(2)
    stream.setView({ lod: 0, budget: 1000, focus: [2, 0, 0], fine: true })
    stream.setView({ lod: 0, budget: 1000, focus: [3, 0, 0], fine: true })
    expect(sockets[0].sent).toHaveLength(2)
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent.at(-1)).toEqual({
      type: "view",
      lod: 0,
      budget: 1000,
      focus: [3, 0, 0],
      fine: true,
      live: false,
      clouds: false,
      views: false,
      video: [],
    })
    // Turning the fine level off is a change of its own.
    stream.setView({ lod: 0, budget: 1000, focus: [3, 0, 0], fine: false })
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent).toHaveLength(4)
    expect(sockets[0].sent.at(-1)).toMatchObject({ fine: false })
  })

  it("asks for the live view, and hands its messages to the live store", async () => {
    const { stream, sockets, advance } = harness()
    const taken: ArrayBuffer[] = []
    stream.live.accept = async (buf: ArrayBuffer) => {
      taken.push(buf)
    }
    stream.start()
    stream.setView({ lod: 0, budget: 1000, focus: [0, 0, 0], fine: true })
    sockets[0].open()
    stream.setView({ lod: 0, budget: 1000, focus: [0, 0, 0], fine: true, live: true })
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent.at(-1)).toMatchObject({ type: "view", live: true })
    const frame = new Uint8Array(80)
    frame.set([0x4c, 0x56, 0x46, 0x31]) // LVF1
    sockets[0].message(frame.buffer)
    sockets[0].message(chunkBuffer(1, 3))
    expect(taken).toHaveLength(1)
    expect(stream.cloud.count).toBe(3)
    // Stop drops the live view.
    stream.live.frame = {} as never
    stream.stop()
    expect(stream.live.frame).toBeNull()
  })

  it("asks for the point clouds, hands them to the cloud store, and drops them when off", async () => {
    const { stream, sockets, advance } = harness()
    const taken: ArrayBuffer[] = []
    stream.clouds.accept = async (buf: ArrayBuffer) => {
      taken.push(buf)
    }
    let cleared = 0
    const clear = stream.clouds.clear.bind(stream.clouds)
    stream.clouds.clear = () => {
      cleared++
      clear()
    }
    stream.start()
    sockets[0].open()
    const base = { lod: 0 as const, budget: 1000, focus: [0, 0, 0] as [number, number, number] }
    stream.setView({ ...base, fine: true, clouds: true })
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent.at(-1)).toMatchObject({ type: "view", clouds: true, live: false })
    const cloud = new Uint8Array(140)
    cloud.set([0x4c, 0x50, 0x43, 0x32]) // LPC2
    sockets[0].message(cloud.buffer)
    expect(taken).toHaveLength(1)
    // Once decoded, the cloud is acknowledged, so the robot sends the next.
    await Promise.resolve()
    await Promise.resolve()
    expect(sockets[0].sent.at(-1)).toEqual({ type: "ack", bytes: 140 })
    // The chunks' epoch reaches the clouds.
    sockets[0].message(chunkBuffer(5, 3))
    expect(stream.clouds.epoch).toBe(5)
    // Turned off, the clouds go at once.
    const before = cleared
    stream.setView({ ...base, fine: true, clouds: false })
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent.at(-1)).toMatchObject({ clouds: false })
    expect(cleared).toBe(before + 1)
  })

  it("names the cameras it colors from their video, and again when they change", () => {
    let slots: string[] = []
    const listeners: (() => void)[] = []
    const video = {
      slots: () => slots,
      subscribe: (fn: () => void) => {
        listeners.push(fn)
        return () => {}
      },
    } as unknown as CloudVideo
    const { stream, sockets, advance } = harness(undefined, new LiveClouds({ video }))
    stream.start()
    sockets[0].open()
    const base = { lod: 0 as const, budget: 1000, focus: [0, 0, 0] as [number, number, number] }
    stream.setView({ ...base, fine: true, clouds: true })
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent.at(-1)).toMatchObject({ clouds: true, video: [] })
    const sent = sockets[0].sent.length
    slots = ["left_arm", "overhead"]
    for (const fn of listeners) fn()
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent).toHaveLength(sent + 1)
    expect(sockets[0].sent.at(-1)).toMatchObject({ video: ["left_arm", "overhead"] })
    // No change, no message.
    for (const fn of listeners) fn()
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent).toHaveLength(sent + 1)
    // Without the clouds, no camera is named.
    stream.setView({ ...base, fine: true, clouds: false })
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent.at(-1)).toMatchObject({ clouds: false, video: [] })
  })

  it("asks for the earlier views, hands their messages over, and drops them when off", async () => {
    const { stream, sockets, advance } = harness()
    const taken: ArrayBuffer[] = []
    stream.views.accept = async (buf: ArrayBuffer) => {
      taken.push(buf)
    }
    let cleared = 0
    const clear = stream.views.clear.bind(stream.views)
    stream.views.clear = () => {
      cleared++
      clear()
    }
    stream.start()
    sockets[0].open()
    const base = { lod: 0 as const, budget: 1000, focus: [0, 0, 0] as [number, number, number] }
    stream.setView({ ...base, fine: true, views: true })
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent.at(-1)).toMatchObject({ type: "view", views: true })
    const view = new Uint8Array(140)
    view.set([0x43, 0x56, 0x57, 0x31]) // CVW1
    const update = new Uint8Array(20)
    update.set([0x43, 0x56, 0x55, 0x31]) // CVU1
    sockets[0].message(view.buffer)
    sockets[0].message(update.buffer)
    expect(taken).toHaveLength(2)
    // The chunks' epoch reaches the views.
    sockets[0].message(chunkBuffer(5, 3))
    expect(stream.views.epoch).toBe(5)
    // Turned off, the views go at once.
    const before = cleared
    stream.setView({ ...base, fine: true, views: false })
    advance(VIEW_MIN_INTERVAL_MS)
    expect(sockets[0].sent.at(-1)).toMatchObject({ views: false })
    expect(cleared).toBe(before + 1)
  })

  it("answers picks by sequence number, and gives up after a while", async () => {
    const { stream, sockets, advance } = harness()
    expect(await stream.pick([0, 0, 0], [1, 0, 0])).toBeNull()
    stream.start()
    sockets[0].open()
    const first = stream.pick([0, 0, 1], [1, 0, 0])
    const second = stream.pick([0, 0, 1], [0, 1, 0])
    expect(sockets[0].sent).toMatchObject([
      { type: "pick", seq: 1, origin: [0, 0, 1], dir: [1, 0, 0] },
      { type: "pick", seq: 2 },
    ])
    sockets[0].message(
      JSON.stringify({
        type: "pick",
        seq: 1,
        hit: { point: [1, 0, 1], normal: [-1, 0, 0] },
        T_torso_scene: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
      })
    )
    expect((await first)?.hit?.point).toEqual([1, 0, 1])
    advance(PICK_TIMEOUT_MS)
    expect(await second).toBeNull()
  })

  it("reports a host without the scene socket, and keeps trying", () => {
    const { stream, sockets, advance } = harness()
    stream.start()
    sockets[0].close()
    expect(stream.getSnapshot().link).toBe("connecting")
    advance(2000)
    sockets[1].close()
    expect(stream.getSnapshot().link).toBe("unavailable")
    advance(15000)
    expect(sockets).toHaveLength(3)
    sockets[2].open()
    expect(stream.getSnapshot().link).toBe("open")
  })

  it("refits the chunks next to new ones a little at a time", () => {
    const cloud = new SceneCloud(5000, undefined, new SurfaceModel())
    const { stream, sockets, advance } = harness(cloud)
    stream.start()
    sockets[0].open()
    sockets[0].message(chunkBuffer(1, 1024, 0))
    sockets[0].message(chunkBuffer(1, 1024, 1))
    expect(cloud.pendingRefits).toBe(1)
    advance(200)
    expect(cloud.pendingRefits).toBe(0)
    stream.stop()
  })

  it("sends reset and pause, and drops everything on stop", () => {
    const { stream, sockets } = harness()
    stream.start()
    sockets[0].open()
    sockets[0].message(chunkBuffer(1, 3))
    stream.reset()
    stream.pause(true)
    expect(sockets[0].sent).toEqual([{ type: "reset" }, { type: "pause", on: true }])
    stream.stop()
    expect(stream.cloud.count).toBe(0)
    expect(stream.getSnapshot()).toEqual({ link: "off", status: null })
    expect(sockets[0].readyState).toBe(3)
  })
})

describe("sceneStatusLine", () => {
  it("says what to do in each state", () => {
    expect(sceneStatusLine({ link: "unavailable", status: null }).tone).toBe("off")
    expect(sceneStatusLine({ link: "connecting", status: null }).tone).toBe("wait")
    const live = JSON.parse(status())
    expect(sceneStatusLine({ link: "open", status: live })).toEqual({
      text: "Live from 1 camera · 12 k points",
      tone: "ok",
    })
    expect(
      sceneStatusLine({
        link: "open",
        status: { ...live, pose: { source: "lidar", quality: "lost" } },
      }).text
    ).toBe("Robot lost on the map. Set its position.")
    expect(
      sceneStatusLine({
        link: "open",
        status: { ...live, state: "error", message: "Depth failed." },
      })
    ).toEqual({ text: "Depth failed.", tone: "bad" })
  })

  it("never calls a reconnecting camera live", () => {
    const cam = (slot: string, state: string) => ({
      slot,
      name: "ZED X Nano",
      depth: true,
      state,
      message: null,
      fps: 0,
      skipped: { moving: 0, stale: 0 },
    })
    const live = JSON.parse(status())
    const some = {
      ...live,
      cameras: [cam("overhead", "live"), cam("left_arm", "reconnecting")],
    }
    expect(sceneStatusLine({ link: "open", status: some })).toEqual({
      text: "Live from 1 camera · 1 reconnecting · 12 k points",
      tone: "wait",
    })
    const all = { ...live, cameras: [cam("overhead", "reconnecting"), cam("left_arm", "stalled")] }
    expect(sceneStatusLine({ link: "open", status: all })).toEqual({
      text: "Reconnecting the cameras…",
      tone: "wait",
    })
    // The server's line wins when it sends one.
    expect(
      sceneStatusLine({
        link: "open",
        status: { ...all, message: "This camera stopped sending images. Reconnecting." },
      }).text
    ).toBe("This camera stopped sending images. Reconnecting.")
  })
})

describe("cameraPanelNotices", () => {
  it("puts a line over each camera that sends no images", () => {
    const live = JSON.parse(status())
    const cams = [
      { slot: "overhead", state: "live", message: null },
      { slot: "left_arm", state: "reconnecting", message: "x" },
      { slot: "right_arm", state: "failed", message: "This camera can't reconnect." },
    ]
    expect(cameraPanelNotices({ ...live, cameras: cams })).toEqual({
      left_arm: "Reconnecting…",
      right_arm: "This camera can't reconnect.",
    })
    expect(cameraPanelNotices(null)).toEqual({})
  })
})
