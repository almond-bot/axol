/**
 * Live link to the fused 3D scene (`/api/scene/ws`, see
 * `lib/scene-protocol.ts`).
 *
 * Chunks go straight into a {@link SceneCloud}, never through React: the 3D
 * layer reads the cloud from its render loop. What React does see changes
 * at most once a second: the server's status and whether the link is up.
 * Camera poses (2 Hz) stay on the stream object for the render loop too.
 *
 * The page tells the server what it wants with {@link SceneStream.setView}
 * (level of detail, point budget, where the view is looking, whether to
 * take the 1 cm cells near the grippers, and which live layers to take).
 * Calls are cheap: only a real change goes out, at most a few times a second.
 *
 * Live view messages (`lib/live-view.ts`) go into {@link SceneStream.live},
 * live point clouds (`lib/scene-clouds.ts`) into {@link SceneStream.clouds},
 * captured views (`lib/scene-views.ts`) into {@link SceneStream.views}.
 *
 * A host without the scene socket (an older one, or one with no depth
 * camera) refuses the connection. After two refusals in a row the link
 * reports `unavailable` and keeps trying, slowly, in case it appears.
 */
import { useEffect, useMemo, useSyncExternalStore } from "react"
import { wsBaseUrl } from "@/lib/supervisor"
import { PANEL_POINT_BUDGET, SceneCloud } from "@/lib/scene-cloud"
import { LiveView } from "@/lib/live-view"
import { LiveClouds, isCloudMessage } from "@/lib/scene-clouds"
import { CapturedViews, viewMessageKind } from "@/lib/scene-views"
import {
  cameraDown,
  isSceneChunk,
  parseSceneChunk,
  parseSceneMessage,
  type PickReply,
  type SceneCameraPose,
  type SceneClientMessage,
  type SceneLod,
  type SceneStatus,
  type SceneViewMessage,
} from "@/lib/scene-protocol"

export type SceneLink = "off" | "connecting" | "open" | "unavailable"

export interface SceneSnapshot {
  link: SceneLink
  status: SceneStatus | null
}

export interface SceneView {
  lod: SceneLod
  budget: number
  focus: [number, number, number]
  /** Take the 1 cm cells near the grippers where the server has them. */
  fine: boolean
  /** Take the live view: the head camera's newest depth frame. */
  live?: boolean
  /** Take the live point clouds: every depth camera's newest frame. */
  clouds?: boolean
  /** Take the captured views: camera-quality keyframes from the depth cameras. */
  views?: boolean
}

/** The least time between two view messages (ms). */
export const VIEW_MIN_INTERVAL_MS = 250
/** How far (m) the focus must move to be worth a new view message. */
export const VIEW_FOCUS_STEP = 0.25
/** How long a pick waits for the server's answer (ms). */
export const PICK_TIMEOUT_MS = 1500
// Refits of neighbouring chunks when the fit runs in this thread: this
// much work (ms) this often (ms).
const SETTLE_BUDGET_MS = 4
const SETTLE_EVERY_MS = 100
const RETRY_MS = 2000
const RETRY_UNAVAILABLE_MS = 15000

type SocketLike = Pick<WebSocket, "send" | "close" | "readyState"> & {
  binaryType: BinaryType
  onopen: ((ev: Event) => unknown) | null
  onclose: ((ev: CloseEvent) => unknown) | null
  onerror: ((ev: Event) => unknown) | null
  onmessage: ((ev: MessageEvent) => unknown) | null
}

export interface SceneStreamOptions {
  url: string
  cloud: SceneCloud
  /** Opens a socket (tests pass a fake). */
  open?: (url: string) => SocketLike
  live?: LiveView
  clouds?: LiveClouds
  views?: CapturedViews
  now?: () => number
  setTimer?: (fn: () => void, ms: number) => unknown
  clearTimer?: (handle: unknown) => void
}

const OPEN = 1

export class SceneStream {
  readonly cloud: SceneCloud
  /** Camera poses for the frusta, newest first. */
  cameras: SceneCameraPose[] = []
  /** Ticks when `cameras` changes. */
  camerasVersion = 0
  /** The newest live view setup and frame. */
  readonly live: LiveView
  /** Each depth camera's newest point cloud. */
  readonly clouds: LiveClouds
  /** The captured views. */
  readonly views: CapturedViews

  private snapshot: SceneSnapshot = { link: "off", status: null }
  private listeners = new Set<() => void>()
  private socket: SocketLike | null = null
  private running = false
  private failures = 0
  private retry: unknown = null
  private viewTimer: unknown = null
  private settleTimer: unknown = null
  private wanted: SceneView | null = null
  private sent: SceneView | null = null
  /** The cameras last named as colored from their video (joined). */
  private sentVideo = ""
  private sentAt = -Infinity
  private seq = 0
  private picks = new Map<number, { resolve: (r: PickReply | null) => void; timer: unknown }>()
  private readonly url: string
  private readonly openSocket: (url: string) => SocketLike
  private readonly now: () => number
  private readonly setTimer: (fn: () => void, ms: number) => unknown
  private readonly clearTimer: (handle: unknown) => void

  constructor(options: SceneStreamOptions) {
    this.url = options.url
    this.cloud = options.cloud
    this.live = options.live ?? new LiveView()
    this.clouds = options.clouds ?? new LiveClouds()
    this.views = options.views ?? new CapturedViews()
    this.openSocket = options.open ?? ((url) => new WebSocket(url) as SocketLike)
    this.now = options.now ?? (() => performance.now())
    this.setTimer = options.setTimer ?? ((fn, ms) => setTimeout(fn, ms))
    this.clearTimer =
      options.clearTimer ?? ((h) => clearTimeout(h as ReturnType<typeof setTimeout>))
    // The cameras the page can color from their video changed: tell the server.
    this.clouds.video?.subscribe(() => this.flushView())
  }

  /** The link and the server's status, for `useSyncExternalStore`. */
  getSnapshot = (): SceneSnapshot => this.snapshot

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  start() {
    if (this.running) return
    this.running = true
    this.connect()
  }

  stop() {
    this.running = false
    if (this.retry !== null) this.clearTimer(this.retry)
    if (this.viewTimer !== null) this.clearTimer(this.viewTimer)
    if (this.settleTimer !== null) this.clearTimer(this.settleTimer)
    this.retry = null
    this.viewTimer = null
    this.settleTimer = null
    const ws = this.socket
    this.socket = null
    if (ws) {
      ws.onclose = null
      ws.onmessage = null
      ws.close()
    }
    this.failPicks()
    this.sent = null
    this.cameras = []
    this.camerasVersion += 1
    this.cloud.dispose()
    this.live.clear()
    this.clouds.clear()
    this.views.clear()
    this.publish({ link: "off", status: null })
  }

  /** What the view wants. Sent when it changes enough, a few times a second at most. */
  setView(view: SceneView) {
    this.wanted = view
    this.cloud.setFocus(view.focus)
    this.flushView()
  }

  /**
   * Ask the server what a ray hits (scene frame). Resolves to null when the
   * link is down or no answer comes in time.
   */
  pick(origin: [number, number, number], dir: [number, number, number]): Promise<PickReply | null> {
    if (!this.isOpen()) return Promise.resolve(null)
    const seq = ++this.seq
    return new Promise((resolve) => {
      const timer = this.setTimer(() => {
        this.picks.delete(seq)
        resolve(null)
      }, PICK_TIMEOUT_MS)
      this.picks.set(seq, { resolve, timer })
      this.send({ type: "pick", seq, origin, dir })
    })
  }

  /** Clear the scene on the server (and here, as the replace-all arrives). */
  reset() {
    this.send({ type: "reset" })
  }

  /** Pause or resume building the scene. */
  pause(on: boolean) {
    this.send({ type: "pause", on })
  }

  /**
   * Where the surface fit runs in this thread, fit the chunks next to new
   * ones again a little at a time, so it never holds up a frame.
   */
  private scheduleSettle() {
    if (this.settleTimer !== null || !this.cloud.pendingRefits) return
    this.settleTimer = this.setTimer(() => {
      this.settleTimer = null
      if (!this.running) return
      this.cloud.settle(SETTLE_BUDGET_MS)
      this.scheduleSettle()
    }, SETTLE_EVERY_MS)
  }

  private isOpen() {
    return this.socket !== null && this.socket.readyState === OPEN
  }

  private send(message: SceneClientMessage) {
    if (this.isOpen()) this.socket!.send(JSON.stringify(message))
  }

  private publish(next: SceneSnapshot) {
    const prev = this.snapshot
    if (
      prev.link === next.link &&
      (prev.status === next.status || JSON.stringify(prev.status) === JSON.stringify(next.status))
    )
      return
    this.snapshot = next
    for (const listener of this.listeners) listener()
  }

  private flushView() {
    const want = this.wanted
    if (!want || !this.isOpen()) return
    const sent = this.sent
    const video = want.clouds ? (this.clouds.video?.slots() ?? []) : []
    if (
      sent &&
      video.join() === this.sentVideo &&
      sent.lod === want.lod &&
      sent.budget === want.budget &&
      sent.fine === want.fine &&
      Boolean(sent.live) === Boolean(want.live) &&
      Boolean(sent.clouds) === Boolean(want.clouds) &&
      Boolean(sent.views) === Boolean(want.views) &&
      Math.hypot(
        sent.focus[0] - want.focus[0],
        sent.focus[1] - want.focus[1],
        sent.focus[2] - want.focus[2]
      ) < VIEW_FOCUS_STEP
    )
      return
    const wait = this.sentAt + VIEW_MIN_INTERVAL_MS - this.now()
    if (wait > 0) {
      if (this.viewTimer === null)
        this.viewTimer = this.setTimer(() => {
          this.viewTimer = null
          this.flushView()
        }, wait)
      return
    }
    const message: SceneViewMessage = {
      type: "view",
      lod: want.lod,
      budget: Math.max(0, Math.round(want.budget)),
      focus: want.focus.map((v) => Math.round(v * 100) / 100) as [number, number, number],
      fine: want.fine,
      live: Boolean(want.live),
      clouds: Boolean(want.clouds),
      views: Boolean(want.views),
      video,
    }
    // Turned off, the views are dropped here too; turned on, the server
    // sends them all again.
    if (sent && Boolean(sent.views) && !want.views) this.views.clear()
    if (sent && Boolean(sent.clouds) && !want.clouds) this.clouds.clear()
    this.send(message)
    this.sent = { ...want }
    this.sentVideo = video.join()
    this.sentAt = this.now()
  }

  private failPicks() {
    for (const { resolve, timer } of this.picks.values()) {
      this.clearTimer(timer)
      resolve(null)
    }
    this.picks.clear()
  }

  private connect() {
    if (!this.running) return
    let opened = false
    const ws = this.openSocket(this.url)
    ws.binaryType = "arraybuffer"
    this.socket = ws
    if (this.snapshot.link !== "unavailable") this.publish({ ...this.snapshot, link: "connecting" })
    ws.onopen = () => {
      opened = true
      this.failures = 0
      this.sent = null
      this.sentAt = -Infinity
      // The server sends every view again on a new connection.
      this.views.clear()
      this.publish({ ...this.snapshot, link: "open" })
      this.flushView()
    }
    ws.onmessage = (event: MessageEvent) => this.receive(event.data)
    ws.onerror = () => ws.close()
    ws.onclose = () => {
      if (this.socket !== ws) return
      this.socket = null
      this.failPicks()
      if (!this.running) return
      if (!opened) this.failures += 1
      const unavailable = this.failures >= 2
      this.publish({
        link: unavailable ? "unavailable" : "connecting",
        status: opened ? null : this.snapshot.status,
      })
      this.retry = this.setTimer(
        () => {
          this.retry = null
          this.connect()
        },
        unavailable ? RETRY_UNAVAILABLE_MS : RETRY_MS
      )
    }
  }

  private receive(data: unknown) {
    if (data instanceof ArrayBuffer) {
      if (!isSceneChunk(data)) {
        if (viewMessageKind(data)) void this.views.accept(data)
        else if (isCloudMessage(data)) {
          // The ack paces the clouds to what the link and this page keep up with.
          const bytes = data.byteLength
          void this.clouds.accept(data).finally(() => this.send({ type: "ack", bytes }))
        } else void this.live.accept(data)
        return
      }
      const chunk = parseSceneChunk(data)
      if (chunk) {
        this.views.setEpoch(chunk.epoch)
        this.clouds.setEpoch(chunk.epoch)
        this.cloud.apply(chunk, this.snapshot.status?.voxel)
        this.scheduleSettle()
      }
      return
    }
    if (typeof data !== "string") return
    let raw: unknown
    try {
      raw = JSON.parse(data)
    } catch {
      return
    }
    const message = parseSceneMessage(raw)
    if (!message) return
    if (message.type === "status") {
      this.cloud.syncSession(message.sessionS)
      this.publish({ link: "open", status: message })
    } else if (message.type === "cameras") {
      this.cameras = message.items
      this.camerasVersion += 1
    } else if (message.type === "pick") {
      const waiting = this.picks.get(message.seq)
      if (!waiting) return
      this.picks.delete(message.seq)
      this.clearTimer(waiting.timer)
      waiting.resolve(message)
    }
  }
}

/** The scene socket on the control panel's port. */
export function sceneSocketUrl(): string {
  return `${wsBaseUrl()}/api/scene/ws`
}

/**
 * The scene stream while `enabled`. The cloud and stream live as long as
 * the component; turning it off drops the scene.
 */
export function useSceneStream(enabled: boolean, capacity = PANEL_POINT_BUDGET) {
  const stream = useMemo(
    () =>
      new SceneStream({
        url: sceneSocketUrl(),
        cloud: new SceneCloud(capacity, undefined, undefined, { mesh: true }),
      }),
    [capacity]
  )
  useEffect(() => {
    if (!enabled) return
    stream.start()
    return () => stream.stop()
  }, [enabled, stream])
  const snapshot = useSyncExternalStore(stream.subscribe, stream.getSnapshot)
  return { stream, cloud: stream.cloud, ...snapshot }
}

/** One short line about the scene for the operator, and how it reads. */
export function sceneStatusLine(snapshot: SceneSnapshot): {
  text: string
  tone: "ok" | "wait" | "bad" | "off"
} {
  const { link, status } = snapshot
  if (link === "off") return { text: "Scene off", tone: "off" }
  if (link === "unavailable") return { text: "This robot doesn't build a 3D scene.", tone: "off" }
  if (link === "connecting" || !status) return { text: "Connecting to the scene…", tone: "wait" }
  const depth = status.cameras.filter((c) => c.depth)
  switch (status.state) {
    case "off":
      return {
        text:
          status.message ??
          (depth.length
            ? "Start Teleop to build the scene."
            : "No depth camera. Assign the head camera in Settings, Cameras."),
        tone: "off",
      }
    case "starting":
      return { text: status.message ?? "Starting the depth cameras…", tone: "wait" }
    case "paused":
      return { text: status.message ?? "Scene paused.", tone: "wait" }
    case "error":
      return { text: status.message ?? "The scene stopped. Restart Teleop.", tone: "bad" }
    case "live": {
      if (status.pose.quality === "lost")
        return { text: status.message ?? "Robot lost on the map. Set its position.", tone: "bad" }
      if (status.pose.quality === "moving")
        return { text: status.message ?? "Waiting for the robot to stop.", tone: "wait" }
      const live = status.cameras.filter((c) => c.state === "live").length
      const down = status.cameras.filter(cameraDown).length
      if (down > 0 && live === 0)
        return { text: status.message ?? "Reconnecting the cameras…", tone: "wait" }
      const reconnecting = down > 0 ? ` · ${down} reconnecting` : ""
      return {
        text:
          status.message ??
          `Live from ${live} camera${live === 1 ? "" : "s"}${reconnecting} · ${formatVoxels(status.voxels)}`,
        tone: down > 0 ? "wait" : "ok",
      }
    }
  }
}

/**
 * A line to show over each camera's video while that camera sends no images,
 * by camera name: "Reconnecting…", or what to do when it can't reconnect.
 */
export function cameraPanelNotices(status: SceneStatus | null): Record<string, string> {
  const notices: Record<string, string> = {}
  for (const camera of status?.cameras ?? []) {
    if (!cameraDown(camera)) continue
    notices[camera.slot] =
      camera.state === "failed"
        ? (camera.message ?? "This camera can't reconnect.")
        : "Reconnecting…"
  }
  return notices
}

function formatVoxels(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} M points`
  if (n >= 1e3) return `${Math.round(n / 1e3)} k points`
  return `${n} points`
}
