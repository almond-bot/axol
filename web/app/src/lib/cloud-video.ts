/**
 * Coloring the live point clouds from the camera videos the page already
 * plays, so the clouds need no JPEG (`lib/scene-clouds.ts`).
 *
 * The robot stamps each video frame's RTP timestamp with the frame's sensor
 * exposure time (host `perf_counter` seconds times 90 kHz, modulo 2^32:
 * `almond_axol/video/video.py`), and each cloud carries the exposure time of
 * its depth (`t`, the same clock). `requestVideoFrameCallback` hands the
 * page each video frame's `rtpTimestamp`, so {@link CloudVideo} keeps the
 * last few frames of each camera (one eye, as an `ImageBitmap`) and gives a
 * cloud the frame of its own exposure. Depth and video both come from the
 * camera's 60 Hz exposures; the video keeps every other one, so a match is
 * the same exposure or the one next to it (17 ms apart).
 *
 * A camera can be colored from its video ({@link CloudVideo.slots}) only
 * while all of this holds, and the page asks the robot for frames without
 * JPEGs only for those cameras:
 *
 * - the page plays the camera's video ({@link cameraVideoFeeds}, filled by
 *   `useCameraFeeds`), and its frames keep coming;
 * - the browser gives each frame's `rtpTimestamp`, and it agrees with the
 *   clouds' capture times (a stream without capture times does not);
 * - the last few clouds found their frames. A camera that misses
 *   {@link MAX_MISSES} in a row goes back to JPEGs for {@link MISS_COOLDOWN_MS}.
 *
 * A cloud without a JPEG that finds no frame is not drawn: the camera's
 * last cloud stays until a new one can be colored.
 */

/** A camera's video as the page plays it. `leftHalf`: a side-by-side
 * stereo track, the left eye in the left half. */
export interface VideoFeed {
  name: string
  stream: MediaStream
  leftHalf: boolean
}

/** A video frame (one eye) handed to the cloud renderer. */
export type VideoImage = ImageBitmap | { close(): void; width: number; height: number }

/**
 * A camera's frames as they are shown: each with its RTP timestamp (90 kHz,
 * undefined when the browser doesn't give it) and a way to copy it (only
 * valid during the call). Returns a stop function.
 */
export type FrameSource = (
  feed: VideoFeed,
  onFrame: (rtpTimestamp: number | undefined, grab: () => Promise<VideoImage>) => void
) => () => void

/** The RTP clock's period (s): 2^32 ticks at 90 kHz. */
export const RTP_PERIOD_S = 2 ** 32 / 90000
/** A cloud and a video frame further apart than this (s) don't match. */
export const MATCH_S = 0.02
/** How long a cloud waits for its video frame (ms). */
export const MATCH_WAIT_MS = 500
/** The most video frames kept per camera (400 ms at 30 frames a second). */
export const RING_FRAMES = 12
/** Clouds in a row without a frame before the camera goes back to JPEGs. */
export const MAX_MISSES = 3
export const MISS_COOLDOWN_MS = 10000
/** The newest video frame and the newest cloud further apart than this (s):
 * the video's timestamps aren't capture times. */
const PLAUSIBLE_S = 2
/** A camera whose video sent no frame for this long (ms) is not ready. */
const VIDEO_STALE_MS = 1000
/** A camera with no cloud with a lens for this long (ms) stops grabbing frames. */
const IDLE_MS = 5000

/** The camera videos the page plays, by camera slot. */
export class CameraVideoFeeds {
  private feeds = new Map<string, VideoFeed>()
  private listeners = new Set<() => void>()

  set(feeds: readonly VideoFeed[]) {
    const next = new Map(feeds.map((f) => [f.name, f]))
    const same =
      next.size === this.feeds.size &&
      [...next].every(([k, f]) => {
        const held = this.feeds.get(k)
        return held?.stream === f.stream && held.leftHalf === f.leftHalf
      })
    if (same) return
    this.feeds = next
    for (const listener of this.listeners) listener()
  }

  get(slot: string): VideoFeed | undefined {
    return this.feeds.get(slot)
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }
}

/** The page's camera videos (`useCameraFeeds` keeps them here). */
export const cameraVideoFeeds = new CameraVideoFeeds()

/** `a - b` on the RTP clock's circle, in (-P/2, P/2]. */
export function rtpDiff(a: number, b: number): number {
  const p = RTP_PERIOD_S
  const d = (((a - b) % p) + p) % p
  return d > p / 2 ? d - p : d
}

interface Frame {
  cap: number
  image: VideoImage
}

interface Waiter {
  t: number
  resolve: (image: VideoImage | null) => void
  timer: ReturnType<typeof setTimeout>
}

interface Camera {
  feed: VideoFeed | null
  stop: (() => void) | null
  frames: Frame[]
  waiters: Waiter[]
  /** The newest cloud's capture time, and when (ms) one with a lens came. */
  cloudT: number | null
  cloudAt: number
  /** When (ms) the last video frame came, and whether it had a timestamp. */
  frameAt: number
  stamped: boolean
  misses: number
  coolUntil: number
  /** Capture time of the last frame handed out: older ones aren't needed. */
  matched: number | null
}

export class CloudVideo {
  private cameras = new Map<string, Camera>()
  private ready: string[] = []
  private listeners = new Set<() => void>()
  private readonly feeds: CameraVideoFeeds
  private readonly source: FrameSource
  private readonly clone: (image: VideoImage) => Promise<VideoImage>
  private readonly now: () => number
  private readonly unsubscribe: () => void

  constructor(
    options: {
      feeds?: CameraVideoFeeds
      source?: FrameSource
      clone?: (image: VideoImage) => Promise<VideoImage>
      now?: () => number
    } = {}
  ) {
    this.feeds = options.feeds ?? cameraVideoFeeds
    this.source = options.source ?? videoElementSource
    this.clone = options.clone ?? ((image) => createImageBitmap(image as ImageBitmap))
    this.now = options.now ?? (() => performance.now())
    this.unsubscribe = this.feeds.subscribe(() => this.refeed())
  }

  /** A CloudVideo on the page's camera videos, or null when this browser
   * can't read video frames' timestamps (the clouds keep their JPEGs). */
  static forPage(): CloudVideo | null {
    if (typeof document === "undefined" || typeof createImageBitmap !== "function") return null
    if (typeof HTMLVideoElement === "undefined") return null
    if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) return null
    return new CloudVideo()
  }

  /** The cameras whose clouds can be colored from the video now, sorted. */
  slots(): string[] {
    return this.ready
  }

  /** Called when {@link slots} changes. */
  subscribe(listener: () => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  /** A cloud with a lens came from `slot`, captured at `t` (s, robot clock). */
  saw(slot: string, t: number) {
    const cam = this.camera(slot)
    cam.cloudT = t
    cam.cloudAt = this.now()
    if (!cam.stop) this.attach(slot, cam)
    this.update()
  }

  /**
   * The video frame of `slot` captured at `t` (one eye, for the caller to
   * close), or null when none is near it: the cloud isn't drawn.
   */
  match(slot: string, t: number): Promise<VideoImage | null> {
    const cam = this.cameras.get(slot)
    if (!cam || !cam.stop) return Promise.resolve(this.missed(slot))
    return new Promise((resolve) => {
      const waiter: Waiter = {
        t,
        resolve,
        timer: setTimeout(() => this.settle(slot, cam, waiter, true), MATCH_WAIT_MS),
      }
      cam.waiters.push(waiter)
      this.settle(slot, cam, waiter, false)
    })
  }

  dispose() {
    this.unsubscribe()
    for (const [slot, cam] of this.cameras) this.detach(slot, cam)
    this.cameras.clear()
    this.listeners.clear()
  }

  private camera(slot: string): Camera {
    let cam = this.cameras.get(slot)
    if (!cam) {
      cam = {
        feed: null,
        stop: null,
        frames: [],
        waiters: [],
        cloudT: null,
        cloudAt: -Infinity,
        frameAt: -Infinity,
        stamped: false,
        misses: 0,
        coolUntil: -Infinity,
        matched: null,
      }
      this.cameras.set(slot, cam)
    }
    return cam
  }

  private refeed() {
    for (const [slot, cam] of this.cameras) {
      if (this.feeds.get(slot) !== cam.feed) {
        this.detach(slot, cam)
        if (this.now() - cam.cloudAt <= IDLE_MS) this.attach(slot, cam)
      }
    }
    this.update()
  }

  private attach(slot: string, cam: Camera) {
    const feed = this.feeds.get(slot)
    if (!feed) return
    cam.feed = feed
    cam.stop = this.source(feed, (rtp, grab) => this.onFrame(slot, cam, rtp, grab))
  }

  private detach(_slot: string, cam: Camera) {
    cam.stop?.()
    cam.stop = null
    cam.feed = null
    cam.stamped = false
    cam.frameAt = -Infinity
    for (const f of cam.frames) f.image.close()
    cam.frames = []
    for (const w of [...cam.waiters]) this.finish(cam, w, null)
  }

  private onFrame(
    slot: string,
    cam: Camera,
    rtp: number | undefined,
    grab: () => Promise<VideoImage>
  ) {
    const now = this.now()
    cam.frameAt = now
    cam.stamped = typeof rtp === "number"
    if (now - cam.cloudAt > IDLE_MS) {
      // Nobody needs this camera's frames now.
      this.detach(slot, cam)
      this.update()
      return
    }
    if (!cam.stamped) {
      this.update()
      return
    }
    const cap = (rtp as number) / 90000
    // Older than the last frame handed out: no cloud will want it.
    if (cam.matched !== null && rtpDiff(cap, cam.matched) < -MATCH_S) return
    grab().then(
      (image) => {
        if (cam.stop === null) {
          image.close()
          return
        }
        cam.frames.push({ cap, image })
        cam.frames.sort((a, b) => rtpDiff(a.cap, b.cap))
        while (cam.frames.length > RING_FRAMES) cam.frames.shift()!.image.close()
        for (const w of [...cam.waiters]) this.settle(slot, cam, w, false)
        this.update()
      },
      () => {}
    )
  }

  /** Hand `w` its frame if it can be decided now (or on `timeout`, a miss). */
  private settle(slot: string, cam: Camera, w: Waiter, timeout: boolean) {
    if (!cam.waiters.includes(w)) return
    let best: Frame | null = null
    let bestD = Infinity
    let past = false
    for (const f of cam.frames) {
      const d = rtpDiff(f.cap, w.t)
      if (Math.abs(d) < bestD) {
        best = f
        bestD = Math.abs(d)
      }
      if (d >= 0) past = true
    }
    // Decide once a frame at or after the exposure is in, or on the timeout.
    if (!timeout && !past && bestD > 1e-3) return
    if (best && bestD <= MATCH_S) {
      cam.misses = 0
      cam.matched = best.cap
      // Frames before this one aren't needed by later clouds.
      while (cam.frames.length && rtpDiff(cam.frames[0].cap, best.cap) < -MATCH_S)
        cam.frames.shift()!.image.close()
      const chosen = best
      this.clone(chosen.image).then(
        (image) => this.finish(cam, w, image),
        () => this.finish(cam, w, null)
      )
      cam.waiters.splice(cam.waiters.indexOf(w), 1)
      clearTimeout(w.timer)
      return
    }
    this.finish(cam, w, this.missed(slot))
  }

  private finish(cam: Camera, w: Waiter, image: VideoImage | null) {
    const i = cam.waiters.indexOf(w)
    if (i >= 0) cam.waiters.splice(i, 1)
    clearTimeout(w.timer)
    w.resolve(image)
  }

  private missed(slot: string): null {
    const cam = this.camera(slot)
    cam.misses += 1
    if (cam.misses >= MAX_MISSES) {
      cam.misses = 0
      cam.coolUntil = this.now() + MISS_COOLDOWN_MS
    }
    this.update()
    return null
  }

  /** Work out {@link slots} again and tell the listeners when it changed. */
  private update() {
    const now = this.now()
    const ready: string[] = []
    for (const [slot, cam] of this.cameras) {
      if (!cam.stop || !cam.stamped || now - cam.frameAt > VIDEO_STALE_MS) continue
      if (now < cam.coolUntil || cam.cloudT === null) continue
      const newest = cam.frames[cam.frames.length - 1]
      if (!newest || Math.abs(rtpDiff(newest.cap, cam.cloudT)) > PLAUSIBLE_S) continue
      ready.push(slot)
    }
    ready.sort()
    if (ready.join() === this.ready.join()) return
    this.ready = ready
    for (const listener of this.listeners) listener()
  }
}

/**
 * Plays a camera's stream in a tiny, invisible `<video>` of its own and
 * reports each frame through `requestVideoFrameCallback`, copying one eye.
 */
export const videoElementSource: FrameSource = (feed, onFrame) => {
  const video = document.createElement("video")
  video.muted = true
  video.playsInline = true
  video.autoplay = true
  video.setAttribute("aria-hidden", "true")
  // In the page (some browsers skip frames of a video that isn't), but not seen.
  Object.assign(video.style, {
    position: "fixed",
    left: "0",
    top: "0",
    width: "2px",
    height: "2px",
    opacity: "0.01",
    pointerEvents: "none",
  })
  video.srcObject = feed.stream
  document.body.appendChild(video)
  void video.play().catch(() => {})
  let handle = 0
  let stopped = false
  const tick = (_now: number, meta: VideoFrameCallbackMetadata) => {
    if (stopped) return
    const w = video.videoWidth
    const h = video.videoHeight
    if (w > 0 && h > 0) {
      const eye = feed.leftHalf ? Math.floor(w / 2) : w
      // A copy taken during this call is of the frame it reports.
      onFrame(meta.rtpTimestamp, () => createImageBitmap(video, 0, 0, eye, h))
    }
    handle = video.requestVideoFrameCallback(tick)
  }
  handle = video.requestVideoFrameCallback(tick)
  return () => {
    stopped = true
    video.cancelVideoFrameCallback(handle)
    video.srcObject = null
    video.remove()
  }
}
