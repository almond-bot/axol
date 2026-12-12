import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import {
  CameraVideoFeeds,
  CloudVideo,
  MATCH_WAIT_MS,
  MAX_MISSES,
  MISS_COOLDOWN_MS,
  RING_FRAMES,
  RTP_PERIOD_S,
  rtpDiff,
  type FrameSource,
  type VideoFeed,
  type VideoImage,
} from "./cloud-video"

/** A fake camera video: `show(cap)` reports a frame exposed at `cap` (s). */
function rig(options: { stamped?: boolean } = {}) {
  const stamped = options.stamped ?? true
  const clock = { t: 0 }
  const feeds = new CameraVideoFeeds()
  const shows = new Map<string, (cap: number) => void>()
  const open: VideoImage[] = []
  const closed: number[] = []
  let n = 0
  const make = (cap: number): VideoImage & { cap: number; id: number } => {
    const id = ++n
    const img = { cap, id, width: 1920, height: 1200, close: () => closed.push(id) }
    open.push(img)
    return img
  }
  const source: FrameSource = (feed, onFrame) => {
    shows.set(feed.name, (cap) => {
      const rtp = Math.round(cap * 90000) % 2 ** 32
      onFrame(stamped ? rtp : undefined, async () => make(cap))
    })
    return () => shows.delete(feed.name)
  }
  const video = new CloudVideo({
    feeds,
    source,
    now: () => clock.t,
    clone: async (img) => ({ ...(img as object), close: () => {} }) as VideoImage,
  })
  const feed: VideoFeed = { name: "overhead", stream: {} as MediaStream, leftHalf: true }
  feeds.set([feed])
  const show = async (cap: number) => {
    clock.t += 33
    shows.get("overhead")?.(cap)
    await Promise.resolve()
    await Promise.resolve()
  }
  return { video, feeds, show, clock, closed, shows }
}

/** A time late in a long uptime, so the RTP clock has wrapped. */
const T0 = RTP_PERIOD_S * 2 + 100

beforeEach(() => vi.useFakeTimers())
afterEach(() => vi.useRealTimers())

describe("rtpDiff", () => {
  it("measures across the RTP clock's wrap", () => {
    expect(rtpDiff(T0 % RTP_PERIOD_S, T0)).toBeCloseTo(0, 6)
    expect(rtpDiff(0.01, RTP_PERIOD_S - 0.01)).toBeCloseTo(0.02, 6)
    expect(rtpDiff(RTP_PERIOD_S - 0.01, 0.01)).toBeCloseTo(-0.02, 6)
  })
})

describe("CloudVideo", () => {
  it("is ready once the video's timestamps agree with the clouds", async () => {
    const { video, show, shows } = rig()
    const changes: string[][] = []
    video.subscribe(() => changes.push(video.slots()))
    expect(video.slots()).toEqual([])
    // A cloud with a lens starts the camera's video.
    video.saw("overhead", T0)
    expect(shows.has("overhead")).toBe(true)
    await show(T0 - 0.05)
    expect(video.slots()).toEqual(["overhead"])
    expect(changes).toEqual([["overhead"]])
    // Timestamps far from the clouds' aren't capture times.
    const far = rig()
    far.video.saw("overhead", T0)
    await far.show(T0 + 300)
    expect(far.video.slots()).toEqual([])
  })

  it("is never ready without timestamps or without the camera's video", async () => {
    const plain = rig({ stamped: false })
    plain.video.saw("overhead", T0)
    await plain.show(T0)
    expect(plain.video.slots()).toEqual([])
    const { video } = rig()
    video.saw("left_arm", T0)
    expect(video.slots()).toEqual([])
  })

  it("gives a cloud the frame of its exposure, or the one next to it", async () => {
    const { video, show } = rig()
    video.saw("overhead", T0)
    for (let i = 0; i < 4; i++) await show(T0 + i / 30)
    // Exposed with the third frame.
    const a = (await video.match("overhead", T0 + 2 / 30)) as unknown as { cap: number }
    expect(a.cap).toBeCloseTo(T0 + 2 / 30, 6)
    // A depth exposure between two streamed frames (60 Hz vs 30 Hz).
    const b = (await video.match("overhead", T0 + 2 / 30 + 1 / 60)) as unknown as { cap: number }
    expect(Math.abs(b.cap - (T0 + 2 / 30 + 1 / 60))).toBeLessThan(0.02)
  })

  it("waits for a frame that hasn't come yet", async () => {
    const { video, show } = rig()
    video.saw("overhead", T0)
    await show(T0)
    const pending = video.match("overhead", T0 + 0.1)
    await show(T0 + 1 / 30)
    await show(T0 + 0.1)
    const got = (await pending) as unknown as { cap: number }
    expect(got.cap).toBeCloseTo(T0 + 0.1, 6)
  })

  it("misses when no frame is near, and goes back to images after a few", async () => {
    const { video, show, clock } = rig()
    video.saw("overhead", T0)
    await show(T0)
    expect(video.slots()).toEqual(["overhead"])
    // Long gone from the ring.
    for (let i = 1; i <= RING_FRAMES + 2; i++) await show(T0 + i / 30)
    expect(await video.match("overhead", T0 - 1)).toBeNull()
    // The frame never comes.
    const late = video.match("overhead", T0 + 5)
    vi.advanceTimersByTime(MATCH_WAIT_MS + 1)
    expect(await late).toBeNull()
    expect(video.slots()).toEqual(["overhead"])
    expect(await video.match("overhead", T0 - 2)).toBeNull()
    expect(MAX_MISSES).toBe(3)
    expect(video.slots()).toEqual([])
    // Ready again after the cool-down.
    clock.t += MISS_COOLDOWN_MS
    video.saw("overhead", T0 + 1)
    await show(T0 + 1)
    expect(video.slots()).toEqual(["overhead"])
  })

  it("keeps a few frames and frees the rest", async () => {
    const { video, show, closed } = rig()
    video.saw("overhead", T0)
    for (let i = 0; i < RING_FRAMES + 5; i++) await show(T0 + i / 30)
    expect(closed.length).toBe(5)
    // Frames before a match aren't needed again.
    await video.match("overhead", T0 + 12 / 30)
    expect(closed.length).toBe(12)
    video.dispose()
    expect(closed.length).toBe(RING_FRAMES + 5)
  })

  it("stops the camera's video when its feed goes away", async () => {
    const { video, show, feeds, shows } = rig()
    video.saw("overhead", T0)
    await show(T0)
    expect(video.slots()).toEqual(["overhead"])
    feeds.set([])
    expect(shows.has("overhead")).toBe(false)
    expect(video.slots()).toEqual([])
    expect(await video.match("overhead", T0)).toBeNull()
  })
})
