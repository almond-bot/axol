import { describe, expect, it } from "vitest"
import type { SurfaceJob, SurfaceResult } from "./scene-surface"
import { SurfaceWorker } from "./scene-surface-worker"

class FakeWorker {
  onmessage: ((e: MessageEvent) => void) | null = null
  onerror: ((e: Event) => void) | null = null
  sent: unknown[] = []
  terminated = false
  postMessage(msg: unknown) {
    this.sent.push(msg)
  }
  terminate() {
    this.terminated = true
  }
}

const job = (key: string, cx: number, seq = 1): SurfaceJob => {
  const idx = new Uint16Array(64)
  idx.forEach((_, i) => (idx[i] = (i % 8) + 32 * Math.floor(i / 8)))
  return { key, seq, lod: 0, block: [cx, 0, 0], side: 32, idx, rgb: new Uint8Array(64 * 3) }
}

describe("SurfaceWorker", () => {
  it("starts the worker on the first chunk and passes its results on", () => {
    const workers: FakeWorker[] = []
    const link = new SurfaceWorker(() => {
      const w = new FakeWorker()
      workers.push(w)
      return w as unknown as Worker
    })
    const got: SurfaceResult[][] = []
    link.onResults = (r) => got.push(r)
    link.remove("x")
    link.clear()
    expect(workers).toHaveLength(0)
    link.put(job("a", 0))
    expect(workers).toHaveLength(1)
    expect(workers[0].sent).toEqual([{ type: "put", job: job("a", 0) }])
    expect(link.take(Infinity, true)).toEqual([])
    const results = [{ key: "a", seq: 1, count: 0 }] as unknown as SurfaceResult[]
    workers[0].onmessage!({ data: { type: "results", results } } as MessageEvent)
    expect(got).toEqual([results])
    link.dispose()
    expect(workers[0].terminated).toBe(true)
  })

  it("fits in this thread when the worker can't start", () => {
    const link = new SurfaceWorker(() => {
      throw new Error("no workers here")
    })
    link.put(job("a", 0))
    expect(link.pending).toBe(1)
    expect(link.take(Infinity, false).map((r) => r.key)).toEqual(["a"])
  })

  it("takes over the worker's chunks when it fails", () => {
    const w = new FakeWorker()
    const link = new SurfaceWorker(() => w as unknown as Worker)
    link.put(job("a", 0))
    link.put(job("b", 1))
    link.remove("b")
    link.put(job("c", 2, 7))
    w.onerror!(new Event("error"))
    expect(w.terminated).toBe(true)
    expect(
      link
        .take(Infinity, true)
        .map((r) => [r.key, r.seq])
        .sort()
    ).toEqual([
      ["a", 1],
      ["c", 7],
    ])
  })
})
