/**
 * Runs the scene's surface fit (`lib/scene-surface.ts`) in a worker thread,
 * so a burst of chunks never holds up the page's frames. The cloud sends
 * each chunk's cells and gets the fitted surfaces back a few milliseconds
 * later. Where a worker can't start (tests, an old browser) or fails, the
 * fit runs in the page instead.
 */
import {
  SurfaceModel,
  type SurfaceFitter,
  type SurfaceJob,
  type SurfaceResult,
} from "@/lib/scene-surface"
import type { SurfaceWorkerReply, SurfaceWorkerRequest } from "@/lib/scene-surface.worker"

/** A {@link SurfaceFitter} backed by a worker, started on the first chunk. */
export class SurfaceWorker implements SurfaceFitter {
  onResults: ((results: SurfaceResult[]) => void) | null = null
  private worker: Worker | null = null
  /** What the worker holds, to hand to this thread if it fails. */
  private jobs = new Map<string, SurfaceJob>()
  /** This thread's fitter once the worker has failed. */
  private local: SurfaceModel | null = null
  private readonly start: () => Worker

  constructor(start: () => Worker) {
    this.start = start
  }

  get pending(): number {
    return this.local?.pending ?? 0
  }

  put(job: SurfaceJob) {
    if (this.local) return this.local.put(job)
    this.jobs.set(job.key, job)
    this.send({ type: "put", job })
  }

  remove(key: string) {
    if (this.local) return this.local.remove(key)
    if (this.jobs.delete(key)) this.send({ type: "remove", key })
  }

  clear() {
    if (this.local) return this.local.clear()
    this.jobs.clear()
    if (this.worker) this.send({ type: "clear" })
  }

  take(budgetMs: number, refits: boolean): SurfaceResult[] {
    return this.local ? this.local.take(budgetMs, refits) : []
  }

  dispose() {
    this.worker?.terminate()
    this.worker = null
    this.jobs.clear()
    this.local?.clear()
  }

  private send(msg: SurfaceWorkerRequest) {
    if (!this.worker) {
      let worker: Worker
      try {
        worker = this.start()
      } catch {
        this.fallBack()
        return
      }
      worker.onmessage = (e: MessageEvent<SurfaceWorkerReply>) => {
        if (e.data?.type === "results") this.onResults?.(e.data.results)
      }
      worker.onerror = () => this.fallBack()
      this.worker = worker
    }
    this.worker.postMessage(msg)
  }

  /** Fit in this thread from now on, starting with what the worker held. */
  private fallBack() {
    this.worker?.terminate()
    this.worker = null
    const local = new SurfaceModel()
    for (const job of this.jobs.values()) local.put(job)
    this.jobs.clear()
    this.local = local
  }
}

/** The fitter a cloud uses: a worker where the browser has them, else this thread. */
export function surfaceFitter(): SurfaceFitter {
  if (typeof Worker === "undefined") return new SurfaceModel()
  return new SurfaceWorker(
    () =>
      new Worker(new URL("./scene-surface.worker.ts", import.meta.url), {
        type: "module",
        name: "scene-surface",
      })
  )
}
