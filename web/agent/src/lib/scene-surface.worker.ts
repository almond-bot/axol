/**
 * The scene's surface fit in a worker thread (`lib/scene-surface-worker.ts`
 * starts it): a {@link SurfaceModel} fed by the page's messages, fitting
 * new chunks first and neighbours' refits when nothing new waits, and
 * posting results back in batches of about 8 ms of work.
 */
import { SurfaceModel, type SurfaceJob, type SurfaceResult } from "@/lib/scene-surface"

export type SurfaceWorkerRequest =
  | { type: "put"; job: SurfaceJob }
  | { type: "remove"; key: string }
  | { type: "clear" }

export interface SurfaceWorkerReply {
  type: "results"
  results: SurfaceResult[]
}

const scope = self as unknown as {
  onmessage: ((e: MessageEvent<SurfaceWorkerRequest>) => void) | null
  postMessage(message: SurfaceWorkerReply, transfer: Transferable[]): void
}

const model = new SurfaceModel()
let scheduled = false

function run() {
  scheduled = false
  const results = model.take(8, true)
  if (results.length) {
    const transfer: Transferable[] = []
    for (const r of results) transfer.push(r.normals.buffer, r.rgb.buffer, r.gradients.buffer)
    scope.postMessage({ type: "results", results }, transfer)
  }
  if (model.pending) schedule()
}

function schedule() {
  if (scheduled) return
  scheduled = true
  setTimeout(run, 0)
}

scope.onmessage = (e) => {
  const msg = e.data
  if (msg.type === "put") model.put(msg.job)
  else if (msg.type === "remove") model.remove(msg.key)
  else if (msg.type === "clear") model.clear()
  if (model.pending) schedule()
}
