import { lazy, Suspense, useEffect, useRef, useState } from "react"
import { Hand, Loader2, Play, RotateCcw, Video, VideoOff } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Select, SelectOption } from "@/components/ui/select"
import { useToast } from "@/components/ui/toast"
import { agentApi, simCameraUrl, type AgentStatus, type WorldInfo } from "@/lib/agent-api"
import { cn } from "@/lib/utils"
import type { SimStream } from "./sim-stream"

// three.js is heavy: load the 3D view only when the panel shows it.
const SimScene = lazy(() => import("./sim-viewer").then((m) => ({ default: m.SimScene })))

const CAMERA_LABELS: Record<string, string> = {
  overhead: "Head camera",
  left_arm: "Left wrist camera",
  right_arm: "Right wrist camera",
}

/** One simulated camera, refreshed while it is on screen. A new frame
 *  replaces the old one only once it has loaded, so the tile never blinks. */
function CameraTile({ camera, fast }: { camera: string; fast: boolean }) {
  const [src, setSrc] = useState<string | null>(null)
  const [failed, setFailed] = useState(false)
  const fastRef = useRef(fast)
  useEffect(() => {
    fastRef.current = fast
  }, [fast])

  useEffect(() => {
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | undefined
    let tick = 0
    const next = () => {
      if (cancelled) return
      if (document.hidden) {
        timer = setTimeout(next, 1000)
        return
      }
      const url = simCameraUrl(camera, Date.now() + tick++)
      const img = new Image()
      img.onload = () => {
        if (cancelled) return
        setSrc(url)
        setFailed(false)
        timer = setTimeout(next, fastRef.current ? 400 : 2500)
      }
      img.onerror = () => {
        if (cancelled) return
        setFailed(true)
        timer = setTimeout(next, 3000)
      }
      img.src = url
    }
    next()
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [camera])

  return (
    <figure className="relative aspect-[16/10] min-w-0 overflow-hidden rounded-lg border border-white/10 bg-black/50">
      {src ? (
        <img src={src} alt={CAMERA_LABELS[camera] ?? camera} className="size-full object-cover" />
      ) : (
        <div className="flex size-full items-center justify-center text-white/25">
          {failed ? <VideoOff className="size-5" /> : <Loader2 className="size-5 animate-spin" />}
        </div>
      )}
      <figcaption className="absolute bottom-1.5 left-1.5 rounded bg-black/60 px-1.5 py-0.5 text-[0.65rem] text-white/75">
        {CAMERA_LABELS[camera] ?? camera}
      </figcaption>
    </figure>
  )
}

export function SimPanel({
  stream,
  status,
  onStatus,
}: {
  stream: SimStream
  status: AgentStatus["sim"] | null
  onStatus: () => void
}) {
  const toast = useToast()
  const [worlds, setWorlds] = useState<WorldInfo[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const [showCameras, setShowCameras] = useState(true)
  const sim = stream.status ?? status
  const running = Boolean(sim?.running) && stream.connected
  const cameras = status?.info?.cameras ?? []
  const world = stream.world

  useEffect(() => {
    if (!running) return
    agentApi
      .worlds()
      .then(setWorlds)
      .catch(() => setWorlds([]))
  }, [running, world?.name])

  const act = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(label)
    try {
      await fn()
      onStatus()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  if (!running) {
    const starting = Boolean(sim?.starting) || busy === "start"
    return (
      <div className="flex h-full min-h-72 flex-col items-center justify-center gap-4 rounded-xl border border-dashed border-white/10 p-6 text-center">
        {starting ? (
          <>
            <Loader2 className="size-6 animate-spin text-[#eff483]" />
            <div className="flex flex-col gap-1">
              <p className="text-sm text-white/85">Starting the simulator</p>
              <p className="text-xs text-white/45">The first start takes about 30 seconds.</p>
            </div>
          </>
        ) : (
          <>
            <div className="flex flex-col gap-1">
              <p className="text-sm text-white/85">The simulator is off</p>
              <p className="max-w-sm text-xs text-white/45">
                {sim?.error
                  ? `It stopped with an error: ${sim.error}`
                  : "It starts when the agent first needs it, or when you start it here."}
              </p>
            </div>
            <Button size="sm" onClick={() => void act("start", agentApi.startSim)}>
              <Play />
              Start simulator
            </Button>
          </>
        )}
      </div>
    )
  }

  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      <div className="relative min-h-64 flex-1 overflow-hidden rounded-xl border border-white/10 bg-[#0b0c0e]">
        {world && stream.robot ? (
          <Suspense
            fallback={
              <div className="flex size-full items-center justify-center">
                <Loader2 className="size-5 animate-spin text-white/30" />
              </div>
            }
          >
            <SimScene stream={stream} />
          </Suspense>
        ) : (
          <div className="flex size-full items-center justify-center">
            <Loader2 className="size-5 animate-spin text-white/30" />
          </div>
        )}
        <div className="pointer-events-none absolute inset-x-2 top-2 flex flex-wrap items-start justify-between gap-2">
          <div className="pointer-events-auto flex items-center gap-2 rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 text-xs backdrop-blur">
            <span
              className={cn(
                "size-1.5 rounded-full",
                stream.moving ? "animate-pulse bg-[#eff483]" : "bg-emerald-400"
              )}
            />
            <span className="text-white/80">{world?.name ?? "Loading"}</span>
            {Object.entries(stream.held)
              .filter(([, name]) => name)
              .map(([arm, name]) => (
                <span key={arm} className="flex items-center gap-1 text-white/50">
                  <Hand className="size-3" />
                  {name}
                </span>
              ))}
          </div>
          <div className="pointer-events-auto flex items-center gap-1.5">
            <Select
              aria-label="Load a world"
              value=""
              disabled={busy !== null}
              onChange={(e) => {
                const name = e.target.value
                if (name) void act("world", () => agentApi.loadWorld(name))
              }}
              className="h-8 w-36 bg-black/60 text-xs backdrop-blur sm:text-xs"
            >
              <option value="" disabled className="bg-[#1a1a1a]">
                Load world
              </option>
              {worlds.map((w) => (
                <SelectOption key={w.name} value={w.name} />
              ))}
            </Select>
            <Button
              size="sm"
              variant="outline"
              className="bg-black/60 backdrop-blur"
              disabled={busy !== null}
              onClick={() => void act("rest", agentApi.simRest)}
              title="Move both arms to their rest pose."
            >
              {busy === "rest" ? <Loader2 className="animate-spin" /> : <RotateCcw />}
              <span className="hidden sm:inline">Rest arms</span>
            </Button>
            <Button
              size="icon"
              variant="outline"
              className="size-8 bg-black/60 backdrop-blur"
              onClick={() => setShowCameras((v) => !v)}
              aria-label={showCameras ? "Hide cameras" : "Show cameras"}
              title={showCameras ? "Hide cameras" : "Show cameras"}
            >
              {showCameras ? <Video /> : <VideoOff />}
            </Button>
          </div>
        </div>
        <p className="pointer-events-none absolute right-2 bottom-2 hidden text-[0.65rem] text-white/30 sm:block">
          Drag to orbit. Scroll to zoom. Right-drag to pan.
        </p>
      </div>
      {showCameras && cameras.length > 0 && (
        <div
          className={cn("grid shrink-0 gap-2", cameras.length >= 3 ? "grid-cols-3" : "grid-cols-2")}
        >
          {cameras.map((c) => (
            <CameraTile key={c} camera={c} fast={stream.moving} />
          ))}
        </div>
      )}
    </div>
  )
}
