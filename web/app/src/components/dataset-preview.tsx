import { useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { Download, Loader2, Pause, Play, RefreshCw } from "lucide-react"
import { cn } from "@/lib/utils"
import {
  ApiRequestError,
  datasetFormat,
  episodeVideoSource,
  fetchDatasetEpisodes,
  fetchDatasets,
  mcapDownloadUrl,
  previewStep,
  setEpisodeTask,
  type AxolModel,
  type DatasetEpisode,
  type DatasetEpisodes,
  type DatasetInfo,
  type GripperType,
  type JellyDesign,
  type McapEpisodeDetails,
} from "@/lib/supervisor"
import { EpisodeRobotData } from "@/components/episode-robot-data"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Select, SelectOption } from "@/components/ui/select"
import { useToast } from "@/components/ui/toast"

const OPEN_KEY = "datasetPreviewOpen"
const PREVIEW_FPS_KEY = "datasetPreviewFps"

/** Preview rates offered (0 = the recorded file). Axol's all-intra cameras
 *  are ~21 Mbps each at 60 fps; four of them outrun most links, so the
 *  default is the light cut (every 4th frame of a 60 fps dataset). */
const PREVIEW_FPS_CHOICES = [15, 30, 0]
const DEFAULT_PREVIEW_FPS = 15

function readPreviewFps(): number {
  try {
    const stored = localStorage.getItem(PREVIEW_FPS_KEY)
    const fps = stored === null ? NaN : Number(stored)
    return PREVIEW_FPS_CHOICES.includes(fps) ? fps : DEFAULT_PREVIEW_FPS
  } catch {
    return DEFAULT_PREVIEW_FPS
  }
}

function writePreviewFps(fps: number) {
  try {
    localStorage.setItem(PREVIEW_FPS_KEY, String(fps))
  } catch {
    // Blocked storage: the default applies next time.
  }
}

function readOpen(): boolean {
  try {
    return localStorage.getItem(OPEN_KEY) === "1"
  } catch {
    return false
  }
}

function writeOpen(open: boolean) {
  try {
    localStorage.setItem(OPEN_KEY, open ? "1" : "0")
  } catch {
    // Private window / blocked storage: the card just opens closed next time.
  }
}

/** `observation.images.left_arm` → `left_arm`; `/head/left` → `head/left`. */
function cameraLabel(key: string): string {
  return key.replace(/^observation\.images\./, "").replace(/^\//, "")
}

function formatSeconds(s: number): string {
  return `${s.toFixed(1)} s`
}

/** "1.3 GB", "48 MB". */
export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  const units = ["KB", "MB", "GB", "TB"]
  let value = bytes / 1024
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit++
  }
  return `${value < 10 ? value.toFixed(1) : Math.round(value)} ${units[unit]}`
}

/** The episode's start in the operator's local time, or the text as sent. */
function formatStart(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  })
}

/** The dataset's name in the picker, with its format and live state. */
function datasetLabel(dataset: DatasetInfo, recording: boolean): string {
  const notes = [
    ...(datasetFormat(dataset) === "mcap" ? ["MCAP"] : []),
    ...(recording ? ["recording"] : []),
  ]
  return notes.length ? `${dataset.repoId} (${notes.join(", ")})` : dataset.repoId
}

function errorText(e: unknown): string {
  return String(e).replace(/^Error:\s*/, "")
}

/**
 * Browse a dataset on the serve host: its saved episodes, each camera's video
 * and the episode's task, which can be renamed in place. While an operation
 * records, the card follows that session's dataset (its episode snapshot
 * names it) and refreshes after every save, so the previous takes can be
 * reviewed — and a mistyped task fixed — without stopping. The take in
 * progress is not listed until it is saved.
 */
export function DatasetPreview({
  connected,
  liveDataset,
  episodesRecorded,
  embedded = false,
  robot = null,
}: {
  connected: boolean
  /** Show each episode's robot data (charts and a 3D replay on this robot
   *  model) under its videos. Off on the operation screen while recording. */
  robot?: { model?: AxolModel; gripper?: GripperType; jelly?: JellyDesign } | null
  /** The body of the Datasets page: always open, with no card header. */
  embedded?: boolean
  /** The running operation's dataset, if it records one. */
  liveDataset: { repoId: string; root: string } | null
  /** Bumps after every save of the running operation (triggers a refresh). */
  episodesRecorded: number | null
}) {
  const toast = useToast()
  const [storedOpen, setOpen] = useState(readOpen)
  const open = embedded || storedOpen
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  // The operator's explicit pick; null follows the live session (else newest).
  const [chosen, setChosen] = useState<string | null>(null)
  const [data, setData] = useState<DatasetEpisodes | null>(null)
  const [error, setError] = useState<string | null>(null)
  // The request the last response answered (loading = it isn't the current one).
  const [settledKey, setSettledKey] = useState<string | null>(null)
  const [chosenEpisode, setChosenEpisode] = useState<number | null>(null)
  const [reloadNonce, setReloadNonce] = useState(0)
  const [previewFps, setPreviewFps] = useState(readPreviewFps)
  const [robotSlot, setRobotSlot] = useState<HTMLDivElement | null>(null)

  // A live dataset is listed under the scanned root's repo id, which differs
  // from the session's own repo id when it records outside that root.
  const liveRepoId = liveDataset
    ? (datasets.find((d) => d.root === liveDataset.root)?.repoId ?? liveDataset.repoId)
    : null
  const selected = chosen ?? liveRepoId ?? datasets[0]?.repoId ?? null
  const following = selected !== null && selected === liveRepoId
  // Refetch after each save only while showing the session's own dataset.
  const liveSaves = following ? episodesRecorded : null
  const requestKey = `${selected}|${liveSaves}|${reloadNonce}`
  const loading = open && selected !== null && settledKey !== requestKey

  useEffect(() => {
    if (!open || !connected) return
    let cancelled = false
    fetchDatasets()
      .then((found) => {
        if (!cancelled) setDatasets(found)
      })
      .catch(() => {
        // The listing is a convenience; the episodes fetch reports errors.
      })
    return () => {
      cancelled = true
    }
  }, [open, connected, liveDataset?.root, episodesRecorded, reloadNonce])

  useEffect(() => {
    if (!open || !connected || !selected) return
    let cancelled = false
    fetchDatasetEpisodes(selected)
      .then((next) => {
        if (cancelled) return
        setData(next)
        setError(null)
      })
      .catch((e) => {
        if (cancelled) return
        setData(null)
        setError(
          // An older host answers the unknown route with the SPA's generic 404.
          e instanceof ApiRequestError && e.status === 404 && e.message === "not found"
            ? "This Host Computer can't preview datasets. Update the Axol software on the Host Computer."
            : errorText(e)
        )
      })
      .finally(() => {
        if (!cancelled) setSettledKey(requestKey)
      })
    return () => {
      cancelled = true
    }
  }, [open, connected, selected, requestKey])

  const shown = data && data.repoId === selected ? data : null
  const episodes = useMemo(() => [...(shown?.episodes ?? [])].reverse(), [shown])
  const episode =
    episodes.find((e) => e.index === chosenEpisode) ?? (episodes.length ? episodes[0] : null)

  function toggle() {
    setOpen((was) => {
      writeOpen(!was)
      return !was
    })
  }

  function onRenamed(updated: DatasetEpisode) {
    setData((prev) => {
      if (!prev) return prev
      const tasks = updated.tasks.filter((t) => !prev.tasks.includes(t))
      return {
        ...prev,
        tasks: [...prev.tasks, ...tasks],
        episodes: prev.episodes.map((e) => (e.index === updated.index ? updated : e)),
      }
    })
    toast.success(`Episode ${updated.index + 1} task saved.`)
  }

  if (!connected) return null

  return (
    <Card>
      <div className={cn("flex items-start justify-between gap-3", embedded && "hidden")}>
        <CardHeader>
          <CardTitle>Dataset preview</CardTitle>
          <CardDescription>
            Watch saved episodes and edit their task. While you record, it shows the dataset you are
            recording to.
          </CardDescription>
        </CardHeader>
        <Button variant="outline" size="sm" onClick={toggle}>
          {open ? "Hide" : "Show"}
        </Button>
      </div>

      {open && (
        <div className="flex flex-col gap-4">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <Select
              value={selected ?? ""}
              onChange={(e) => {
                setChosen(e.target.value || null)
                setChosenEpisode(null)
              }}
              className="sm:flex-1"
            >
              {!selected && <SelectOption value="" label="No datasets on this host" />}
              {selected && !datasets.some((d) => d.repoId === selected) && (
                <SelectOption value={selected} />
              )}
              {datasets.map((d) => (
                <SelectOption
                  key={d.repoId}
                  value={d.repoId}
                  label={datasetLabel(d, d.repoId === liveRepoId)}
                />
              ))}
            </Select>
            <div className="flex gap-2">
              {liveRepoId && !following && (
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => {
                    setChosen(null)
                    setChosenEpisode(null)
                  }}
                >
                  Show current recording
                </Button>
              )}
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setReloadNonce((n) => n + 1)}
                disabled={loading}
                aria-label="Refresh"
              >
                {loading ? <Loader2 className="animate-spin" /> : <RefreshCw />}
              </Button>
            </div>
          </div>

          {error && <p className="text-xs text-red-300/80">{error}</p>}
          {following && (
            <p className="text-xs text-white/45">
              Recording. Each episode appears here after it is saved.
            </p>
          )}
          {shown && datasetFormat(shown) === "mcap" && (
            <p className="text-xs text-white/45">
              MCAP recording: one file per episode
              {shown.sizeBytes != null && `, ${formatBytes(shown.sizeBytes)} in all`}.
              {shown.unreadableFiles > 0 &&
                ` ${shown.unreadableFiles} ${shown.unreadableFiles === 1 ? "file" : "files"} can't be read: still being written, or cut short.`}
            </p>
          )}

          {shown && episodes.length === 0 && !error && (
            <p className="text-sm text-white/45">No saved episodes yet.</p>
          )}

          {shown && episode && (
            <>
              <div className="grid gap-4 lg:grid-cols-[16rem_1fr]">
                <EpisodeList
                  episodes={episodes}
                  selected={episode.index}
                  onSelect={setChosenEpisode}
                />
                <div className="flex min-w-0 flex-col gap-4">
                  <EpisodePlayer
                    key={`${shown.repoId}:${episode.index}:${previewFps}`}
                    repoId={shown.repoId}
                    episode={episode}
                    cameras={shown.cameras}
                    datasetFps={shown.fps}
                    previewFps={previewFps}
                    onPreviewFps={(fps) => {
                      writePreviewFps(fps)
                      setPreviewFps(fps)
                    }}
                    robot={robot}
                    robotSlot={robotSlot}
                  />
                  {episode.mcap ? (
                    <McapDetails
                      key={`${shown.repoId}:${episode.index}`}
                      repoId={shown.repoId}
                      episode={episode}
                      details={episode.mcap}
                    />
                  ) : (
                    <TaskEditor
                      key={`${shown.repoId}:${episode.index}:${episode.tasks.join("\n")}`}
                      repoId={shown.repoId}
                      episode={episode}
                      knownTasks={shown.tasks}
                      onRenamed={onRenamed}
                    />
                  )}
                </div>
              </div>
              {/* The episode's robot data, full width under the list and
                player; the player renders it here so it shares its clock. */}
              {robot && <div ref={setRobotSlot} />}
            </>
          )}
        </div>
      )}
    </Card>
  )
}

function EpisodeList({
  episodes,
  selected,
  onSelect,
}: {
  episodes: DatasetEpisode[]
  selected: number
  onSelect: (index: number) => void
}) {
  return (
    <div className="flex max-h-80 flex-col gap-1 overflow-y-auto pr-1">
      {episodes.map((e) => (
        <button
          key={e.index}
          type="button"
          onClick={() => onSelect(e.index)}
          title={`episode_index ${e.index}`}
          className={cn(
            "rounded-lg border px-3 py-2 text-left transition-colors",
            e.index === selected
              ? "border-[#eff483]/40 bg-[#eff483]/10"
              : "border-white/10 bg-white/[0.02] hover:border-white/25 hover:bg-white/[0.05]"
          )}
        >
          <div className="flex items-center justify-between gap-2 text-sm">
            <span className="font-medium">Episode {e.index + 1}</span>
            <span className="font-mono text-xs text-white/45">{formatSeconds(e.durationS)}</span>
          </div>
          <div className="truncate text-xs text-white/55">{e.tasks.join(" | ") || "—"}</div>
          {e.mcap && (
            <div className="flex items-center justify-between gap-2 text-xs text-white/40">
              <span className="truncate">{formatStart(e.mcap.startTime)}</span>
              <span className="shrink-0 font-mono">{formatBytes(e.mcap.sizeBytes)}</span>
            </div>
          )}
        </button>
      ))}
    </div>
  )
}

/** A camera's line in the details: size, rate and frame count when known. */
function cameraSummary(camera: McapEpisodeDetails["cameras"][string]): string {
  const parts: string[] = []
  if (camera.width && camera.height) parts.push(`${camera.width}×${camera.height}`)
  if (camera.fps) parts.push(`${Math.round(camera.fps)} fps`)
  parts.push(`${camera.frames} ${camera.frames === 1 ? "frame" : "frames"}`)
  return parts.join(", ")
}

/**
 * What one MCAP episode's file holds: when it was recorded, how big it is,
 * its task, its cameras and topics, with a link to download the file. The
 * file is not edited from here.
 */
function McapDetails({
  repoId,
  episode,
  details,
}: {
  repoId: string
  episode: DatasetEpisode
  details: McapEpisodeDetails
}) {
  const cameras = Object.entries(details.cameras)
  const custom = Object.entries(details.custom)
  const rows: [string, ReactNode][] = [
    ["Recorded", formatStart(details.startTime)],
    ["Duration", formatSeconds(episode.durationS)],
    [
      "File",
      <span key="file" className="font-mono">
        {details.file} ({formatBytes(details.sizeBytes)})
      </span>,
    ],
    ...(details.operator ? ([["Operator", details.operator]] as [string, ReactNode][]) : []),
    ...(cameras.length
      ? ([
          [
            "Cameras",
            <ul key="cameras" className="flex flex-col gap-0.5">
              {cameras.map(([key, camera]) => (
                <li key={key}>
                  <span className="font-mono">{cameraLabel(key)}</span>{" "}
                  <span className="text-white/45">{cameraSummary(camera)}</span>
                </li>
              ))}
            </ul>,
          ],
          [
            "Video",
            details.codec
              ? `${details.codec.toUpperCase()}, ${
                  details.keyframeInterval > 1
                    ? `a keyframe every ${details.keyframeInterval} frames`
                    : "every frame a keyframe"
                }`
              : "—",
          ],
        ] as [string, ReactNode][])
      : []),
    ...(details.robotSerial || details.softwareVersion
      ? ([
          [
            "Robot",
            [details.robotSerial, details.softwareVersion && `Axol ${details.softwareVersion}`]
              .filter(Boolean)
              .join(", "),
          ],
        ] as [string, ReactNode][])
      : []),
    ...custom.map(([key, value]) => [key, value] as [string, ReactNode]),
  ]
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2 text-xs text-white/45">
        <span>Task</span>
        <span className="text-white/70">{episode.tasks.join(" | ") || "—"}</span>
        {details.outcome === "failure" && <Badge variant="warning">Saved as failure</Badge>}
      </div>
      <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 text-xs">
        {rows.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-white/45">{label}</dt>
            <dd className="min-w-0 text-white/75">{value}</dd>
          </div>
        ))}
      </dl>
      <details className="text-xs">
        <summary className="cursor-pointer text-white/45 hover:text-white/70">
          Topics ({details.topics.length})
        </summary>
        <table className="mt-2 w-full text-left">
          <thead className="text-white/40">
            <tr>
              <th className="pr-3 font-normal">Topic</th>
              <th className="pr-3 font-normal">Type</th>
              <th className="text-right font-normal">Messages</th>
            </tr>
          </thead>
          <tbody className="font-mono text-white/70">
            {details.topics.map((t) => (
              <tr key={t.topic}>
                <td className="pr-3 align-top">{t.topic}</td>
                <td className="pr-3 align-top text-white/45">{t.type}</td>
                <td className="text-right align-top">{t.messages}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
      <div>
        <a
          href={mcapDownloadUrl(repoId, episode.index)}
          download={details.file}
          className="inline-flex h-8 items-center gap-2 rounded-md border border-white/15 px-3 text-xs text-white/80 transition-colors hover:border-white/30 hover:bg-white/[0.04]"
        >
          <Download className="size-3.5" />
          Download file
        </a>
      </div>
    </div>
  )
}

// HTMLMediaElement.HAVE_FUTURE_DATA: enough buffered to advance playback.
const HAVE_FUTURE_DATA = 3
// A camera further than this from the clock is re-seeked (a few preview frames).
const DRIFT_S = 0.25

/**
 * Every camera of one episode, played in lockstep from a shared transport.
 * Each video element plays its own span of its source (a shared mp4 or the
 * host's preview cut); the first camera is the clock. When any camera runs
 * out of data or drifts, every camera pauses until they are all buffered and
 * aligned, then all resume — instead of re-seeking the laggard every frame,
 * which restarts its download and keeps it behind on a slow link.
 */
function EpisodePlayer({
  repoId,
  episode,
  cameras,
  datasetFps,
  previewFps,
  onPreviewFps,
  robot,
  robotSlot,
}: {
  repoId: string
  episode: DatasetEpisode
  cameras: string[]
  datasetFps: number
  previewFps: number
  onPreviewFps: (fps: number) => void
  robot: { model?: AxolModel; gripper?: GripperType; jelly?: JellyDesign } | null
  /** Where the robot data goes (below the list and player). */
  robotSlot: HTMLElement | null
}) {
  const keys = useMemo(() => cameras.filter((k) => episode.videos[k]), [cameras, episode])
  const sources = useMemo(
    () =>
      new Map(keys.map((k) => [k, episodeVideoSource(repoId, episode, k, datasetFps, previewFps)])),
    [keys, repoId, episode, datasetFps, previewFps]
  )
  const videos = useRef(new Map<string, HTMLVideoElement>())
  // One stable ref callback per camera (a new function each render would
  // detach and re-attach — and so release — the element on every render).
  const videoRefs = useMemo(
    () =>
      new Map(
        keys.map((key) => [
          key,
          (el: HTMLVideoElement | null) => {
            if (!el) return
            // A ref re-run on the same element (React's dev double mount, or
            // a re-render that swaps this callback) follows the cleanup
            // below, which cleared src; React won't set an unchanged src
            // again, so restore it here.
            const url = sources.get(key)?.url
            if (url && !el.getAttribute("src")) el.setAttribute("src", url)
            videos.current.set(key, el)
            // Leaving an episode (or the card) must stop its download: a
            // removed <video> keeps loading until its src is cleared, and on a
            // slow link the abandoned episode's streams (and the browser's six
            // connections per host) starve the next one.
            return () => {
              videos.current.delete(key)
              el.pause()
              el.removeAttribute("src")
              el.load()
            }
          },
        ])
      ),
    [keys, sources]
  )
  const [playing, setPlaying] = useState(false)
  // The sources the operator has pressed Play on. Until then nothing loads
  // (see the <video> preload below); after it, loading must continue while
  // playback is held for buffering, which a paused preload="none" element
  // may not do.
  const [armedFor, setArmedFor] = useState<typeof sources | null>(null)
  const armed = armedFor === sources
  const [buffering, setBuffering] = useState(false)
  const [time, setTime] = useState(0)
  const duration = episode.durationS
  const choices = PREVIEW_FPS_CHOICES.filter(
    (fps) => fps === 0 || previewStep(datasetFps, fps) >= 2
  )

  function each(fn: (video: HTMLVideoElement, from: number) => void) {
    for (const key of keys) {
      const video = videos.current.get(key)
      const source = sources.get(key)
      if (video && source) fn(video, source.span.from)
    }
  }

  function seek(t: number) {
    const clamped = Math.min(Math.max(t, 0), duration)
    each((video, from) => {
      video.currentTime = from + clamped
    })
    setTime(clamped)
  }

  function play() {
    setArmedFor(sources)
    if (time >= duration - 0.05) seek(0)
    each((video) => {
      void video.play().catch(() => undefined)
    })
    setPlaying(true)
  }

  function pause() {
    each((video) => video.pause())
    setPlaying(false)
  }

  // While playing, follow the clock camera: stop at the episode's end (the
  // file may continue into the next episode); hold everything while a camera
  // buffers or realigns.
  useEffect(() => {
    if (!playing || keys.length === 0) return
    let frame = 0
    let held = false
    const tick = () => {
      const all = keys.flatMap((key) => {
        const video = videos.current.get(key)
        const source = sources.get(key)
        return video && source ? [{ video, from: source.span.from }] : []
      })
      const master = all[0]
      if (master) {
        const t = master.video.currentTime - master.from
        if (t >= duration || master.video.ended) {
          for (const { video } of all) video.pause()
          setPlaying(false)
          setBuffering(false)
          setTime(duration)
          return
        }
        const drifted = all
          .slice(1)
          .filter(
            ({ video, from }) => !video.seeking && Math.abs(video.currentTime - from - t) > DRIFT_S
          )
        const starved = all.some(
          ({ video }) => video.seeking || video.readyState < HAVE_FUTURE_DATA
        )
        if (starved || drifted.length > 0) {
          if (!held) {
            held = true
            for (const { video } of all) video.pause()
            setBuffering(true)
          }
          for (const { video, from } of drifted) video.currentTime = from + t
        } else if (held) {
          held = false
          for (const { video } of all) void video.play().catch(() => undefined)
          setBuffering(false)
        }
        setTime(Math.max(0, t))
      }
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => {
      cancelAnimationFrame(frame)
      setBuffering(false)
    }
  }, [playing, keys, sources, duration])

  const robotData =
    robot &&
    robotSlot &&
    createPortal(
      <EpisodeRobotData
        repoId={repoId}
        episode={episode}
        time={time}
        onSeek={seek}
        robotModel={robot.model}
        gripper={robot.gripper}
        jelly={robot.jelly}
      />,
      robotSlot
    )

  if (keys.length === 0) {
    return (
      <div className="flex flex-col gap-3">
        <p className="text-sm text-white/45">This episode has no video.</p>
        {robotData && (
          <>
            <input
              type="range"
              min={0}
              max={duration}
              step={0.01}
              value={time}
              onChange={(e) => seek(Number(e.target.value))}
              className="w-full accent-[#eff483]"
              aria-label="Episode time"
            />
            {robotData}
          </>
        )}
      </div>
    )
  }

  return (
    <div className="flex flex-col gap-3">
      <div
        className={cn(
          "grid gap-2",
          keys.length === 1 ? "grid-cols-1" : "grid-cols-1 sm:grid-cols-2",
          keys.length >= 3 && "xl:grid-cols-3"
        )}
      >
        {keys.map((key) => {
          const source = sources.get(key)!
          return (
            <figure key={key} className="flex min-w-0 flex-col gap-1">
              <video
                ref={videoRefs.get(key)}
                src={source.url}
                muted
                playsInline
                // Nothing loads until Play. The card follows the live session
                // and selects each newly saved episode, so an eager preload
                // pulled every camera's cut (~50 MB) after every save, over
                // the next take: on an Orin NX recording at 60 fps with the
                // headset and panel streaming, that extra network and serve
                // work on the camera cores starved the dataset encoders and
                // discarded takes started within ~40 s of a save.
                preload={armed ? "auto" : "none"}
                onLoadedMetadata={(e) => {
                  e.currentTarget.currentTime = source.span.from + time
                }}
                className="aspect-video w-full rounded-lg border border-white/10 bg-black object-contain"
              />
              <figcaption className="font-mono text-xs text-white/45">
                {cameraLabel(key)}
              </figcaption>
            </figure>
          )
        })}
      </div>
      <div className="flex items-center gap-3">
        <Button
          variant="outline"
          size="icon"
          onClick={playing ? pause : play}
          aria-label={playing ? "Pause" : "Play"}
        >
          {playing ? <Pause /> : <Play />}
        </Button>
        <input
          type="range"
          min={0}
          max={duration}
          step={0.01}
          value={time}
          onChange={(e) => seek(Number(e.target.value))}
          className="min-w-0 flex-1 accent-[#eff483]"
          aria-label="Episode time"
        />
        <span className="w-24 text-right font-mono text-xs text-white/55">
          {buffering ? (
            <span className="inline-flex items-center gap-1">
              <Loader2 className="size-3 animate-spin" /> buffering
            </span>
          ) : (
            `${time.toFixed(1)} / ${duration.toFixed(1)} s`
          )}
        </span>
        {choices.length > 1 && (
          <Select
            value={String(choices.includes(previewFps) ? previewFps : 0)}
            onChange={(e) => onPreviewFps(Number(e.target.value))}
            className="h-8 w-32 shrink-0"
            aria-label="Preview quality"
            title="Lower frame rates load faster on slow networks"
          >
            {choices.map((fps) => (
              <SelectOption
                key={fps}
                value={String(fps)}
                label={fps === 0 ? `Full ${datasetFps} fps` : `${fps} fps`}
              />
            ))}
          </Select>
        )}
      </div>
      {robotData}
    </div>
  )
}

function TaskEditor({
  repoId,
  episode,
  knownTasks,
  onRenamed,
}: {
  repoId: string
  episode: DatasetEpisode
  knownTasks: string[]
  onRenamed: (episode: DatasetEpisode) => void
}) {
  const toast = useToast()
  const current = episode.tasks.join(" | ")
  const [text, setText] = useState(episode.tasks.length === 1 ? episode.tasks[0] : "")
  const [saving, setSaving] = useState(false)
  const unchanged = episode.tasks.length === 1 && text.trim() === episode.tasks[0]
  const listId = `dataset-tasks-${repoId.replace(/[^a-zA-Z0-9_-]/g, "_")}`

  async function save() {
    if (unchanged || !text.trim() || saving) return
    setSaving(true)
    try {
      onRenamed(await setEpisodeTask(repoId, episode.index, text.trim()))
    } catch (e) {
      if (e instanceof ApiRequestError && e.status === 409) {
        toast.warning("An episode is being saved. Try again in a moment.")
      } else {
        toast.error(`Could not save the task: ${errorText(e)}`)
      }
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2 text-xs text-white/45">
        <span>Task</span>
        {episode.tasks.length > 1 && <Badge variant="warning">{episode.tasks.length} tasks</Badge>}
        <span className="text-white/70">{current || "—"}</span>
      </div>
      <div className="flex items-center gap-2">
        <Input
          value={text}
          list={listId}
          placeholder="New task for this episode"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") void save()
          }}
          className="h-8 flex-1"
        />
        <datalist id={listId}>
          {knownTasks.map((t) => (
            <option key={t} value={t} />
          ))}
        </datalist>
        <Button
          variant="outline"
          size="sm"
          disabled={unchanged || !text.trim() || saving}
          onClick={() => void save()}
        >
          {saving && <Loader2 className="animate-spin" />}
          Save task
        </Button>
      </div>
    </div>
  )
}
