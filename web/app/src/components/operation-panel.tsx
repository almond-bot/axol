import {
  lazy,
  type ReactNode,
  type RefObject,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react"
import {
  AlertTriangle,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  ExternalLink,
  Loader2,
  Play,
  Plug,
  RotateCcw,
  Settings2,
  Square,
} from "lucide-react"
import {
  HARDWARE_PROFILE_ARG,
  applyPolicyTypeRules,
  applyRecordingFormatRules,
  fetchDatasets,
  fetchFieldSuggestions,
  fetchTrackerBindings,
  isArmsOffRun,
  isCustomPolicyRun,
  isMcapRun,
  isRobotFreeRun,
  isSimRun,
  robotReadiness,
  perRunFields,
  recordingCameraCount,
  type CameraSpec,
  type CommandSpec,
  datasetFormat,
  type DatasetInfo,
  type EpisodeControlSpec,
  type FormValue,
  type HardwareProfile,
  type MantisTrackerSource,
  type OperationMeta,
  type PolicyState,
  type RobotStatus,
  type OperationProgress,
  type SessionInfo,
  type TrackerSourceReadiness,
  type TrackingQuality,
} from "@/lib/supervisor"
import { CuratedForm } from "@/components/config-form"
import type { FieldSuggestion } from "@/components/suggest-input"
import { ArmJointPicker } from "@/components/arm-joint-picker"
import { CameraFeeds, type VrHud } from "@/components/camera-feeds"
import { EpisodeBriefCard } from "@/components/episode-brief"
import { SessionSettings } from "@/components/session-settings"
import { Card } from "@/components/ui/card"
import { Button, buttonVariants } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Input } from "@/components/ui/input"
import { cn, sentenceCase } from "@/lib/utils"
import { useVrSocket } from "@/lib/vr-socket"
import { useLidarConfigured } from "@/lib/lidar-stream"
import type { AxolModel, GripperType, JellyDesign } from "@/lib/supervisor"
import { SimRobotPicker, type SimRobot } from "@/components/sim-robot-picker"
import { ElapsedTime, OperationIcon, StartupBar } from "@/components/operation-launcher"
import { useStartupView } from "@/lib/operation-progress"
import type { CatalogEntry } from "@/lib/operation-catalog"

// three.js is heavy: load the lidar view only when a run shows it.
const LidarView = lazy(() => import("@/components/lidar/lidar-view"))

const MANTIS_TRACKER_SOURCES = new Set<MantisTrackerSource>(["quest", "lighthouse"])

function isMantisTrackerSource(value: string): value is MantisTrackerSource {
  return MANTIS_TRACKER_SOURCES.has(value as MantisTrackerSource)
}

/** A way to fix one "before you start" item from where it is listed. */
export type BlockerFix = { label: string; onClick: () => void }

/**
 * One operation's screen: a header with its Start/Stop, the checks still in
 * the way, its per-run inputs (dataset / task / policy identity), and while it
 * runs, the operator's live view. Everything reusable across runs — cameras,
 * arm behaviour, recording, inference — lives in the shared Settings and is
 * folded in server-side at start. Which hardware the run targets is the
 * panel-wide device selection, not a per-operation toggle.
 */
export function OperationPanel({
  entry,
  fixFor,
  onConnect,
  meta,
  spec,
  settings,
  hardwareProfile,
  mantisSource: configuredMantisSource,
  sharedValues,
  onChange,
  onReset,
  onResetAll,
  onOpenSettings,
  cameras,
  robot,
  live,
  stopping,
  busy,
  session,
  host,
  viewerPort,
  vrPort,
  startPhase,
  progress,
  hostBlocker,
  needsMount = false,
  simRobot,
  onSimRobotChange,
  connected,
  policy,
  onStart,
  onStop,
  onEpisode,
  workspace,
  hostRobot = null,
  runControls = null,
  startStopsIdleTeleop = false,
}: {
  /** How the app presents the operation: its icon and name. */
  entry: CatalogEntry
  /** The button that fixes a "before you start" item, when there is one. */
  fixFor?: (blocker: string) => BlockerFix | null
  /** Opens the connection dialog, offered while no host is connected. */
  onConnect?: () => void
  meta: OperationMeta
  spec: CommandSpec | null
  settings: Record<string, FormValue>
  /** The system-wide device selection every operation runs on. */
  hardwareProfile: HardwareProfile
  /** Shared Mantis tracking source used when this is a Mantis run. */
  mantisSource: string
  /** The shared settings values (Robot tab switches such as "Axol arms"). */
  sharedValues: Record<string, unknown> | null
  onChange: (key: string, value: FormValue) => void
  onReset: (key: string) => void
  onResetAll: () => void
  onOpenSettings: () => void
  cameras: CameraSpec
  robot: RobotStatus | null
  live: boolean
  stopping: boolean
  busy: boolean
  session: SessionInfo | null
  host: string
  viewerPort: number
  /** VR/teleop WebSocket port on the serve host (camera-feed signaling). */
  vrPort: number
  /** Progress label shown on the Start button while preparing (e.g. camera check). */
  startPhase: string | null
  /** The run's startup steps, from the status poll. */
  progress?: OperationProgress | null
  /** Active setup/diagnostic or other operation that owns the host. */
  hostBlocker: string | null
  /** No robot model picked yet (`kinematics.mount`): a run that drives the
   *  Axol arms waits for the "What is Axol mounted on?" pick above the settings
   *  (sim and arms-off runs keep the legacy default). */
  needsMount?: boolean
  /** The robot a sim run simulates (sent as its kinematics.robot_model). */
  simRobot?: SimRobot
  onSimRobotChange?: (next: SimRobot) => void
  /** False while disconnected or validating a replacement host. */
  connected: boolean
  /** run-policy episode phase/count (null unless run-policy is the live op). */
  policy: PolicyState | null
  onStart: () => void
  onStop: () => void
  onEpisode: (command: string) => void
  /** The operation's own screen (Jog's 3D view and controls), shown
   *  below the run details. */
  workspace?: ReactNode
  /** The host's robot model, drawn in the lidar view. */
  hostRobot?: { model: AxolModel; gripper: GripperType; jelly: JellyDesign } | null
  /** Controls for the live run, beside Stop (Teleop's Motors switch). */
  runControls?: ReactNode
  /** Teleop runs with the arm motors off and holds the robot: Start stops it
   *  first and the host connects the robot again, so the link is not a blocker. */
  startStopsIdleTeleop?: boolean
}) {
  // Per-run inputs: every required field plus the op's curated run-identity
  // fields (repo id, task, policy path, episode, …) — required ones first.
  // The device flag is never one of them, and the Axol-only sim mode
  // disappears while Mantis is selected.
  const liveArgs = live && session ? session.args : null
  const effectiveSettings: Record<string, FormValue> = liveArgs
    ? { ...settings, ...(liveArgs as Record<string, FormValue>) }
    : settings
  // Run Policy's policy path is required for a LeRobot checkpoint but optional
  // for a custom policy server, so the rule follows the selected policy type.
  const customPolicy = isCustomPolicyRun(effectiveSettings)
  // Operator and Episode metadata apply only to MCAP episodes.
  const mcapRun = isMcapRun(effectiveSettings, liveArgs ? null : sharedValues)
  const runFields = useMemo(
    () =>
      spec
        ? applyRecordingFormatRules(
            applyPolicyTypeRules(perRunFields(spec, meta, hardwareProfile), customPolicy),
            mcapRun
          )
        : [],
    [spec, meta, hardwareProfile, customPolicy, mcapRun]
  )
  // A live run reports the device it was actually started on; otherwise the
  // next run follows the panel-wide selection.
  const mantisMode =
    meta.supportsMantis &&
    (liveArgs ? Boolean(liveArgs[HARDWARE_PROFILE_ARG]) : hardwareProfile === "mantis")
  const mantisSource =
    liveArgs && typeof liveArgs.mantis_source === "string"
      ? liveArgs.mantis_source
      : configuredMantisSource
  const trackerSource = isMantisTrackerSource(mantisSource) ? mantisSource : null
  // Gravity-comp's joint subset gets a proper picker instead of a text field.
  const jointField = runFields.find((f) => f.key === "free_joints")
  const textFields = useMemo(() => runFields.filter((f) => f.key !== "free_joints"), [runFields])

  // Dataset picker: datasets found on the serve host, offered as a datalist
  // under the repo id field — typing a fresh id or a path stays possible.
  // Every operation with a repo_id gets the same picker: replay selects an
  // input dataset, while collect-data, DAgger, and run-policy can resume an
  // existing output dataset or type a new id. Refetched whenever the panel is
  // editable (a run that just ended may have added one). Older hosts without
  // /api/datasets simply leave the field a plain input.
  const wantsDatasets = runFields.some((f) => f.key === "repo_id")
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  const [trackerReadiness, setTrackerReadiness] = useState<TrackerSourceReadiness | null>(null)
  const [trackerCheckedAt, setTrackerCheckedAt] = useState(() => Date.now() / 1000)
  const [trackerReadinessState, setTrackerReadinessState] = useState<
    "idle" | "loading" | "ready" | "error"
  >("idle")
  const [trackerReadinessSource, setTrackerReadinessSource] = useState<string | null>(null)
  useEffect(() => {
    if (!connected || !wantsDatasets || live) return
    let cancelled = false
    fetchDatasets()
      .then((found) => {
        if (!cancelled) setDatasets(found)
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [connected, wantsDatasets, live])
  useEffect(() => {
    if (!connected || !mantisMode || !trackerSource || live) return
    let cancelled = false
    const refresh = () => {
      setTrackerCheckedAt(Date.now() / 1000)
      fetchTrackerBindings()
        .then((snapshot) => {
          if (cancelled) return
          setTrackerCheckedAt(Date.now() / 1000)
          setTrackerReadinessSource(mantisSource)
          if (snapshot.sources) {
            setTrackerReadiness(snapshot.sources)
            setTrackerReadinessState("ready")
          } else {
            setTrackerReadiness(null)
            setTrackerReadinessState("error")
          }
        })
        .catch(() => {
          if (!cancelled) {
            setTrackerReadinessSource(mantisSource)
            setTrackerReadiness(null)
            setTrackerReadinessState("error")
          }
        })
    }
    refresh()
    // Binding/install sessions and calibration-file edits happen outside this
    // component. Poll while idle so Start unblocks as soon as setup is fixed.
    const timer = window.setInterval(refresh, 3000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [connected, mantisMode, mantisSource, trackerSource, live])
  // Host-declared pick lists for the other per-run fields (CommandDef
  // field_suggestions — run-policy's model ids from a model registry, say):
  // fetched like the datasets whenever the form is editable, keyed by field.
  // A provider failure keeps the plain input and surfaces the reason under
  // the form; an older host without the endpoint leaves the fields alone.
  const suggestedKeys = useMemo(
    () => runFields.map((f) => f.key).filter((k) => meta.suggestedFields.includes(k)),
    [runFields, meta.suggestedFields]
  )
  // Strict fields (CommandDef strict_fields) take only a listed value: they
  // render as a select over the same fetched list, and Start is blocked while
  // the stored value is not in it (the host refuses such a start too).
  const strictKeys = useMemo(
    () => suggestedKeys.filter((k) => meta.strictFields.includes(k)),
    [suggestedKeys, meta.strictFields]
  )
  // The fetched lists are tagged with the operation they were fetched for:
  // a reply landing after the operator switched panels must not attach to
  // the next op's field of the same name, and a stale entry from a previous
  // op is ignored rather than cleared in an effect.
  const [hostSuggestions, setHostSuggestions] = useState<{
    op: string
    rows: Record<string, FieldSuggestion[]>
    errors: Record<string, string>
  }>({ op: "", rows: {}, errors: {} })
  useEffect(() => {
    if (!connected || suggestedKeys.length === 0 || live) return
    let cancelled = false
    for (const key of suggestedKeys) {
      fetchFieldSuggestions(meta.id, key)
        .then(({ suggestions: rows, error }) => {
          if (cancelled) return
          setHostSuggestions((prev) => {
            const same = prev.op === meta.id
            const errors = { ...(same ? prev.errors : {}) }
            if (error) errors[key] = error
            else delete errors[key]
            return {
              op: meta.id,
              rows: {
                ...(same ? prev.rows : {}),
                [key]: rows.map((r) => ({ value: r.value, label: r.label ?? undefined })),
              },
              errors,
            }
          })
        })
        .catch(() => {})
    }
    return () => {
      cancelled = true
    }
  }, [connected, live, meta.id, suggestedKeys])
  const suggestions = useMemo<Record<string, FieldSuggestion[]> | undefined>(() => {
    const merged: Record<string, FieldSuggestion[]> = {}
    if (hostSuggestions.op === meta.id) {
      for (const key of suggestedKeys) {
        const rows = hostSuggestions.rows[key]
        // A strict field's select needs to tell "loaded, empty" from "not
        // loaded yet", so its empty list is kept.
        if (rows && (rows.length > 0 || strictKeys.includes(key))) merged[key] = rows
      }
    }
    if (wantsDatasets && datasets.length > 0) {
      // Collect data continues a recording of the format it records in; the
      // LeRobot operations can't open an MCAP recording.
      const wantsMcap = meta.id === "collect-data" && mcapRun
      const offered = datasets.filter((d) => (datasetFormat(d) === "mcap") === wantsMcap)
      merged.repo_id = offered.map((d) => ({
        value: d.repoId,
        label:
          d.episodes != null ? `${d.episodes} episode${d.episodes === 1 ? "" : "s"}` : undefined,
      }))
    }
    return Object.keys(merged).length > 0 ? merged : undefined
  }, [wantsDatasets, datasets, hostSuggestions, meta.id, mcapRun, suggestedKeys, strictKeys])
  const suggestionNotes = useMemo(() => {
    if (hostSuggestions.op !== meta.id) return []
    return suggestedKeys
      .filter((key) => hostSuggestions.errors[key])
      .map((key) => ({
        key,
        label: runFields.find((f) => f.key === key)?.label ?? key,
        error: hostSuggestions.errors[key],
        strict: strictKeys.includes(key),
      }))
  }, [suggestedKeys, strictKeys, hostSuggestions, meta.id, runFields])

  // Sim is an Axol run mode: hidden and ignored on Mantis.
  const isSim = !mantisMode && isSimRun(meta, effectiveSettings)
  const startup = useStartupView(live ? progress : null, {
    device: mantisMode ? "Mantis" : "Axol",
    sim: isSim,
  })
  // Teleop or Jog with the Robot tab's "Axol arms" switch off drives only Jelly: the
  // arms and their CAN bus are never touched. A live run is described by its
  // merged args alone (a default-on flag is omitted from them, so the saved
  // switch must not be consulted — flipping it mid-run cannot relabel the
  // run); otherwise the saved setting decides the next start.
  const savedValues = liveArgs ? null : sharedValues
  const armsOff = !mantisMode && isArmsOffRun(meta, effectiveSettings, savedValues)
  // Sim, arms-off, and Mantis runs do not touch the Axol arm motors. Mantis
  // still needs its own live CAN link, however, so `robotFree` only controls
  // the Axol connection/fault gates below; it is not a general hardware-free
  // signal.
  const robotFree = mantisMode || armsOff || isRobotFreeRun(meta, effectiveSettings, savedValues)
  // `usesHeadset` also identifies operations that run the camera relay. The
  // relay is useful in the panel for every real teleop/collection run,
  // including headset-free Lighthouse Mantis collection. Mantis
  // teleop is grippers-only: no VR server or cameras run, so no feeds; an
  // arms-off (Jelly-only) teleop relays no headset video either.
  const showFeeds = meta.usesHeadset && !isSim && !armsOff && !(mantisMode && meta.id === "teleop")
  // Live session settings come from the VR server, which every headset run
  // starts (sim and arms-off included) except grippers-only Mantis teleop.
  // Teleop's workspace keeps them behind its own Session settings button,
  // which works in its full-screen view too.
  const showSettings =
    meta.usesHeadset &&
    !(mantisMode && meta.id === "teleop") &&
    !(workspace && meta.id === "teleop")
  const camCount = recordingCameraCount(cameras, mantisMode)
  const currentTrackerReadinessState =
    trackerReadinessSource === mantisSource ? trackerReadinessState : "loading"
  const currentTrackerReadiness = trackerReadinessSource === mantisSource ? trackerReadiness : null

  const blockers: string[] = []
  if (!live && hostBlocker) blockers.push(`Wait: ${hostBlocker}`)
  if (!live && needsMount && !mantisMode && meta.requiresRobot && !robotFree) {
    blockers.push("Choose what Axol is mounted on")
  }
  // An idle Teleop holds the robot's link: Start stops it and the host
  // connects Axol again, so the link is no reason to wait.
  if (!(startStopsIdleTeleop && !live && !mantisMode)) {
    blockers.push(
      ...robotReadiness({
        requiresRobot: meta.requiresRobot,
        robotFree,
        mantis: mantisMode,
        robot,
      }).blockers
    )
  }
  // Tracker setup gates a Mantis *collection* (the server refuses it too).
  // Mantis teleop never tracks — it drives the grippers from the rig
  // triggers over CAN — so tracker readiness is irrelevant to it.
  const trackerGated = mantisMode && meta.id !== "teleop"
  const trackerIssues: string[] = []
  if (trackerGated && !trackerSource) {
    trackerIssues.push("Choose a tracking source on the Tracking tab of Mantis settings")
  } else if (trackerGated && currentTrackerReadinessState !== "ready") {
    trackerIssues.push(
      currentTrackerReadinessState === "error"
        ? "Can't check the Mantis trackers. Reconnect the Host Computer, or update it."
        : "Checking the Mantis trackers…"
    )
  }
  if (trackerGated && trackerSource && currentTrackerReadiness) {
    const ready = currentTrackerReadiness[trackerSource]
    if (trackerSource === "lighthouse") {
      const status = currentTrackerReadiness.lighthouse
      if (!status.available) trackerIssues.push("Install Lighthouse support in Mantis settings")
      else if (!status.installed) trackerIssues.push("Repair Lighthouse support in Mantis settings")
      if (!status.udevReady) trackerIssues.push("Install the Lighthouse USB rule")
      if (!status.binding.complete)
        trackerIssues.push("Identify the left and right Lighthouse trackers")
      const validation = status.validation
      // Mirrors collect-data: only the strict policy requires a passed,
      // unexpired validation, and a bring-up capture is exempt.
      if (
        status.qualityMode === "strict" &&
        meta.id === "collect-data" &&
        !settings.mantis_allow_uncalibrated &&
        (!validation?.valid ||
          validation.status !== "passed" ||
          (validation.expiresAt != null && validation.expiresAt <= trackerCheckedAt))
      ) {
        trackerIssues.push("Validate Lighthouse tracking in Mantis settings")
      }
    }

    const productionCollection = meta.id === "collect-data" && !settings.mantis_allow_uncalibrated
    if (productionCollection) {
      const transformReady = (["left", "right"] as const).every(
        (side) => ready.transforms[side] === "measured" || ready.transforms[side] === "factory"
      )
      if (!transformReady) {
        blockers.push(
          "Add a tracker-to-gripper transform for both sides to ~/.almond/mantis/tcp_transform.json"
        )
      }
      if (
        trackerSource === "quest" &&
        (currentTrackerReadiness.quest.datumStatus !== "configured" ||
          currentTrackerReadiness.quest.poseSpace !== "grip")
      ) {
        blockers.push("Finish the Headset step on the Tracking tab of Mantis settings")
      }
    }
  }
  blockers.push(...trackerIssues)
  // Collect-data / run-policy record whichever camera slots are assigned, so
  // at least one serial must be set before starting (the rest are optional).
  if (meta.requiresCameras && camCount < 1) {
    blockers.push(
      mantisMode
        ? "Assign a camera and turn on Record on the Cameras tab of Mantis settings"
        : "Assign a camera and turn on Record on the Cameras tab of Axol settings"
    )
  }
  for (const f of runFields) {
    const v = settings[f.key]
    const empty = v === undefined || String(v).trim() === ""
    if (f.required && empty) {
      blockers.push(`Set ${f.label}`)
    } else if (!empty && strictKeys.includes(f.key)) {
      // A strict field's stored value must be on the fetched list (a task
      // removed from the catalog, a value typed into an older panel).
      const rows = hostSuggestions.op === meta.id ? hostSuggestions.rows[f.key] : undefined
      if (rows && !rows.some((r) => r.value === String(v).trim())) {
        blockers.push(`Pick ${f.label} from the list`)
      }
    }
  }
  // Sim models the arms, so it cannot run with them switched off (the server
  // refuses the start too); say so before the Start button instead of after.
  if (isSim && armsOff) {
    blockers.push(
      "Sim needs the arms. Turn on Axol arms on the Robot tab of Axol settings, or turn off sim."
    )
  }

  const editedCount = Object.keys(settings).length
  const available = spec?.available ?? false

  const running = live && session?.status === "running"
  const ready = available && blockers.length === 0

  return (
    <div className="flex min-w-0 flex-col gap-5">
      <section
        className={cn(
          "flex flex-col gap-5 rounded-2xl border p-5 sm:flex-row sm:items-center",
          live
            ? "border-emerald-400/25 bg-gradient-to-br from-emerald-400/[0.06] to-transparent"
            : "border-white/10 bg-gradient-to-br from-white/[0.04] to-transparent"
        )}
      >
        <div className="flex min-w-0 flex-1 items-start gap-4">
          <OperationIcon entry={entry} size="lg" running={live} />
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="font-heading text-xl font-semibold">{meta.label}</h2>
              {/* Which hardware this run targets — the system-wide device
                  selection, or the device a live run was started on. */}
              <Badge
                variant="neutral"
                title={mantisMode ? "Runs on the Mantis rigs." : "Runs on the Axol arms."}
              >
                {mantisMode ? "Mantis" : "Axol"}
              </Badge>
              {isSim && <Badge variant="neutral">Sim</Badge>}
            </div>
            <p className="mt-1.5 max-w-prose text-sm leading-relaxed text-white/55">
              {meta.description}
            </p>
            {live && session && startup && (
              <div className="mt-3 max-w-md">
                <StartupBar view={startup} />
              </div>
            )}
            {live && session && !startup && (
              <p className="mt-2 flex items-center gap-2 text-sm">
                <StatusBadge session={session} />
                {running && (
                  <span className="text-white/70">
                    <ElapsedTime startedAt={session.startedAt} />
                  </span>
                )}
              </p>
            )}
          </div>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2 sm:justify-end">
          {/* Only Mantis collection owns a tracker bridge to reset;
              Mantis teleop is grippers-only. */}
          {live && mantisMode && mantisSource !== "quest" && meta.id === "collect-data" && (
            <Button
              variant="outline"
              size="lg"
              onClick={() => onEpisode("bridge-reset")}
              disabled={busy}
            >
              <RotateCcw /> Reset
            </Button>
          )}
          {live && runControls}
          {stopping ? (
            <Button variant="destructive" size="lg" disabled>
              <Loader2 className="animate-spin" />
              Stopping…
            </Button>
          ) : live ? (
            <Button variant="destructive" size="lg" onClick={onStop} disabled={busy}>
              {busy ? <Loader2 className="animate-spin" /> : <Square />}
              Stop
            </Button>
          ) : (
            <Button size="lg" className="min-w-32" onClick={onStart} disabled={busy || !ready}>
              {busy ? <Loader2 className="animate-spin" /> : <Play />}
              {busy && startPhase ? startPhase : "Start"}
            </Button>
          )}
        </div>
      </section>

      {!available ? (
        connected ? (
          <Unavailable spec={spec} />
        ) : (
          <ConnectPrompt onConnect={onConnect} />
        )
      ) : (
        <>
          {!live && <ReadyChecklist blockers={blockers} fixFor={fixFor} />}
          {!live && startStopsIdleTeleop && (
            <p className="text-sm text-white/60" data-testid="idle-teleop-note">
              Teleop is running with the arm motors off. Start stops it first.
            </p>
          )}

          {/* Everything the operator watches during a session — episode
              status/controls, the mirrored headset popups, and the live
              camera feeds — grouped so it can expand to a fullscreen
              operator view (the headset-off replacement for the HUD). */}
          {/* Sim has the browser viewer, an arms-off run has no video relay, and
              Mantis teleop is grippers-only (no cameras). Mantis collection
              still relays its configured camera feeds even when
              Lighthouse makes the headset unnecessary. */}
          {live && (meta.episodeControl || (showFeeds && !workspace) || showSettings) && (
            <OperatorDeck
              label={meta.label}
              episodeControl={meta.episodeControl}
              // A workspace (Teleop's) shows the feeds itself.
              showFeeds={showFeeds && !workspace}
              showSettings={showSettings}
              // Teleop's workspace draws the lidar map in its own 3D view.
              showLidarCard={!workspace}
              policy={policy}
              onEpisode={onEpisode}
              host={host}
              vrPort={vrPort}
              sim={isSim}
              hostRobot={hostRobot}
            />
          )}

          <RunningHints
            // Teleop's workspace has its own headset card.
            usesHeadset={meta.usesHeadset && !workspace}
            mantisMode={mantisMode}
            mantisSource={mantisSource}
            dataCollection={meta.id === "collect-data"}
            session={live ? session : null}
            // An operation with its own screen draws the sim robot there;
            // only the others open the browser 3D viewer.
            isSim={isSim && !workspace}
            host={host}
            viewerPort={viewerPort}
          />

          <Card className="gap-5">
            {(runFields.length > 0 || (isSim && simRobot && onSimRobotChange)) && (
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-heading text-sm font-semibold">Run details</h3>
                {editedCount > 0 && !live && (
                  <button
                    type="button"
                    onClick={onResetAll}
                    className="flex items-center gap-1 px-2 text-xs text-white/40 hover:text-white/70"
                  >
                    <RotateCcw className="size-3" />
                    Reset
                  </button>
                )}
              </div>
            )}
            {textFields.length > 0 && (
              <CuratedForm
                fields={textFields}
                suggestions={suggestions}
                strictKeys={strictKeys}
                overrides={settings}
                disabled={live}
                onChange={onChange}
                onReset={onReset}
              />
            )}
            {customPolicy && (
              <p className="text-xs leading-relaxed text-white/45">
                Custom policy: start your policy server (
                <code className="font-mono text-white/60">almond_axol.policy.serve</code>) before
                you press Start. Run policy connects to the host and port on the Inference tab of
                General settings. A blank host means this computer, and the default port is 8765.
                Choose the model and instruction on your policy server. The task only labels the
                recordings.
              </p>
            )}
            {!live &&
              suggestionNotes.map((note) => (
                <p key={note.key} className="text-xs leading-relaxed text-white/45">
                  {note.strict
                    ? `${sentenceCase(note.label)} options couldn't be loaded, so you can't set this field.`
                    : `${sentenceCase(note.label)} suggestions couldn't be loaded. Type the value.`}{" "}
                  <span className="break-words text-white/35">{note.error}</span>
                </p>
              ))}
            {jointField && (
              <ArmJointPicker
                value={settings[jointField.key]}
                disabled={live}
                onChange={(v) => onChange(jointField.key, v)}
                onReset={() => onReset(jointField.key)}
              />
            )}
            {isSim && simRobot && onSimRobotChange && (
              <SimRobotPicker value={simRobot} onChange={onSimRobotChange} disabled={live} />
            )}
            <button
              type="button"
              onClick={onOpenSettings}
              className="group flex items-center gap-3 rounded-lg border border-white/10 bg-white/[0.02] px-3 py-2.5 text-left text-sm text-white/60 transition-colors hover:border-white/20 hover:text-white/85"
            >
              <Settings2 className="size-4 shrink-0 text-white/40" />
              <span className="min-w-0 flex-1">
                {runFields.length > 0
                  ? "Cameras, arm behavior and recording are in Settings."
                  : "Nothing to set for each run. Cameras, arm behavior and recording are in Settings."}
              </span>
              <ChevronRight className="size-4 shrink-0 text-white/25 group-hover:text-white/60" />
            </button>
          </Card>

          {workspace}
        </>
      )}
    </div>
  )
}

/** What still stands between the operator and Start, each with its fix when
 *  the app knows one; a green line once nothing does. */
function ReadyChecklist({
  blockers,
  fixFor,
}: {
  blockers: string[]
  fixFor?: (blocker: string) => BlockerFix | null
}) {
  if (blockers.length === 0) {
    return (
      <div className="flex items-center gap-2.5 rounded-xl border border-emerald-400/20 bg-emerald-400/[0.04] px-4 py-3 text-sm text-emerald-200/90">
        <CircleCheck className="size-4 shrink-0 text-emerald-300" />
        Ready to start.
      </div>
    )
  }
  return (
    <section className="flex flex-col overflow-hidden rounded-xl border border-amber-400/20 bg-amber-400/[0.03]">
      <h3 className="border-b border-amber-400/15 px-4 py-2.5 text-sm font-medium text-amber-200/90">
        Before you start
      </h3>
      <ul className="flex flex-col divide-y divide-white/[0.06]">
        {blockers.map((b) => {
          const fix = fixFor?.(b) ?? null
          return (
            <li key={b} className="flex flex-wrap items-center gap-3 px-4 py-2.5">
              <CircleAlert className="size-4 shrink-0 text-amber-300/80" />
              <span className="min-w-0 flex-1 text-sm text-white/75">{b}</span>
              {fix && (
                <Button variant="outline" size="sm" onClick={fix.onClick}>
                  {fix.label}
                </Button>
              )}
            </li>
          )
        })}
      </ul>
    </section>
  )
}

/** Shown in place of an operation's inputs until the Host Computer is
 *  connected: the app knows the operation, but only the host can run it. */
function ConnectPrompt({ onConnect }: { onConnect?: () => void }) {
  return (
    <div className="flex flex-col items-start gap-3 rounded-xl border border-white/10 bg-white/[0.02] p-5 sm:flex-row sm:items-center">
      <Plug className="size-5 shrink-0 text-white/40" />
      <p className="min-w-0 flex-1 text-sm text-white/60">
        Connect to the Host Computer to set up and start this operation.
      </p>
      {onConnect && (
        <Button size="sm" onClick={onConnect}>
          Connect
        </Button>
      )}
    </div>
  )
}

/** How long an armed confirm button waits for its second click (ms). */
const CONFIRM_ARM_MS = 5000

/**
 * The panel's built-in run-policy button set, used when the server's snapshot
 * doesn't carry its own `controls` (hosts predating server-driven controls).
 */
function legacyControls(phase: string): EpisodeControlSpec[] {
  if (phase === "ready") return [{ command: "start", label: "Start episode" }]
  if (phase === "recording" || phase === "deciding") {
    return [
      { command: "s", label: "Save" },
      { command: "r", label: "Discard" },
    ]
  }
  return []
}

function legacyStatus(phase: string): string {
  switch (phase) {
    case "recording":
      return "Recording. Press Save to keep it or Discard to record again."
    case "deciding":
      return "Time limit reached. Press Save to keep it or Discard to record again."
    case "ready":
      return "Reset the scene, then start the episode."
    case "resetting":
      return "Returning to rest…"
    case "parking":
      return "Moving the arms to rest, then to zero, before turning off the motors…"
    default:
      return "Preparing…"
  }
}

/**
 * How each episode phase is presented: a short label, its colour scheme, and
 * whether the badge pulses (live activity) or spins (the server is working).
 * Unknown phases (from newer hosts) fall back to a neutral badge.
 */
const PHASE_STYLES: Record<string, { label: string; cls: string; kind: "dot" | "pulse" | "spin" }> =
  {
    preparing: {
      label: "Preparing",
      cls: "border-white/20 bg-white/[0.06] text-white/70",
      kind: "spin",
    },
    ready: { label: "Ready", cls: "border-sky-400/40 bg-sky-400/10 text-sky-200", kind: "dot" },
    countdown: {
      label: "Starting",
      cls: "border-amber-400/50 bg-amber-400/10 text-amber-200",
      kind: "pulse",
    },
    recording: {
      label: "Recording",
      cls: "border-red-500/60 bg-red-500/15 text-red-200",
      kind: "pulse",
    },
    deciding: {
      label: "Time up",
      cls: "border-amber-400/50 bg-amber-400/10 text-amber-200",
      kind: "pulse",
    },
    // The guarded return's limp gravity-comp hold: the arms hit something and
    // are waiting to be cleared by hand, so this needs the operator, not a
    // spinner.
    contact: {
      label: "Contact",
      cls: "border-orange-400/60 bg-orange-400/15 text-orange-200",
      kind: "pulse",
    },
    // run-policy's discard cleanup: the arms are limp for hand-repositioning
    // until the operator sends them back to rest.
    limp: {
      label: "Limp",
      cls: "border-orange-400/60 bg-orange-400/15 text-orange-200",
      kind: "pulse",
    },
    // Tracking is lost for the rest of the session: the realtime core went
    // limp (a silent motor, a runaway) and the arms are in gravity comp, or
    // the IK process stopped and the arms hold where they are. Nothing here
    // restarts tracking. The operator hand-guides limp arms down, then stops
    // and starts the operation again. No episode buttons render in this
    // phase; Stop is the only way out.
    faulted: {
      label: "Faulted",
      cls: "border-red-500/60 bg-red-500/15 text-red-200",
      kind: "pulse",
    },
    saving: {
      label: "Saving",
      cls: "border-emerald-400/50 bg-emerald-400/10 text-emerald-200",
      kind: "spin",
    },
    resetting: {
      label: "Resetting",
      cls: "border-sky-400/40 bg-sky-400/10 text-sky-200",
      kind: "spin",
    },
    parking: {
      label: "Parking arms",
      cls: "border-sky-400/40 bg-sky-400/10 text-sky-200",
      kind: "spin",
    },
  }

function PhaseBadge({ phase }: { phase: string }) {
  const s = PHASE_STYLES[phase] ?? {
    label: phase,
    cls: "border-white/20 bg-white/[0.06] text-white/70",
    kind: "dot" as const,
  }
  return (
    <span
      className={`flex items-center gap-2 rounded-md border px-2.5 py-1 font-mono text-xs font-semibold tracking-widest uppercase ${s.cls}`}
    >
      {s.kind === "spin" ? (
        <Loader2 className="size-3 animate-spin" />
      ) : (
        <span className="relative flex size-2">
          {s.kind === "pulse" && (
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-current opacity-60" />
          )}
          <span className="relative inline-flex size-2 rounded-full bg-current" />
        </span>
      )}
      {s.label}
    </span>
  )
}

/**
 * The label to headline the mirrored controller-confirmation popup with: the
 * matching panel button's label when the server drives the controls ("save"
 * pairs with the `s` command, "discard" with `r` — e.g. axol-pi's "Save
 * success" / "Save failure"), a generic fallback otherwise.
 */
function confirmLabel(action: "save" | "discard", policy: PolicyState | null): string {
  const controls = policy?.controls ?? legacyControls(policy?.phase ?? "recording")
  const command = action === "save" ? "s" : "r"
  const label = controls.find((c) => c.command === command)?.label
  return label ?? (action === "save" ? "Save episode" : "Discard episode")
}

/**
 * Mirror of the in-headset confirmation popup, driven by the relayed HUD
 * state: the operator armed a stop (save/discard) on the VR controller and
 * the headset is waiting for the second, confirming press.
 */
function ConfirmPopup({
  action,
  policy,
}: {
  action: "save" | "discard"
  policy: PolicyState | null
}) {
  return (
    <div className="fixed inset-0 z-[70] flex items-center justify-center bg-black/70 p-6">
      <div className="flex w-full max-w-md flex-col items-center gap-3 rounded-xl border-2 border-amber-400/60 bg-[#151515] p-8 text-center shadow-2xl">
        <AlertTriangle className="size-7 text-amber-300" />
        <p className="font-heading text-2xl font-semibold">{confirmLabel(action, policy)}?</p>
        <p className="text-sm leading-relaxed text-white/60">
          Press the same controller button again to confirm. Press the other button to cancel and
          keep recording.
        </p>
      </div>
    </div>
  )
}

/**
 * Everything the operator watches during a live session, grouped so it can
 * expand to a fullscreen view: the episode status/controls, the camera
 * feeds, and the mirrored headset popups (confirmation dialog and record
 * countdown). This is the headset-off replacement for the in-headset HUD —
 * the VR controllers still drive the robot, and whatever they arm shows up
 * here.
 */
function OperatorDeck({
  label,
  episodeControl,
  showFeeds,
  showSettings,
  showLidarCard,
  policy,
  onEpisode,
  host,
  vrPort,
  sim,
  hostRobot,
}: {
  label: string
  episodeControl: boolean
  showFeeds: boolean
  showSettings: boolean
  showLidarCard: boolean
  policy: PolicyState | null
  onEpisode: (command: string) => void
  host: string
  vrPort: number
  sim: boolean
  hostRobot: { model: AxolModel; gripper: GripperType; jelly: JellyDesign } | null
}) {
  const [fullscreen, setFullscreen] = useState(false)
  // Relayed headset HUD state (armed confirm popup / record countdown), from
  // the camera-feed socket. Null when nothing is armed or no headset drives.
  const [hud, setHud] = useState<VrHud | null>(null)
  // The open VR-server socket from the camera-feed card, shared with the live
  // session-settings card (null while disconnected).
  const [vrSocket, setVrSocket] = useState<WebSocket | null>(null)
  // Without the feed card (sim, arms-off) the settings card connects itself.
  const ownSocket = useVrSocket(host, vrPort, showSettings && !showFeeds)
  // A sim run has its own viewer; the lidar shows the real robot's space.
  const lidarConfigured = useLidarConfigured() === true
  const showLidar = showLidarCard && lidarConfigured && !sim

  function toggleFullscreen() {
    const next = !fullscreen
    setFullscreen(next)
    if (next) {
      // Best-effort browser fullscreen on top of the overlay (we're in a
      // click handler, so the user-gesture requirement is met).
      document.documentElement.requestFullscreen?.().catch(() => {})
    }
  }

  useEffect(() => {
    if (!fullscreen) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFullscreen(false)
    }
    // Leaving browser fullscreen (Esc there never reaches our key handler)
    // also collapses the overlay, so the two stay in sync.
    const onFsChange = () => {
      if (!document.fullscreenElement) setFullscreen(false)
    }
    window.addEventListener("keydown", onKey)
    document.addEventListener("fullscreenchange", onFsChange)
    return () => {
      window.removeEventListener("keydown", onKey)
      document.removeEventListener("fullscreenchange", onFsChange)
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {})
    }
  }, [fullscreen])

  const body = (
    <>
      {episodeControl && <EpisodeControls policy={policy} onEpisode={onEpisode} hud={hud} />}
      {showFeeds && (
        <CameraFeeds
          host={host}
          vrPort={vrPort}
          expanded={fullscreen}
          onToggleFullscreen={toggleFullscreen}
          onHud={setHud}
          onSocket={setVrSocket}
        />
      )}
      {showLidar && !fullscreen && (
        <Suspense fallback={null}>
          <LidarView robot={hostRobot} socket={showFeeds ? vrSocket : ownSocket} />
        </Suspense>
      )}
      {showSettings && !fullscreen && <SessionSettings socket={showFeeds ? vrSocket : ownSocket} />}
      {hud?.confirm && <ConfirmPopup action={hud.confirm} policy={policy} />}
    </>
  )

  if (!fullscreen) return <div className="flex flex-col gap-5">{body}</div>
  return (
    // overflow-hidden: the feed grid shrinks to the leftover height instead,
    // so the episode state and every camera stay visible without scrolling.
    <div className="fixed inset-0 z-50 flex flex-col gap-3 overflow-hidden bg-[#0a0a0a] p-4 sm:p-5">
      <div className="flex items-center justify-between gap-2">
        <span className="font-mono text-xs tracking-widest text-white/40 uppercase">
          {label}: operator view
        </span>
        <Button variant="outline" size="sm" onClick={toggleFullscreen}>
          Exit fullscreen
        </Button>
      </div>
      {body}
    </div>
  )
}

export function EpisodeControls({
  policy,
  onEpisode,
  hud,
}: {
  policy: PolicyState | null
  onEpisode: (command: string) => void
  /** Relayed headset HUD state (drives the VR record-countdown readout). */
  hud: VrHud | null
}) {
  const phase = policy?.phase ?? "preparing"
  // Server-driven status/buttons when the op provides them (mirrors what the
  // headset HUD would show, so a session can be driven with the headset off);
  // the built-in run-policy set otherwise.
  const controls = policy?.controls ?? legacyControls(phase)
  const status = policy?.message ?? legacyStatus(phase)
  const quality = policy?.trackingQuality
  const controlBlocked = (command: string) =>
    ((command === "s" || command === "save") && Boolean(quality?.retakeRequired)) ||
    (command === "start" &&
      phase !== "countdown" &&
      quality !== undefined &&
      (quality.status === "checking" || quality.status === "error"))
  // Which confirm-gated command is armed and awaiting its second click — the
  // panel's stand-in for the headset's double-press save/discard confirmation.
  const [armed, setArmed] = useState<string | null>(null)
  useEffect(() => {
    if (armed == null) return
    const t = setTimeout(() => setArmed(null), CONFIRM_ARM_MS)
    return () => clearTimeout(t)
  }, [armed])
  // A phase change invalidates a pending confirmation (the episode moved on).
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setArmed(null)
  }, [phase])

  // A record countdown started from the VR controller (A press) reaches us
  // through the relayed HUD, not the op's snapshot — the backend only learns
  // about it when the headset flips to recording 3 s later. Anchor a local
  // deadline when the message arrives and tick the remaining seconds down.
  const [vrCountdownS, setVrCountdownS] = useState<number | null>(null)
  useEffect(() => {
    const remaining = hud?.countdownRemainingMs
    const deadline = remaining != null ? Date.now() + remaining : null
    const update = () =>
      setVrCountdownS(
        deadline != null ? Math.max(0, Math.ceil((deadline - Date.now()) / 1000)) : null
      )
    update()
    if (deadline == null) return
    const t = setInterval(update, 250)
    return () => clearInterval(t)
  }, [hud])

  const vrCounting = vrCountdownS != null && vrCountdownS > 0 && phase !== "recording"
  const displayPhase = vrCounting ? "countdown" : phase
  const displayStatus = vrCounting
    ? `Recording starts in ${vrCountdownS} s. Press A again to cancel.`
    : status

  // Auto-submitting inputs register a flush, so a button clicked inside the
  // debounce window still sends the text typed just before it first.
  const flushes = useRef(new Map<string, () => void>())

  function click(control: EpisodeControlSpec) {
    if (controlBlocked(control.command)) return
    for (const flush of flushes.current.values()) flush()
    if (control.confirm && armed !== control.command) {
      setArmed(control.command)
      return
    }
    setArmed(null)
    onEpisode(control.command)
  }

  const buttons = controls.filter((c) => !c.input)
  const inputs = controls.filter((c) => c.input)

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-[#eff483]/25 bg-[#eff483]/[0.04] p-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <PhaseBadge phase={displayPhase} />
          {policy?.episode != null && (
            <span className="font-heading text-lg font-semibold text-white/90">
              Episode {policy.episode}
            </span>
          )}
        </div>
        <span className="font-mono text-[0.65rem] text-white/40">
          {policy?.episodesRecorded ?? 0} saved
        </span>
      </div>
      {policy?.brief && <EpisodeBriefCard brief={policy.brief} phase={phase} />}
      {policy?.notice && (
        <div
          role="alert"
          className="rounded-lg border border-red-400/40 bg-red-400/[0.08] p-3 text-sm text-red-200"
        >
          {policy.notice.message}
        </div>
      )}
      {quality && <TrackingQualityStatus quality={quality} recording={phase === "recording"} />}
      <span className="text-sm text-white/60">{displayStatus}</span>
      {buttons.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {buttons.map((c, i) => (
            <Button
              key={c.command}
              variant={armed === c.command ? "destructive" : i === 0 ? "default" : "outline"}
              size="sm"
              onClick={() => click(c)}
              disabled={controlBlocked(c.command)}
            >
              {armed === c.command ? `Confirm: ${c.label}?` : c.label}
            </Button>
          ))}
        </div>
      )}
      {inputs.map((c) => (
        // Keyed on the placeholder too: a new target (e.g. the next saved
        // episode) resets the field even though the command stays the same.
        <EpisodeInputControl
          key={`${c.command}:${c.placeholder ?? ""}`}
          control={c}
          onEpisode={onEpisode}
          flushes={flushes}
        />
      ))}
    </div>
  )
}

function TrackingQualityStatus({
  quality,
  recording,
}: {
  quality: TrackingQuality
  recording: boolean
}) {
  const failed = quality.retakeRequired || quality.status === "error"
  const ready = quality.status === "ready" && !failed
  const controlPaused = quality.controlState === "recovering" || quality.reengageRequired
  const reasons = quality.reasons.length
    ? quality.reasons
    : quality.retakeRequired && quality.lastFault
      ? [quality.lastFault]
      : []
  const nativeFailure =
    quality.nativeFailure ||
    reasons.some((reason) =>
      /survive-cli exited|libsurvive reader (?:failed|stopped)|pysurvive stopped/.test(reason)
    )
  return (
    <div
      role={failed ? "alert" : "status"}
      aria-live={failed ? "assertive" : "polite"}
      className={cn(
        "flex flex-col gap-1 rounded-md border p-3 text-sm",
        failed
          ? "border-red-400/40 bg-red-400/10 text-red-200"
          : ready && !controlPaused
            ? "border-emerald-400/25 bg-emerald-400/5 text-emerald-200"
            : "border-amber-400/25 bg-amber-400/5 text-amber-200"
      )}
    >
      <p className="font-medium">
        {quality.retakeRequired
          ? "Tracking fault: retake required"
          : failed
            ? "Tracking quality failed"
            : ready
              ? controlPaused
                ? "Gripper control paused"
                : "Live tracking checks passed"
              : quality.status === "checking"
                ? "Checking tracking quality…"
                : "Tracking quality warning"}
      </p>
      {reasons.map((reason, index) => (
        <p key={`${index}:${reason}`}>{reason}</p>
      ))}
      {quality.retakeRequired && <p>This take cannot be saved. Discard and retake.</p>}
      {quality.controlState === "recovering" ? (
        <p>Gripper control is paused until the trackers and triggers recover.</p>
      ) : quality.reengageRequired ? (
        <p>
          Tracking has recovered, but gripper control is still off.{" "}
          {recording || quality.retakeRequired
            ? "Discard this take. When Mantis is ready, squeeze both triggers, then release them to start a new take."
            : "Squeeze both triggers, then release them to start a new take."}
        </p>
      ) : null}
      {quality.triggersLive && !quality.triggersLive.left && (
        <p>No signal from the left trigger. Check its power and CAN cable.</p>
      )}
      {quality.triggersLive && !quality.triggersLive.right && (
        <p>No signal from the right trigger. Check its power and CAN cable.</p>
      )}
      {nativeFailure ? (
        <p>
          Tracking stopped. Stop this session and start it again. If tracking keeps stopping, repair
          Lighthouse support in Mantis settings and save the session log.
        </p>
      ) : quality.calibrationRequired ? (
        <p>
          Lighthouse needs recalibrating. Stop collection, then press Recalibrate Lighthouse on the
          Tracking tab of Mantis settings. This also runs the validation needed before recording.
          Waiting for the trackers to come back into view won&apos;t clear this fault.
        </p>
      ) : quality.status === "warning" ? (
        <p>You can still record. Check the warning and keep both trackers in view.</p>
      ) : quality.status === "checking" ? (
        <p>Keep both trackers in view while the tracking checks run.</p>
      ) : !ready ? (
        <p>Bring both trackers back into view and wait for the checks to pass before you record.</p>
      ) : (
        <p className="text-xs">These checks measure tracking consistency, not absolute accuracy.</p>
      )}
      {quality.faultCount > 0 && (
        <p className="text-xs">
          {quality.faultCount} tracking {quality.faultCount === 1 ? "fault" : "faults"} since
          tracking started, including setup and idle time.
        </p>
      )}
      {!quality.retakeRequired && quality.lastEpisodeFault && (
        <p className="text-amber-200">Previous take needs a retake: {quality.lastEpisodeFault}</p>
      )}
      {quality.diagnostics && <TrackingDiagnosticStatus diagnostics={quality.diagnostics} />}
    </div>
  )
}

function TrackingDiagnosticStatus({
  diagnostics,
}: {
  diagnostics: NonNullable<TrackingQuality["diagnostics"]>
}) {
  const { state, latest_path: path, error } = diagnostics
  const message =
    error || state === "error"
      ? "Diagnostic capture unavailable."
      : state === "capturing"
        ? "Capturing tracking diagnostics. Keep this session open for 3 seconds."
        : state === "saving"
          ? "Saving tracking diagnostics. Keep this session open."
          : path
            ? "Tracking diagnostics saved. Stop this session and share the file below."
            : state === "armed"
              ? "Automatic fault capture is ready. Collect normally until a tracking fault occurs."
              : state === "waiting_for_ready"
                ? "Automatic fault capture is waiting for live tracking."
                : null
  if (!message) return null
  return (
    <div className="mt-1 border-t border-current/15 pt-2 text-xs">
      <p>{message}</p>
      {error && <p className="break-words">{error}</p>}
      {path && state !== "capturing" && state !== "saving" && (
        <p className="mt-1 break-all font-mono">{path}</p>
      )}
    </div>
  )
}

/** How long typing must pause before an `autoSubmit` input sends its text. */
const AUTO_SUBMIT_MS = 400

/**
 * A server-driven episode control rendered as a text field + submit button
 * (`input: true` on the spec): submitting posts `${command} ${text}` to
 * /api/op/episode — e.g. a downstream op's post-episode notes, where the op
 * attaches the text to the just-saved episode. The field starts from the spec's
 * `value` (the current server-side text), so an earlier submission survives
 * phase changes and can be edited; submit is disabled while the text matches
 * what the server already has.
 *
 * With `autoSubmit` there is no button: the text is sent once typing pauses
 * (Enter sends at once), and a status hint says whether the op has it yet.
 * Clearing the field sends nothing — the op keeps its last value — unless
 * the spec sets `allowEmpty`, when it sends the bare command.
 */
function EpisodeInputControl({
  control,
  onEpisode,
  flushes,
}: {
  control: EpisodeControlSpec
  onEpisode: (command: string) => void
  flushes: RefObject<Map<string, () => void>>
}) {
  const [text, setText] = useState(control.value ?? "")
  const serverValue = control.value ?? ""
  const unchanged = text.trim() === serverValue.trim()
  const auto = control.autoSubmit === true
  // The text last sent, so the debounce and a flush don't resend it while
  // the snapshot is still catching up.
  const sent = useRef(serverValue.trim())

  function submit() {
    const trimmed = text.trim()
    if (!trimmed && !control.allowEmpty) return
    if (trimmed === serverValue.trim() || trimmed === sent.current) return
    sent.current = trimmed
    onEpisode(trimmed ? `${control.command} ${trimmed}` : control.command)
  }

  const submitRef = useRef(submit)
  useEffect(() => {
    submitRef.current = submit
  })
  useEffect(() => {
    if (!auto) return
    const key = control.command
    const registry = flushes.current
    registry.set(key, () => submitRef.current())
    return () => {
      registry.delete(key)
    }
  }, [auto, control.command, flushes])
  useEffect(() => {
    if (!auto) return
    const t = setTimeout(() => submitRef.current(), AUTO_SUBMIT_MS)
    return () => clearTimeout(t)
  }, [auto, text])

  return (
    <div className="flex items-center gap-2">
      <Input
        value={text}
        placeholder={control.placeholder}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") submit()
        }}
        className="h-8 flex-1"
      />
      {auto ? (
        <span className="w-16 shrink-0 text-right text-xs text-white/45">
          {text.trim() ? (unchanged ? "Saved" : "Saving…") : ""}
        </span>
      ) : (
        <Button variant="outline" size="sm" disabled={unchanged || !text.trim()} onClick={submit}>
          {control.label}
        </Button>
      )}
    </div>
  )
}

function RunningHints({
  usesHeadset,
  mantisMode,
  mantisSource,
  dataCollection,
  session,
  isSim,
  host,
  viewerPort,
}: {
  usesHeadset: boolean
  mantisMode: boolean
  mantisSource: string
  dataCollection: boolean
  session: SessionInfo | null
  isSim: boolean
  host: string
  viewerPort: number
}) {
  if (!session || session.status !== "running") return null
  const viewerUrl = host ? `http://${host}:${viewerPort}` : ""
  // Mantis teleop is always grippers-only; tracking only runs for collection.
  const grippersOnly = mantisMode && !dataCollection
  const questMantis = mantisMode && dataCollection && mantisSource === "quest"
  const managedMantis = mantisMode && dataCollection && !questMantis
  return (
    <div className="flex flex-col gap-3">
      {grippersOnly && (
        <p className="rounded-lg border border-white/10 bg-white/[0.02] p-3 text-xs leading-relaxed text-white/45">
          Grippers only, with no tracking. When both triggers are connected and released, the
          grippers open fully to calibrate, so keep the jaws clear. Then each trigger closes its
          gripper as far as you squeeze it. Stop turns off both grippers.
        </p>
      )}
      {isSim && viewerUrl && (
        <a
          href={viewerUrl}
          target="_blank"
          rel="noreferrer"
          className={cn(buttonVariants({ variant: "outline", size: "sm" }), "w-fit")}
        >
          <ExternalLink />
          Open 3D viewer
        </a>
      )}
      {usesHeadset && !mantisMode && (
        <p className="rounded-lg border border-white/10 bg-white/[0.02] p-3 text-xs leading-relaxed text-white/45">
          Put on the headset, open <span className="text-white/70">axol.almond.bot</span>, and
          connect to <span className="font-mono text-[#eff483]">{host || "this machine"}</span>.
        </p>
      )}
      {questMantis && (
        <div className="flex flex-col gap-2 rounded-lg border border-white/10 bg-white/[0.02] p-3 text-xs leading-relaxed text-white/45">
          <p>
            On the Quest, open <span className="text-white/70">axol.almond.bot</span>, connect to{" "}
            <span className="font-mono text-[#eff483]">{host || "this machine"}</span>, then choose{" "}
            <span className="text-white/70">Enter VR</span>. Hold both controllers at the configured
            rest pose and press both grip buttons together to engage.
          </p>
          {dataCollection && (
            <p>
              Press A on the controller to start or save a take, and X to discard it. Press the same
              button again to confirm a save or discard. You can also use the episode controls
              above.
            </p>
          )}
        </div>
      )}
      {managedMantis && (
        <div className="flex flex-col gap-2 rounded-lg border border-white/10 bg-white/[0.02] p-3 text-xs leading-relaxed text-white/45">
          <p>
            This run uses Lighthouse tracking, with no headset. Turn on both trackers and keep them
            in view. When both trackers and triggers are live, hold the rigs where you want to
            start. Squeeze both triggers, then release them to engage
            {dataCollection ? " and start a take" : ""}.
          </p>
          <p>
            If a tracker loses tracking, motion pauses. When both trackers recover, squeeze and
            release both triggers again to re-engage. Press Reset above to return to rest.
          </p>
          {dataCollection && (
            <p className="text-white/65">
              While recording, fully squeeze either trigger 3 times quickly to save the take, or 4
              times to discard it. Engage the rigs before you press Start recording.
            </p>
          )}
        </div>
      )}
    </div>
  )
}

function StatusBadge({ session }: { session: SessionInfo | null }) {
  if (!session) return null
  switch (session.status) {
    case "starting":
      return <Badge variant="warning">Starting</Badge>
    case "running":
      return <Badge variant="success">Running</Badge>
    case "stopping":
      return <Badge variant="warning">Stopping</Badge>
    case "error":
      return <Badge variant="destructive">Error</Badge>
    case "exited":
      return <Badge variant={session.exitCode === 0 ? "neutral" : "destructive"}>Exited</Badge>
    default:
      return <Badge variant="neutral">{session.status}</Badge>
  }
}

function Unavailable({ spec }: { spec: CommandSpec | null }) {
  return (
    <div className="flex flex-col gap-2 rounded-lg border border-amber-400/25 bg-amber-400/[0.05] p-4 text-sm">
      <div className="flex items-center gap-2 font-medium text-amber-300/90">
        <AlertTriangle className="size-4" />
        Not available on this robot
      </div>
      <p className="text-white/55">
        This operation needs software or hardware that the Host Computer doesn&apos;t have, such as
        LeRobot, the ZED SDK or the Axol arms.
      </p>
      {spec?.error && (
        <code className="rounded bg-black/30 p-2 text-xs break-words text-white/45">
          {spec.error}
        </code>
      )}
    </div>
  )
}
