/**
 * Teleop's workspace: the headset card, the 3D view (robot, lidar map and
 * scan, fused RGB-D scene), the camera feeds, the telemetry and the
 * controls. The control panel's operation screen wraps it in the same
 * header, checklist and run details as every other operation, and starts
 * and stops the run. On an older host it is the Jog page: no headset card
 * and no scene.
 */

import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react"
import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  CircleQuestionMark,
  Crosshair,
  Eraser,
  Gamepad2,
  Hand,
  House,
  Loader2,
  Move3d,
  OctagonX,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  Square,
  Target,
  Zap,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardHeader, CardTitle } from "@/components/ui/card"
import { Select, SelectOption } from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { CameraColorSwitch } from "@/components/lidar/camera-color-switch"
import { LidarControls } from "@/components/lidar/lidar-controls"
import { MapToolbar } from "@/components/lidar/map-toolbar"
import { NavControls } from "@/components/lidar/nav-controls"
import { MapGuide } from "@/components/nav/map-guide"
import { useNavController } from "@/components/nav/use-nav-controller"
import { IDLE_NAV, navSetupHint } from "@/lib/nav-ui"
import { useLidarStream } from "@/lib/lidar-stream"
import {
  lidarStatusLine,
  loadLidarSettings,
  saveLidarSettings,
  type LidarSettings,
} from "@/lib/lidar"
import { mapStatusLine } from "@/lib/lidar-map"
import { CameraFeeds } from "@/components/camera-feeds"
import { HeadsetCard } from "@/components/teleop/headset-card"
import type { ScenePick } from "@/components/teleop/scene-layer"
import { sceneStatusLine, useSceneStream } from "@/lib/scene-stream"
import type { SceneAge } from "@/lib/scene-cloud"
import { graspFromHit, type GraspApproach } from "@/lib/grasp"
import type { SimRobot } from "@/components/sim-robot-picker"
import { useToast } from "@/components/ui/toast"
import { cn } from "@/lib/utils"
import {
  armOwner,
  cancelJogMove,
  combineHold,
  describePlanError,
  DRIVE_KEYS,
  executeJogPlan,
  goToRest,
  gamepadControls,
  IDLE_HOLD,
  keyDrive,
  NO_DRIVE,
  NO_TWIST,
  padCommand,
  planJogMove,
  reportedLiftRaised,
  useJogLink,
  viewState,
  withArmJog,
  type JogArm,
  type JogFrame,
  type JogHold,
  type JogPlan,
  type JogPose,
  type JogState,
  type GamepadMode,
  type JogTwist,
  type OtherDrive,
  type Vec3,
} from "@/lib/jog"
import { useHeldRobot, type HostRobot } from "@/lib/held-robot"
import { nudgePose, rpyDegrees } from "@/lib/jog-pose"
import {
  apiUrl,
  parseAxolModel,
  parseGripper,
  parseJellyDesign,
  type AxolModel,
  type GripperType,
  type JellyDesign,
  type JellyStatus,
  type SessionInfo,
} from "@/lib/supervisor"

const TeleopViewer = lazy(() => import("@/components/teleop/teleop-viewer"))

const JOINT_LABELS = [
  "Shoulder 1",
  "Shoulder 2",
  "Shoulder 3",
  "Elbow",
  "Wrist 1",
  "Wrist 2",
  "Wrist 3",
]
const STEPS_MM = [1, 5, 10, 25, 50]
const STEPS_DEG = [1, 5, 15, 45]
const JOG_AXES = [
  ["X", "Y", "Z"],
  ["Roll", "Pitch", "Yaw"],
] as const

type Mode = "sim" | "hardware"

/**
 * A remembered choice, read once from its Teleop key, or moved over from
 * the key the Jog page used.
 */
function loadSetting(key: string, oldKey?: string): string | null {
  try {
    const value = localStorage.getItem(key)
    if (value !== null || !oldKey) return value
    const old = localStorage.getItem(oldKey)
    if (old !== null) {
      localStorage.setItem(key, old)
      localStorage.removeItem(oldKey)
    }
    return old
  } catch {
    // Storage can be blocked: the choice lasts until reload.
    return null
  }
}

function saveSetting(key: string, value: string) {
  try {
    localStorage.setItem(key, value)
  } catch {
    // A remembered choice is a convenience.
  }
}

const MAP_KEY = "axolTeleopShowMap"
const SCAN_KEY = "axolTeleopShowScan"
const SCENE_KEY = "axolTeleopShowScene"
const SCENE_AGE_KEY = "axolTeleopSceneAge"
const FRUSTA_KEY = "axolTeleopShowFrusta"

const loadFlag = (key: string, fallback: boolean, oldKey?: string) => {
  const v = loadSetting(key, oldKey)
  return v === null ? fallback : v === "1"
}

function loadSceneAge(): SceneAge {
  const v = loadSetting(SCENE_AGE_KEY)
  return v === "live" || v === "minute" || v === "all" ? v : "all"
}

const SCENE_AGES: { value: SceneAge; label: string }[] = [
  { value: "live", label: "Live" },
  { value: "minute", label: "Last minute" },
  { value: "all", label: "All" },
]

/**
 * Whether the host has a lidar set up. Asked again when a run starts or
 * stops: a sim run brings its own simulated lidar.
 */
function useLidarConfiguredNow(running: boolean): boolean | null {
  const [configured, setConfigured] = useState<{ running: boolean; value: boolean } | null>(null)
  useEffect(() => {
    let cancelled = false
    fetch(apiUrl("/api/lidar/status"))
      .then((r) => (r.ok ? r.json() : { configured: false }))
      .then((body: { configured?: unknown }) => {
        if (!cancelled) setConfigured({ running, value: body.configured === true })
      })
      .catch(() => {
        if (!cancelled) setConfigured({ running, value: false })
      })
    return () => {
      cancelled = true
    }
  }, [running])
  return configured?.value ?? null
}

/** A toggle for one layer of the 3D view. */
function LayerChip({
  label,
  on,
  onChange,
  title,
}: {
  label: string
  on: boolean
  onChange: (on: boolean) => void
  title?: string
}) {
  return (
    <button
      type="button"
      aria-pressed={on}
      title={title}
      onClick={() => onChange(!on)}
      className={cn(
        "rounded-full border px-2.5 py-1 text-xs transition-colors",
        on
          ? "border-[#eff483]/50 bg-[#eff483]/15 text-[#eff483]"
          : "border-white/15 text-white/55 hover:border-white/30 hover:text-white/80"
      )}
    >
      {label}
    </button>
  )
}

type Edits = { epoch: string; poses: Partial<Record<JogArm, JogPose>> }

function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd className="rounded border border-white/20 bg-white/[0.06] px-1 font-mono text-[10px] text-white/70">
      {children}
    </kbd>
  )
}

/** A button that acts only while it is pressed, and always lets go. */
function HoldButton({
  label,
  icon,
  disabled,
  active,
  onHold,
  className,
  "aria-label": ariaLabel,
}: {
  label: string
  icon?: ReactNode
  disabled?: boolean
  /** Shown pressed by another control (a key or a game controller). */
  active?: boolean
  onHold: (held: boolean) => void
  className?: string
  "aria-label"?: string
}) {
  const [held, setHeld] = useState(false)
  const set = (value: boolean) => {
    setHeld(value)
    onHold(value)
  }
  return (
    <Button
      type="button"
      variant="outline"
      disabled={disabled}
      aria-pressed={held}
      aria-label={ariaLabel}
      className={cn(
        "h-11 flex-1 touch-none select-none",
        (held || active) && "border-[#eff483]/60 bg-[#eff483]/15",
        className
      )}
      onPointerDown={(event) => {
        event.currentTarget.setPointerCapture(event.pointerId)
        set(true)
      }}
      onPointerUp={() => set(false)}
      onPointerCancel={() => set(false)}
      onLostPointerCapture={() => held && set(false)}
      onKeyDown={(event) => {
        if ((event.key === " " || event.key === "Enter") && !event.repeat) set(true)
      }}
      onKeyUp={(event) => {
        if (event.key === " " || event.key === "Enter") set(false)
      }}
      onBlur={() => held && set(false)}
    >
      {icon}
      {label}
    </Button>
  )
}

function DrivePad({
  disabled,
  speed,
  shown,
  onDrive,
}: {
  disabled: boolean
  speed: number
  /** Drive from another control (forward, left; -1 to 1), shown on the knob
   * while the pad itself is not held. */
  shown: Vec3
  onDrive: (command: Vec3) => void
}) {
  const pad = useRef<HTMLDivElement>(null)
  const [knob, setKnob] = useState<[number, number] | null>(null)
  const update = (clientX: number, clientY: number) => {
    const rect = pad.current?.getBoundingClientRect()
    if (!rect) return
    const radius = rect.width / 2
    const dx = clientX - (rect.left + radius)
    const dy = clientY - (rect.top + rect.height / 2)
    const length = Math.hypot(dx, dy)
    const clip = length > radius ? radius / length : 1
    setKnob([dx * clip, dy * clip])
    onDrive(padCommand(dx, dy, radius, speed))
  }
  const release = () => {
    setKnob(null)
    onDrive([0, 0, 0])
  }
  return (
    <div
      ref={pad}
      role="application"
      aria-label="Drive pad"
      aria-disabled={disabled}
      className={cn(
        "relative size-52 shrink-0 touch-none rounded-full border border-white/15 bg-white/[0.03] select-none",
        disabled ? "opacity-40" : "cursor-grab active:cursor-grabbing"
      )}
      onPointerDown={(event) => {
        if (disabled) return
        event.currentTarget.setPointerCapture(event.pointerId)
        update(event.clientX, event.clientY)
      }}
      onPointerMove={(event) => {
        if (knob) update(event.clientX, event.clientY)
      }}
      onPointerUp={release}
      onPointerCancel={release}
      onLostPointerCapture={() => knob && release()}
    >
      <span className="absolute inset-x-6 top-1/2 h-px bg-white/10" />
      <span className="absolute inset-y-6 left-1/2 w-px bg-white/10" />
      <span className="absolute top-2 left-1/2 -translate-x-1/2 text-[10px] text-white/40">
        Forward
      </span>
      <span className="absolute bottom-2 left-1/2 -translate-x-1/2 text-[10px] text-white/40">
        Back
      </span>
      <span className="absolute top-1/2 left-2 -translate-y-1/2 text-[10px] text-white/40">
        Left
      </span>
      <span className="absolute top-1/2 right-2 -translate-y-1/2 text-[10px] text-white/40">
        Right
      </span>
      <span
        className={cn(
          "absolute top-1/2 left-1/2 size-12 rounded-full border transition-colors",
          knob || shown[0] || shown[1]
            ? "border-[#eff483]/70 bg-[#eff483]/25"
            : "border-white/20 bg-white/[0.06]"
        )}
        style={{
          // The pad is 13rem across: an outside control's full deflection
          // puts the knob 5rem from the centre.
          transform: knob
            ? `translate(calc(-50% + ${knob[0]}px), calc(-50% + ${knob[1]}px))`
            : `translate(calc(-50% + ${-shown[1] * 5}rem), calc(-50% + ${-shown[0] * 5}rem))`,
        }}
      />
    </div>
  )
}

/** Hold buttons for a gripper jog: move along and turn about x, y and z. */
function JogButtons({
  disabled,
  onJog,
}: {
  disabled: boolean
  onJog: (axis: number, sign: 1 | -1, held: boolean) => void
}) {
  return JOG_AXES.map((names, group) => (
    <div key={group} className="grid grid-cols-2 gap-1.5">
      {names.map((name, i) =>
        ([-1, 1] as const).map((sign) => (
          <HoldButton
            key={`${name}${sign}`}
            label={`${name} ${sign > 0 ? "+" : "−"}`}
            aria-label={`Jog ${name} ${sign > 0 ? "plus" : "minus"}`}
            className="h-9 flex-none text-sm"
            disabled={disabled}
            onHold={(held) => onJog(group * 3 + i, sign, held)}
          />
        ))
      )}
    </div>
  ))
}

const deg = (rad: number, digits = 1) => `${((rad * 180) / Math.PI).toFixed(digits)}°`

/** One condensed table of everything moving: both arms, the lift and the base. */
function RobotStatus({
  state,
  activeArm,
  plan,
}: {
  state: JogState | null
  activeArm: JogArm
  plan: JogPlan | null
}) {
  const arms = state?.arms
  const lift = state?.lift
  const base = state?.base
  const row = "contents"
  const name = "text-white/50"
  const value = "text-right font-mono text-white/80 tabular-nums"
  const armHeader = (side: JogArm) =>
    cn("text-right font-medium", side === activeArm ? "text-[#eff483]" : "text-white/50")
  return (
    <Card data-testid="jog-status">
      <CardHeader>
        <CardTitle>Telemetry</CardTitle>
      </CardHeader>
      <div
        className={cn(
          "grid gap-x-3 gap-y-1 text-xs",
          plan ? "grid-cols-[1fr_auto_auto_auto]" : "grid-cols-[1fr_auto_auto]"
        )}
      >
        <span className={name}>Joint</span>
        <span className={armHeader("left")}>Left</span>
        <span className={armHeader("right")}>Right</span>
        {plan && (
          <span className="text-right font-medium text-[#ff9a3c]">
            Plan {plan.arm === "left" ? "L" : "R"}
          </span>
        )}
        {JOINT_LABELS.map((label, i) => (
          <div key={label} className={row}>
            <span className={name}>{label}</span>
            <span data-testid={`joint-left-${i}`} className={value}>
              {arms ? deg(arms.left[i]) : "–"}
            </span>
            <span data-testid={`joint-right-${i}`} className={value}>
              {arms ? deg(arms.right[i]) : "–"}
            </span>
            {plan && (
              <span className="text-right font-mono text-[#ff9a3c] tabular-nums">
                {deg(plan.joints[i])}
              </span>
            )}
          </div>
        ))}
      </div>
      <div className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 border-t border-white/10 pt-3 text-xs">
        <span className={name}>Lift</span>
        <span data-testid="status-lift" className={value}>
          {lift?.raised != null
            ? `${(lift.raised * 100).toFixed(1)} % · ${(lift.velocity * 100).toFixed(2)} %/s`
            : lift
              ? "Not homed"
              : "–"}
        </span>
        <span className={name}>Base position{base?.estimated ? " (est.)" : ""}</span>
        <span data-testid="status-odometry" className={value}>
          {base ? `${base.x.toFixed(2)}, ${base.y.toFixed(2)} m · ${deg(base.yaw, 0)}` : "–"}
        </span>
        <span className={name}>Base speed</span>
        <span className={value}>
          {base
            ? `${Math.hypot(base.velocity[0], base.velocity[1]).toFixed(2)} m/s · ${deg(base.velocity[2], 0)}/s`
            : "–"}
        </span>
        <span className={name}>Wheel command</span>
        <span className={value}>
          {base ? base.command.map((c) => `${Math.round(c * 100)}`).join(" / ") + " %" : "–"}
        </span>
        {base?.fault && (
          <span className="col-span-2 text-amber-300">
            <Zap className="mr-1 inline size-3.5" />A wheel is faulted.
          </span>
        )}
      </div>
    </Card>
  )
}

export default function TeleopWorkspace({
  session: jogSession,
  sim,
  simRobot,
  hostRobot: hostRobotNow,
  video,
  jellyStatus = null,
  headsetSupported = true,
  sceneAvailable = false,
}: {
  /** The live Teleop run (Jog on an older host), or null while none is. */
  session: SessionInfo | null
  /** Whether the live run, or the next one, is in sim. */
  sim: boolean
  /** The robot a sim run simulates. */
  simRobot: SimRobot
  /** The robot this host is, once its settings have loaded. */
  hostRobot: HostRobot | null
  /** Where the camera video comes from: the Host Computer's VR server. */
  video: { host: string; vrPort: number }
  /** Jelly's idle links, polled by the control panel: the lift height while
   *  no run has the lift. */
  jellyStatus?: JellyStatus | null
  /** The host's Teleop runs the headset too (false: the Jog page of an older host). */
  headsetSupported?: boolean
  /** The host builds the 3D scene from its depth cameras. */
  sceneAvailable?: boolean
}) {
  const toast = useToast()
  const [busy, setBusy] = useState<string | null>(null)

  const [arm, setArm] = useState<JogArm>("left")
  const [edits, setEdits] = useState<Edits>({ epoch: "", poses: {} })
  const [planned, setPlanned] = useState<{ epoch: string; plan: JogPlan } | null>(null)
  const [stepMm, setStepMm] = useState(10)
  const [stepDeg, setStepDeg] = useState(15)
  const [driveSpeed, setDriveSpeed] = useState(0.5)
  const [jogFrame, setJogFrame] = useState<JogFrame>("torso")
  const [jogSpeed, setJogSpeed] = useState(0.5)
  // The arm and epoch the shown preview was asked for.
  const [previewFor, setPreviewFor] = useState<{ epoch: string; arm: JogArm } | null>(null)

  const holdRef = useRef<JogHold>({ ...IDLE_HOLD })
  const pad = useRef<Vec3>([0, 0, 0])
  const turn = useRef<-1 | 0 | 1>(0)
  const lift = useRef<-1 | 0 | 1>(0)
  const armJog = useRef<JogTwist>([...NO_TWIST])
  // The drive keys held down, and what a game controller asks for (unscaled).
  const keys = useRef(new Set<string>())
  const stick = useRef<OtherDrive>(NO_DRIVE)
  const stickTwist = useRef<JogTwist>([...NO_TWIST])
  // What the keys and the controller ask the base and lift for, unscaled, for
  // the pad's knob and the turn and lift buttons.
  const [otherDrive, setOtherDrive] = useState<OtherDrive>(NO_DRIVE)
  const pushHold = useCallback(() => {
    // The page's own controls win over the controller, and the controller
    // over the keys.
    const keyed = keyDrive(keys.current, 1)
    const stickDrives = stick.current.pad[0] !== 0 || stick.current.pad[1] !== 0
    const other: OtherDrive = {
      pad: stickDrives ? stick.current.pad : keyed.pad,
      turn: stick.current.turn || keyed.turn,
      lift: stick.current.lift || keyed.lift,
    }
    const scale = Math.max(0, Math.min(1, driveSpeed))
    const padHeld = pad.current[0] !== 0 || pad.current[1] !== 0
    const drive: Vec3 = padHeld ? pad.current : [other.pad[0] * scale, other.pad[1] * scale, 0]
    const base = combineHold(
      drive,
      turn.current || other.turn,
      lift.current || other.lift,
      driveSpeed
    )
    const twist = armJog.current.some((v) => v !== 0) ? armJog.current : stickTwist.current
    holdRef.current = withArmJog(base, arm, twist, jogFrame, jogSpeed)
    setOtherDrive((shown) =>
      shown.pad[0] === other.pad[0] &&
      shown.pad[1] === other.pad[1] &&
      shown.turn === other.turn &&
      shown.lift === other.lift
        ? shown
        : other
    )
  }, [driveSpeed, arm, jogFrame, jogSpeed])
  useEffect(() => pushHold(), [pushHold])

  const {
    state,
    connected: linkConnected,
    error: linkError,
    preview,
    requestPreview,
  } = useJogLink(true, holdRef)

  // Let go of everything when the window loses focus: a missed pointer-up
  // must never leave the base, lift or an arm running.
  useEffect(() => {
    const releaseAll = () => {
      pad.current = [0, 0, 0]
      turn.current = 0
      lift.current = 0
      armJog.current = [...NO_TWIST]
      keys.current.clear()
      stick.current = NO_DRIVE
      stickTwist.current = [...NO_TWIST]
      holdRef.current = { ...IDLE_HOLD }
      setOtherDrive(NO_DRIVE)
    }
    window.addEventListener("blur", releaseAll)
    document.addEventListener("visibilitychange", releaseAll)
    return () => {
      window.removeEventListener("blur", releaseAll)
      document.removeEventListener("visibilitychange", releaseAll)
    }
  }, [])

  const running = Boolean(state?.running && jogSession)
  const sessionMode: Mode | null = running ? (state?.mode ?? null) : null
  // The robot drawn is what the session runs, or what Start would run.
  const viewMode: Mode = sessionMode ?? (sim ? "sim" : "hardware")
  // Through a reconnect, so the view isn't rebuilt (and reframed) on a blip.
  const hostRobot = useHeldRobot(hostRobotNow)
  const sessionModel = parseAxolModel(String(jogSession?.args?.["kinematics.robot_model"] ?? ""))
  const sessionGripper = jogSession?.args?.["axol.gripper"]
  const sessionJelly = jogSession?.args?.["kinematics.jelly_design"]
  const robotModel: AxolModel =
    viewMode === "sim"
      ? sessionMode
        ? (sessionModel ?? simRobot.model)
        : simRobot.model
      : (hostRobot?.model ?? "classic")
  const gripper: GripperType =
    viewMode === "sim"
      ? sessionMode && sessionGripper != null
        ? parseGripper(sessionGripper)
        : simRobot.gripper
      : (hostRobot?.gripper ?? "parallel")
  const jelly: JellyDesign =
    viewMode === "sim"
      ? sessionMode && sessionJelly != null
        ? parseJellyDesign(sessionJelly)
        : simRobot.jelly
      : (hostRobot?.jelly ?? "standard")
  const ready = running && Boolean(state?.ready)

  // Where the real lift is, so the model stands at its height even with no
  // run (the lidar scan shows the real robot either way). A sim run's lift
  // is its own; the idle link only speaks for the real one.
  const liftNow = reportedLiftRaised(
    running ? (state ?? null) : null,
    viewMode === "hardware" ? jellyStatus : null
  )
  const [lastLift, setLastLift] = useState<{ mode: Mode; raised: number } | null>(null)
  if (liftNow != null && (lastLift?.raised !== liftNow || lastLift.mode !== viewMode))
    setLastLift({ mode: viewMode, raised: liftNow })
  const knownLift = liftNow ?? (lastLift?.mode === viewMode ? lastLift.raised : null)
  const viewerState = useMemo(
    () => viewState(running ? (state ?? null) : null, knownLift),
    [running, state, knownLift]
  )

  // The live lidar scan around the base, on a robot that has one (a sim
  // run on the parcel Jelly simulates one).
  const lidarConfigured = useLidarConfiguredNow(running)
  const lidarAvailable =
    lidarConfigured === true && (viewMode === "hardware" || sessionMode === "sim")
  const [scanOn, setScanOn] = useState(() => loadFlag(SCAN_KEY, true))
  const [lidarSettings, setLidarSettings] = useState<LidarSettings>(loadLidarSettings)
  // The lidar map around the robot, to build one while you drive.
  const [mapOn, setMapOn] = useState(() => loadFlag(MAP_KEY, false, "axolJogShowMap"))
  const toggleMap = (on: boolean) => {
    setMapOn(on)
    saveSetting(MAP_KEY, on ? "1" : "0")
  }
  const toggleScan = (on: boolean) => {
    setScanOn(on)
    saveSetting(SCAN_KEY, on ? "1" : "0")
  }

  // The fused RGB-D scene from the depth cameras, on a host that builds one.
  const [sceneOn, setSceneOn] = useState(() => loadFlag(SCENE_KEY, true))
  const [sceneAge, setSceneAge] = useState<SceneAge>(loadSceneAge)
  const [frustaOn, setFrustaOn] = useState(() => loadFlag(FRUSTA_KEY, true))
  const sceneWanted = headsetSupported && sceneAvailable && sceneOn
  const scene = useSceneStream(sceneWanted)
  const sceneFrame = scene.status?.frame ?? "base"
  const sceneLine = sceneStatusLine(scene)
  // On the lidar map, the scene needs the map's pose even with the map hidden.
  const sceneNeedsMap = sceneWanted && sceneFrame === "map"
  const lidarOn = scanOn || mapOn || sceneNeedsMap
  const {
    cloud: lidarCloud,
    status: lidarStatus,
    map: lidarMap,
    mapStatus,
    send: sendMap,
    navReplies,
  } = useLidarStream(lidarAvailable && lidarOn, 12000, {
    map: mapOn || sceneNeedsMap,
    color: lidarSettings.cameraColor,
  })
  const lidarMount = lidarStatus.mount
  // Driving to places on a saved map: pins, tools and the panel share one controller.
  const nav = lidarAvailable && mapOn ? (mapStatus?.nav ?? null) : null
  const navCtl = useNavController({
    nav: nav ?? IDLE_NAV,
    send: sendMap,
    replies: navReplies,
    robotYaw: () => (lidarMap.pose ? Math.atan2(lidarMap.pose.m[4], lidarMap.pose.m[0]) : null),
  })
  const navLayer = nav ? navCtl.layer : null
  const placing = navLayer !== null && navLayer.tool !== "select"
  const jogLidar = useMemo(
    () =>
      lidarAvailable && lidarOn
        ? {
            cloud: lidarCloud,
            settings: lidarSettings,
            mount: lidarMount,
            map: mapOn || sceneNeedsMap ? lidarMap : null,
            nav: navLayer,
            showMap: mapOn,
            showScan: scanOn,
          }
        : null,
    [
      lidarAvailable,
      lidarOn,
      lidarCloud,
      lidarSettings,
      lidarMount,
      mapOn,
      sceneNeedsMap,
      scanOn,
      lidarMap,
      navLayer,
    ]
  )
  const lidarLine = lidarStatusLine(lidarStatus)
  const mapLine = mapStatusLine(mapStatus)
  const executing = state?.execution ?? null
  // Edits and plans belong to one session and one arm pose: starting a new
  // session or finishing a move puts the targets back on the grippers.
  const epoch = `${jogSession?.id ?? ""}:${state?.lastExecution?.id ?? ""}`
  const tips = running ? state?.tips : null
  const edited = edits.epoch === epoch ? edits.poses[arm] : undefined
  const target = edited ?? tips?.[arm] ?? null
  const plan = running && planned?.epoch === epoch ? planned.plan : null
  const setPlan = (next: JogPlan | null) => setPlanned(next ? { epoch, plan: next } : null)
  // The live preview belongs to an edited target of this arm and session.
  const shownPreview =
    running &&
    edited &&
    preview?.arm === arm &&
    previewFor?.arm === arm &&
    previewFor.epoch === epoch
      ? preview
      : null

  const askPreview = (pose: JogPose) => {
    if (!running || !state?.ready) return
    requestPreview(arm, pose)
    setPreviewFor((current) =>
      current?.epoch === epoch && current.arm === arm ? current : { epoch, arm }
    )
  }
  const changeTarget = (pose: JogPose) => {
    setEdits((current) => ({
      epoch,
      poses: { ...(current.epoch === epoch ? current.poses : {}), [arm]: pose },
    }))
    setPlan(null)
    askPreview(pose)
  }
  const releaseArmJog = () => {
    armJog.current = [...NO_TWIST]
    pushHold()
  }
  const selectArm = (next: JogArm) => {
    releaseArmJog()
    setArm(next)
    setPlan(null)
  }
  const jogArm = (axis: number, sign: 1 | -1, held: boolean) => {
    const twist = [...armJog.current] as JogTwist
    twist[axis] = held ? sign : twist[axis] === sign ? 0 : twist[axis]
    armJog.current = twist
    pushHold()
    // Moving the arm makes a plan stale; a preview is solved again from
    // where the arm stops.
    if (held) {
      setPlan(null)
      setPreviewFor(null)
    } else if (edited && !armJog.current.some((v) => v !== 0)) {
      askPreview(edited)
    }
  }
  // Back on the gripper: the target follows it again, jogs included.
  const resetTarget = () => {
    setEdits((current) => {
      const poses = { ...(current.epoch === epoch ? current.poses : {}) }
      delete poses[arm]
      return { epoch, poses }
    })
    setPlan(null)
  }

  const run = async (label: string, action: () => Promise<unknown>) => {
    setBusy(label)
    try {
      await action()
    } catch (reason) {
      toast.error(reason instanceof Error ? reason.message : String(reason))
    } finally {
      setBusy(null)
    }
  }

  const planMove = () =>
    run("plan", async () => {
      if (!target) return
      setPlan(await planJogMove(arm, target))
    })
  const execute = () =>
    run("execute", async () => {
      if (plan) await executeJogPlan(plan.id)
    })
  const cancel = () => run("cancel", () => cancelJogMove())
  const rest = () =>
    run("rest", async () => {
      await goToRest()
    })

  const nudge = (kind: "move" | "turn", axis: 0 | 1 | 2, sign: 1 | -1) => {
    if (!target) return
    const amount = kind === "move" ? (sign * stepMm) / 1000 : (sign * stepDeg * Math.PI) / 180
    changeTarget(nudgePose(target, kind, axis, amount))
  }

  const planError = plan ? describePlanError(plan) : null
  const previewError = shownPreview ? describePlanError(shownPreview) : null
  const liftState = state?.lift ?? null
  const baseState = state?.base ?? null
  // The headset drives the arms while either grip is held: the page's arm
  // controls wait until both are released.
  const owner = running ? armOwner(state) : "none"
  const headset = running ? (state?.headset ?? null) : null
  const headsetDriving = owner === "headset"
  const canMoveArm = ready && Boolean(state?.hasArms) && !executing && !headsetDriving
  // The gripper the view follows while the headset drives: the selected
  // arm's if it is engaged, else the other.
  const followArm: JogArm | null = !headsetDriving
    ? null
    : headset?.engaged[arm]
      ? arm
      : headset?.engaged.left
        ? "left"
        : headset?.engaged.right
          ? "right"
          : null
  const armLimited = Boolean(state?.armJog?.[arm]?.limited)
  const canDrive = running && Boolean(baseState)
  const canLift = running && Boolean(liftState)
  // A connected controller: its id, "" for one without the standard layout,
  // or null; and what its sticks control.
  const [gamepad, setGamepad] = useState<string | null>(null)
  const [gamepadMode, setGamepadMode] = useState<GamepadMode>("drive")

  // The controls, one tab at a time. The keyboard and a controller work on
  // every tab. The lift and the base only exist on Axol on Jelly.
  const controlTabs: { key: ControlTab; label: string }[] = [
    { key: "arm", label: "Arm" },
    { key: "jog", label: "Jog" },
    ...(robotModel === "mobile"
      ? [
          { key: "lift" as const, label: "Lift" },
          { key: "drive" as const, label: "Drive" },
        ]
      : []),
    // Driving to waypoints needs the lidar. Without a saved map the tab
    // says how to choose or make one.
    ...(robotModel === "mobile" && lidarAvailable
      ? [{ key: "navigate" as const, label: "Navigate" }]
      : []),
  ]
  const [tab, setTab] = useState<ControlTab>(loadControlTab)
  const shownTab = controlTabs.some((t) => t.key === tab) ? tab : "arm"
  // Driving the base: the arms can't be moved, so the 3D view drops their controls.
  const driving = shownTab === "drive" || shownTab === "navigate"
  const selectTab = (next: ControlTab) => {
    // A map tool (Go here, Add waypoint, Set position) belongs to the Navigate tab.
    if (next !== "navigate") navCtl.cancel()
    // Navigating works on the map, so show it.
    if (next === "navigate" && !mapOn) toggleMap(true)
    setTab(next)
    saveSetting(CONTROL_TAB_KEY, next)
  }

  // Picking on the scene (Arm tab): click a point, and the target moves to
  // a gripper pose that comes in along the surface or from above.
  const [pickOn, setPickOn] = useState(false)
  const [picked, setPicked] = useState<{ epoch: string; arm: JogArm; hit: ScenePick } | null>(null)
  const [approach, setApproach] = useState<GraspApproach>("above")
  const [reach, setReach] = useState<"approach" | "grasp">("approach")
  const sceneShown = sceneWanted && scene.link === "open"
  const scenePicking = pickOn && sceneShown && shownTab === "arm" && canMoveArm
  const shownPick = picked?.epoch === epoch && picked.arm === arm ? picked.hit : null
  const aimAtPick = (
    hit: ScenePick,
    how: GraspApproach = approach,
    where: "approach" | "grasp" = reach
  ) => {
    const tip = tips?.[arm]?.quaternion ?? [0, 0, 0, 1]
    const grasp = graspFromHit(hit.point, hit.normal, tip, hit.T_torso_scene, { approach: how })
    changeTarget(where === "grasp" ? grasp.grasp : grasp.approach)
  }
  const onScenePick = (hit: ScenePick) => {
    setPicked({ epoch, arm, hit })
    aimAtPick(hit)
  }
  const teleopScene = sceneShown
    ? {
        cloud: scene.cloud,
        stream: scene.stream,
        frame: sceneFrame,
        age: sceneAge,
        frusta: frustaOn,
        picking: scenePicking,
        marker: shownPick,
        onPick: onScenePick,
      }
    : null

  // Stop everything that moves on its own: an arm move and a drive to a goal.
  // Held controls stop when they are let go.
  const stopMotion = () => {
    if (executing) cancel()
    if (navCtl.driving) navCtl.stop()
    navCtl.cancel()
    setPickOn(false)
  }
  const keyActions = useRef({ stopMotion, execute: () => {}, canExecute: false })
  useLayoutEffect(() => {
    keyActions.current = {
      stopMotion,
      execute,
      canExecute: Boolean(plan) && canMoveArm && !busy && shownTab === "arm",
    }
  })
  // Esc stops, Space executes the planned move. A focused field, button or
  // menu keeps its own keys.
  useEffect(() => {
    if (!running) return
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return
      if (event.key === "Escape") {
        keyActions.current.stopMotion()
        return
      }
      const target = event.target
      const owned =
        target instanceof HTMLElement &&
        (target.isContentEditable ||
          target.closest(
            "input, textarea, select, button, a, [role=slider], [role=listbox], [role=menu], [role=combobox], [role=tab]"
          ) !== null)
      if (event.code === "Space" && !owned && keyActions.current.canExecute) {
        event.preventDefault()
        keyActions.current.execute()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [running])
  const [helpOpen, setHelpOpen] = useState(false)

  // Drive the base and the lift from the keyboard: W A S D move, the left
  // and right arrows turn, the up and down arrows raise and lower the lift.
  // Typing in a field, a focused slider or menu, and shortcuts with a
  // modifier key are left alone.
  useEffect(() => {
    if (!canDrive && !canLift) {
      if (keys.current.size) {
        keys.current.clear()
        pushHold()
      }
      return
    }
    const ownsKeys = (target: EventTarget | null) =>
      target instanceof HTMLElement &&
      (target.isContentEditable ||
        target.closest(
          "input, textarea, select, [role=slider], [role=listbox], [role=menu], [role=combobox]"
        ) !== null)
    const down = (event: KeyboardEvent) => {
      if (!DRIVE_KEYS.has(event.code)) return
      if (event.ctrlKey || event.metaKey || event.altKey || ownsKeys(event.target)) return
      event.preventDefault()
      if (keys.current.has(event.code)) return
      keys.current.add(event.code)
      pushHold()
    }
    const up = (event: KeyboardEvent) => {
      if (keys.current.delete(event.code)) pushHold()
    }
    window.addEventListener("keydown", down)
    window.addEventListener("keyup", up)
    return () => {
      window.removeEventListener("keydown", down)
      window.removeEventListener("keyup", up)
    }
  }, [canDrive, canLift, pushHold])

  // Drive Jelly, the lift and the selected gripper from a game controller in
  // the standard layout (see gamepadControls). It acts only while this page
  // has focus, and lets go when the controller is unplugged.
  useEffect(() => {
    if (typeof navigator === "undefined" || !navigator.getGamepads) return
    let frame = 0
    let picked: JogArm | null = null
    const poll = () => {
      frame = requestAnimationFrame(poll)
      const pads = Array.from(navigator.getGamepads()).filter(
        (gp): gp is Gamepad => gp !== null && gp.connected
      )
      const gp = pads.find((p) => p.mapping === "standard") ?? null
      setGamepad(gp ? gp.id : pads.length ? "" : null)
      const focused = document.hasFocus() && document.visibilityState === "visible"
      const read = gp && focused ? gamepadControls(gp.axes, gp.buttons) : null
      setGamepadMode(read?.mode ?? "drive")
      // Pick an arm on the press, not while it is held.
      if (read?.pick && read.pick !== picked && canMoveArm) setArm(read.pick)
      picked = read?.pick ?? null
      const next: OtherDrive = read
        ? {
            pad: canDrive ? read.drive.pad : [0, 0, 0],
            turn: canDrive ? read.drive.turn : 0,
            lift: canLift ? read.drive.lift : 0,
          }
        : NO_DRIVE
      const twist: JogTwist = read && canMoveArm ? read.twist : [...NO_TWIST]
      const last = stick.current
      const moved = (a: number, b: number) => Math.abs(a - b) > 0.01 || (a === 0) !== (b === 0)
      if (
        moved(next.pad[0], last.pad[0]) ||
        moved(next.pad[1], last.pad[1]) ||
        moved(next.turn, last.turn) ||
        next.lift !== last.lift ||
        twist.some((v, i) => moved(v, stickTwist.current[i]))
      ) {
        stick.current = next
        stickTwist.current = twist
        pushHold()
      }
    }
    frame = requestAnimationFrame(poll)
    return () => {
      cancelAnimationFrame(frame)
      stick.current = NO_DRIVE
      stickTwist.current = [...NO_TWIST]
      pushHold()
    }
  }, [canDrive, canLift, canMoveArm, pushHold])
  // Problems with a live run: the page lost its link to Jog, or the IK
  // solver failed. Start and stop errors show like any operation's.
  const runProblem = jogSession ? (state?.solverError ?? linkError) : null
  const lostLink = Boolean(jogSession) && running && !linkConnected
  // Live camera feeds, shown beside the 3D view while jogging the robot.
  const showCameras = running && sessionMode === "hardware"

  return (
    <div className="flex min-w-0 flex-col gap-6">
      {runProblem && (
        <div
          role="alert"
          className="rounded-lg border border-amber-400/25 bg-amber-400/[0.06] px-4 py-3 text-sm text-amber-200"
        >
          {runProblem}
        </div>
      )}
      {!jogSession && !sim && (
        <p className="text-sm text-white/50">
          On the robot, the arms hold their pose when {headsetSupported ? "Teleop" : "Jog"} starts.
          They move when you press <strong className="text-white/80">Execute move</strong> or hold a
          jog button{headsetSupported ? ", or hold both grips on the headset controllers" : ""}. The
          lift and base move only while you hold their controls.
        </p>
      )}

      {(headsetSupported || running) && (
        <div className="flex flex-col gap-3 lg:flex-row lg:items-stretch">
          {headsetSupported && (
            <div className="min-w-0 flex-1">
              <HeadsetCard headset={headset} owner={owner} running={running} />
            </div>
          )}
          {running && (
            <Button
              variant="destructive"
              size="lg"
              onClick={stopMotion}
              className="h-auto min-h-11 lg:w-44"
              title="Stop an arm move or a drive to a goal. Held controls stop when you let go."
            >
              <OctagonX /> Stop motion <Kbd>Esc</Kbd>
            </Button>
          )}
        </div>
      )}

      {/* One grid in every layout, so the 3D view keeps its state when the
          cameras appear. With cameras, the view and the feeds share the top
          row and the status and controls move to a row below. */}
      <div
        className={cn(
          "grid gap-6 lg:items-start",
          showCameras ? "lg:grid-cols-2" : "lg:grid-cols-[minmax(0,1fr)_380px]"
        )}
      >
        <Card className="min-w-0 gap-0 overflow-hidden p-0">
          <div
            className={cn(
              "relative",
              running ? "h-[clamp(420px,72vh,1000px)]" : "h-[clamp(420px,64vh,680px)]",
              (placing || scenePicking) && "cursor-crosshair"
            )}
          >
            <Suspense
              fallback={
                <div className="flex h-full items-center justify-center gap-2 text-sm text-white/45">
                  <Loader2 className="size-4 animate-spin" /> Loading the 3D view…
                </div>
              }
            >
              <TeleopViewer
                key={`${robotModel}:${gripper}:${jelly}`}
                robotModel={robotModel}
                gripper={gripper}
                jelly={jelly}
                state={viewerState}
                plan={plan}
                preview={shownPreview}
                activeArm={arm}
                target={canMoveArm || plan ? target : null}
                onTargetChange={changeTarget}
                onSelectArm={selectArm}
                lidar={jogLidar}
                armControls={!driving}
                scene={teleopScene}
                followArm={followArm}
              />
            </Suspense>
            {scenePicking && (
              <div className="pointer-events-none absolute inset-x-0 top-3 flex justify-center">
                <span className="flex items-center gap-2 rounded-full border border-[#eff483]/40 bg-black/70 px-3 py-1.5 text-xs text-[#eff483]">
                  <Crosshair className="size-3.5" /> Click a point on the scene to aim the {arm}{" "}
                  gripper there.
                </span>
              </div>
            )}
            {lostLink && (
              <div className="pointer-events-none absolute inset-x-0 bottom-3 flex justify-center">
                <span className="flex items-center gap-2 rounded-full border border-amber-400/30 bg-black/70 px-3 py-1.5 text-xs text-amber-200">
                  <Loader2 className="size-3.5 animate-spin" /> Reconnecting to the robot…
                </span>
              </div>
            )}
            {running && !ready && (
              <div className="pointer-events-none absolute inset-x-0 top-3 flex justify-center">
                <span className="flex items-center gap-2 rounded-full border border-white/10 bg-black/60 px-3 py-1.5 text-xs text-white/70">
                  <Loader2 className="size-3.5 animate-spin" /> Starting the IK solver…
                </span>
              </div>
            )}
            {!running && (
              <div className="pointer-events-none absolute inset-x-0 bottom-3 flex justify-center">
                <span className="rounded-full border border-white/10 bg-black/60 px-3 py-1.5 text-xs text-white/70">
                  Press Start to drive Axol.
                </span>
              </div>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2 border-t border-white/10 px-4 py-3 text-xs text-white/50">
            <Move3d className="size-4" />
            {driving
              ? "Drag to orbit, scroll to zoom."
              : "Drag the gizmo arrows to move the target and its rings to turn it. Drag empty space to orbit, scroll to zoom."}
            {target && !driving && (
              <>
                <span data-testid="jog-target" className="font-mono text-white/70 tabular-nums">
                  Target {target.position.map((v) => (v * 1000).toFixed(0)).join(", ")} mm
                </span>
                <span
                  data-testid="jog-target-rpy"
                  className="font-mono text-white/70 tabular-nums"
                  title="Roll, pitch and yaw in the robot's axes"
                >
                  {rpyDegrees(target.quaternion)
                    .map((v) => v.toFixed(0))
                    .join(", ")}
                  °
                </span>
              </>
            )}
            {plan && planError && (
              <span
                className={cn("ml-auto", plan.reachable ? "text-emerald-300" : "text-amber-300")}
              >
                {plan.reachable
                  ? `Reaches the target in ${plan.duration.toFixed(1)} s`
                  : `Closest reachable pose: ${planError.mm.toFixed(0)} mm and ${planError.degrees.toFixed(0)}° from the target`}
              </span>
            )}
            {!plan && shownPreview && previewError && (
              <span
                data-testid="jog-preview"
                className={cn(
                  "ml-auto",
                  shownPreview.reachable ? "text-emerald-300" : "text-amber-300"
                )}
              >
                {shownPreview.reachable
                  ? "Preview: the gripper reaches the target"
                  : `Preview: closest pose is ${previewError.mm.toFixed(0)} mm and ${previewError.degrees.toFixed(0)}° away`}
              </span>
            )}
          </div>
          {(lidarAvailable || (headsetSupported && sceneAvailable)) && (
            <div className="flex flex-col gap-3 border-t border-white/10 px-4 py-3">
              <div
                role="group"
                aria-label="Layers"
                className="flex flex-wrap items-center gap-2 text-xs text-white/55"
              >
                <span className="text-[11px] tracking-wide text-white/40 uppercase">Layers</span>
                {lidarAvailable && (
                  <>
                    <LayerChip
                      label="Scan"
                      on={scanOn}
                      onChange={toggleScan}
                      title="What the lidar sees now"
                    />
                    <LayerChip
                      label="Map"
                      on={mapOn}
                      onChange={toggleMap}
                      title="Build a map as you drive, or find the robot on a saved map"
                    />
                  </>
                )}
                {headsetSupported && sceneAvailable && (
                  <>
                    <LayerChip
                      label="Scene"
                      on={sceneOn}
                      onChange={(on) => {
                        setSceneOn(on)
                        saveSetting(SCENE_KEY, on ? "1" : "0")
                        if (!on) setPickOn(false)
                      }}
                      title="The 3D scene built from the depth cameras"
                    />
                    {sceneOn && (
                      <>
                        <LayerChip
                          label="Cameras"
                          on={frustaOn}
                          onChange={(on) => {
                            setFrustaOn(on)
                            saveSetting(FRUSTA_KEY, on ? "1" : "0")
                          }}
                          title="Where each depth camera looks"
                        />
                        <label className="ml-auto flex items-center gap-2">
                          Scene age
                          <Select
                            aria-label="Scene age"
                            className="h-7 w-32 text-xs"
                            value={sceneAge}
                            onChange={(event) => {
                              const next = event.target.value as SceneAge
                              setSceneAge(next)
                              saveSetting(SCENE_AGE_KEY, next)
                            }}
                          >
                            {SCENE_AGES.map((a) => (
                              <SelectOption key={a.value} value={a.value} label={a.label} />
                            ))}
                          </Select>
                        </label>
                      </>
                    )}
                  </>
                )}
              </div>
              {headsetSupported && sceneAvailable && sceneOn && (
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span
                    data-testid="scene-status"
                    className={cn(
                      "flex items-center gap-1.5",
                      sceneLine.tone === "bad"
                        ? "text-amber-300"
                        : sceneLine.tone === "ok"
                          ? "text-white/55"
                          : "text-white/45"
                    )}
                  >
                    {sceneLine.tone === "wait" && <Loader2 className="size-3.5 animate-spin" />}
                    {sceneLine.text}
                  </span>
                  {sceneShown && scene.status && scene.status.state !== "off" && (
                    <span className="ml-auto flex gap-1.5">
                      <Button
                        variant="ghost"
                        size="sm"
                        className="h-7 px-2 text-xs"
                        onClick={() => scene.stream.pause(scene.status?.state !== "paused")}
                        title="Stop adding to the scene, or start again"
                      >
                        {scene.status.state === "paused" ? <Play /> : <Pause />}
                        {scene.status.state === "paused" ? "Resume scene" : "Pause scene"}
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        className="h-7 px-2 text-xs"
                        onClick={() => {
                          scene.stream.reset()
                          setPicked(null)
                        }}
                        title="Forget the scene and build it again from what the cameras see now"
                      >
                        <Eraser /> Clear scene
                      </Button>
                    </span>
                  )}
                </div>
              )}
              {lidarAvailable && scanOn && (
                <div className="flex flex-col gap-2">
                  <div className="flex items-center gap-3 text-xs text-white/55">
                    <span>Scan</span>
                    <span
                      className={cn(
                        "ml-auto text-right",
                        lidarLine.tone === "bad"
                          ? "text-amber-300"
                          : "font-mono text-[0.65rem] text-white/40"
                      )}
                    >
                      {lidarLine.text}
                    </span>
                  </div>
                  <CameraColorSwitch
                    checked={lidarSettings.cameraColor}
                    onChange={(on) => {
                      const next = { ...lidarSettings, cameraColor: on }
                      setLidarSettings(next)
                      saveLidarSettings(next)
                    }}
                    status={lidarStatus.color}
                  />
                </div>
              )}
              {lidarAvailable && mapOn && (
                <div className="flex flex-col gap-2">
                  <div className="flex items-center gap-3 text-xs text-white/55">
                    <span>Map</span>
                    <span
                      className={cn(
                        "ml-auto flex items-center gap-1 text-right",
                        mapLine.tone === "bad" ? "text-amber-300" : "text-white/45"
                      )}
                    >
                      {mapLine.tone === "wait" && <Loader2 className="size-3.5 animate-spin" />}
                      {mapLine.text}
                    </span>
                  </div>
                  {/* The Navigate tab shows the map choice itself until a
                      saved map is open. */}
                  {!(shownTab === "navigate" && !nav) && (
                    <MapToolbar enabled label={false} mapStatus={mapStatus} send={sendMap} />
                  )}
                  {canDrive && !nav && shownTab !== "navigate" && (
                    <MapGuide mapStatus={mapStatus} />
                  )}
                </div>
              )}
              {lidarAvailable && (scanOn || mapOn) && (
                <LidarControls
                  settings={lidarSettings}
                  onChange={(next) => {
                    setLidarSettings(next)
                    saveLidarSettings(next)
                  }}
                />
              )}
            </div>
          )}
        </Card>

        {showCameras && (
          <div className="min-w-0">
            <CameraFeeds host={video.host} vrPort={video.vrPort} />
          </div>
        )}

        <div
          className={cn(
            "flex min-w-0 flex-col gap-6",
            showCameras && "lg:col-span-2 lg:grid lg:grid-cols-2 lg:items-start"
          )}
        >
          <RobotStatus state={running ? (state ?? null) : null} activeArm={arm} plan={plan} />

          <Card>
            <div className="flex items-center gap-2">
              <div
                role="tablist"
                aria-label="Controls"
                className="flex min-w-0 flex-1 flex-wrap rounded-lg border border-white/10 bg-white/[0.02] p-0.5"
              >
                {controlTabs.map((t) => (
                  <button
                    key={t.key}
                    type="button"
                    role="tab"
                    aria-selected={shownTab === t.key}
                    onClick={() => selectTab(t.key)}
                    className={cn(
                      "flex-1 rounded-md px-2.5 py-1.5 text-xs whitespace-nowrap transition-colors",
                      shownTab === t.key
                        ? "bg-[#eff483]/10 text-[#eff483]"
                        : "text-white/55 hover:bg-white/[0.05] hover:text-white/85"
                    )}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
              <Button
                variant="ghost"
                size="sm"
                aria-expanded={helpOpen}
                aria-label="Controls help"
                title="Keyboard and controller"
                onClick={() => setHelpOpen((open) => !open)}
                className={cn("shrink-0 px-2", helpOpen && "text-[#eff483]")}
              >
                <CircleQuestionMark />
                <ChevronDown className={cn("transition-transform", helpOpen && "rotate-180")} />
              </Button>
            </div>
            {gamepad !== null && (
              <p role="status" className="flex items-center gap-1.5 text-[11px] text-white/45">
                <Gamepad2 className="size-3.5" />
                {gamepad === ""
                  ? "Controller not supported. Open the help for what to do."
                  : gamepadMode === "move"
                    ? `Controller: moving the ${arm} gripper`
                    : gamepadMode === "turn"
                      ? `Controller: turning the ${arm} gripper`
                      : "Controller connected"}
              </p>
            )}
            {helpOpen && <ControlsHelp gamepad={gamepad} />}

            {headsetDriving && (shownTab === "arm" || shownTab === "jog") && (
              <p
                role="status"
                data-testid="headset-driving"
                className="rounded-lg border border-[#eff483]/30 bg-[#eff483]/[0.06] px-3 py-2 text-xs text-[#eff483]"
              >
                The headset is driving the arms. Release both grips to use this page.
              </p>
            )}

            {shownTab === "arm" && !headsetDriving && (
              <div role="tabpanel" aria-label="Arm" className="flex flex-col gap-4">
                <p className="text-xs text-white/50">
                  Plan a move of one gripper to the target, then execute it.
                </p>
                {sceneShown && (
                  <div className="flex flex-col gap-2 rounded-lg border border-white/10 bg-white/[0.02] p-3">
                    <div className="flex items-center gap-2">
                      <Button
                        variant={pickOn ? "default" : "outline"}
                        size="sm"
                        aria-pressed={pickOn}
                        onClick={() => setPickOn((on) => !on)}
                        disabled={!canMoveArm}
                      >
                        <Crosshair /> {pickOn ? "Stop picking" : "Pick on scene"}
                      </Button>
                      <span className="text-[11px] text-white/45">
                        {shownPick
                          ? shownPick.source === "server"
                            ? "Point picked. Check the preview, then plan the move."
                            : "Point picked from the view. Check the preview, then plan the move."
                          : "Click an object in the 3D view to aim the gripper at it."}
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <label className="flex flex-col gap-1 text-xs text-white/55">
                        Approach
                        <Select
                          aria-label="Approach"
                          value={approach}
                          onChange={(event) => {
                            const next = event.target.value as GraspApproach
                            setApproach(next)
                            if (shownPick) aimAtPick(shownPick, next, reach)
                          }}
                        >
                          <SelectOption value="above" label="From above" />
                          <SelectOption value="surface" label="Along surface" />
                        </Select>
                      </label>
                      <label className="flex flex-col gap-1 text-xs text-white/55">
                        Stop at
                        <Select
                          aria-label="Stop at"
                          value={reach}
                          onChange={(event) => {
                            const next = event.target.value as "approach" | "grasp"
                            setReach(next)
                            if (shownPick) aimAtPick(shownPick, approach, next)
                          }}
                        >
                          <SelectOption value="approach" label="10 cm before" />
                          <SelectOption value="grasp" label="The point" />
                        </Select>
                      </label>
                    </div>
                  </div>
                )}
                <label className="flex flex-col gap-1 text-xs text-white/55">
                  Arm
                  <Select
                    aria-label="Arm"
                    value={arm}
                    onChange={(event) => selectArm(event.target.value as JogArm)}
                  >
                    <SelectOption value="left" label="Left" />
                    <SelectOption value="right" label="Right" />
                  </Select>
                </label>
                <div className="flex gap-2">
                  <Button
                    className="flex-1"
                    onClick={planMove}
                    disabled={!canMoveArm || !target || Boolean(busy)}
                  >
                    {busy === "plan" ? <Loader2 className="animate-spin" /> : <Target />} Plan move
                  </Button>
                  {executing ? (
                    <Button variant="destructive" className="flex-1" onClick={cancel}>
                      <Square /> Stop move
                    </Button>
                  ) : (
                    <Button
                      className="flex-1"
                      onClick={execute}
                      disabled={!plan || !canMoveArm || Boolean(busy)}
                    >
                      {busy === "execute" ? <Loader2 className="animate-spin" /> : <Play />} Execute
                      move
                    </Button>
                  )}
                </div>
                {executing && (
                  <div
                    className="h-1.5 overflow-hidden rounded-full bg-white/10"
                    aria-label="Move progress"
                  >
                    <div
                      className="h-full bg-[#eff483]"
                      style={{ width: `${Math.round(executing.progress * 100)}%` }}
                    />
                  </div>
                )}
                <div className="flex gap-2">
                  <Button
                    variant="outline"
                    className="flex-1"
                    onClick={() => {
                      resetTarget()
                      setPicked(null)
                    }}
                    disabled={!canMoveArm}
                  >
                    <RotateCcw /> Reset target
                  </Button>
                  <Button
                    variant="outline"
                    className="flex-1"
                    onClick={rest}
                    disabled={!canMoveArm || Boolean(busy)}
                    title="Move both arms to the rest pose. Stop move halts it."
                  >
                    {busy === "rest" ? <Loader2 className="animate-spin" /> : <House />} Go to rest
                  </Button>
                </div>
                <div className="flex flex-col gap-2 border-t border-white/10 pt-4">
                  <div className="flex items-center justify-between text-xs text-white/55">
                    <span>Move target</span>
                    <Select
                      aria-label="Move step"
                      className="h-8 w-24"
                      value={stepMm}
                      onChange={(event) => setStepMm(Number(event.target.value))}
                    >
                      {STEPS_MM.map((mm) => (
                        <SelectOption key={mm} value={String(mm)} label={`${mm} mm`} />
                      ))}
                    </Select>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(["X", "Y", "Z"] as const).map((name, axis) =>
                      ([-1, 1] as const).map((sign) => (
                        <Button
                          key={`${name}${sign}`}
                          variant="outline"
                          size="sm"
                          disabled={!canMoveArm || !target}
                          onClick={() => nudge("move", axis as 0 | 1 | 2, sign)}
                        >
                          {name} {sign > 0 ? "+" : "−"}
                        </Button>
                      ))
                    )}
                  </div>
                  <div className="mt-1 flex items-center justify-between text-xs text-white/55">
                    <span>Turn target</span>
                    <Select
                      aria-label="Turn step"
                      className="h-8 w-24"
                      value={stepDeg}
                      onChange={(event) => setStepDeg(Number(event.target.value))}
                    >
                      {STEPS_DEG.map((deg) => (
                        <SelectOption key={deg} value={String(deg)} label={`${deg}°`} />
                      ))}
                    </Select>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(["Roll", "Pitch", "Yaw"] as const).map((name, axis) =>
                      ([-1, 1] as const).map((sign) => (
                        <Button
                          key={`${name}${sign}`}
                          variant="outline"
                          size="sm"
                          disabled={!canMoveArm || !target}
                          onClick={() => nudge("turn", axis as 0 | 1 | 2, sign)}
                        >
                          {name} {sign > 0 ? "+" : "−"}
                        </Button>
                      ))
                    )}
                  </div>
                  <p className="text-[11px] text-white/40">
                    X is forward, Y is left and Z is up. Turns are about the gripper.
                  </p>
                </div>
              </div>
            )}

            {shownTab === "jog" && !headsetDriving && (
              <div role="tabpanel" aria-label="Jog" className="flex flex-col gap-4">
                <p className="text-xs text-white/50">
                  Hold a button to move the {arm} gripper. It stops when you let go.
                </p>
                <div className="grid grid-cols-2 gap-2">
                  <label className="flex flex-col gap-1 text-xs text-white/55">
                    Axes
                    <Select
                      aria-label="Jog axes"
                      value={jogFrame}
                      onChange={(event) => setJogFrame(event.target.value as JogFrame)}
                    >
                      <SelectOption value="torso" label="Robot" />
                      <SelectOption value="gripper" label="Gripper" />
                    </Select>
                  </label>
                  <label className="flex flex-col gap-1 text-xs text-white/55">
                    Speed
                    <Slider
                      aria-label="Jog speed"
                      className="h-9"
                      value={jogSpeed}
                      min={0.1}
                      max={1}
                      step={0.05}
                      onChange={setJogSpeed}
                      format={(v) => `${Math.round(v * 100)} %`}
                    />
                  </label>
                </div>
                <JogButtons disabled={!canMoveArm} onJog={jogArm} />
                {armLimited && (
                  <p className="text-xs text-amber-300" role="status">
                    <Hand className="mr-1 inline size-3.5" />
                    The {arm} gripper can't move further this way.
                  </p>
                )}
                <p className="text-[11px] text-white/40">
                  {jogFrame === "torso"
                    ? "X is forward, Y is left and Z is up. Turns are about the gripper tip."
                    : "The axes turn with the gripper. The fingers point along Z −."}
                </p>
              </div>
            )}

            {shownTab === "lift" && (
              <div role="tabpanel" aria-label="Lift" className="flex flex-col gap-4">
                <p className="text-xs text-white/50">
                  Hold a button to raise or lower the lift. It stops when you let go.
                </p>
                <div className="flex gap-2">
                  <HoldButton
                    label="Raise"
                    icon={<ArrowUp />}
                    disabled={!canLift}
                    active={canLift && otherDrive.lift > 0}
                    onHold={(held) => {
                      lift.current = held ? 1 : 0
                      pushHold()
                    }}
                  />
                  <HoldButton
                    label="Lower"
                    icon={<ArrowDown />}
                    disabled={!canLift}
                    active={canLift && otherDrive.lift < 0}
                    onHold={(held) => {
                      lift.current = held ? -1 : 0
                      pushHold()
                    }}
                  />
                </div>
                {liftState?.raised != null && (
                  <div
                    className="h-2 overflow-hidden rounded-full bg-white/10"
                    aria-label="Lift height"
                  >
                    <div
                      className="h-full bg-[#eff483]/80"
                      style={{ width: `${liftState.raised * 100}%` }}
                    />
                  </div>
                )}
              </div>
            )}

            {shownTab === "drive" && (
              <div role="tabpanel" aria-label="Drive" className="flex flex-col gap-4">
                <p className="text-xs text-white/50">
                  Hold the pad to drive Jelly. It speeds up and slows down smoothly.
                </p>
                <div className="flex flex-col items-center gap-4">
                  <DrivePad
                    disabled={!canDrive}
                    speed={driveSpeed}
                    shown={otherDrive.pad}
                    onDrive={(command) => {
                      pad.current = command
                      pushHold()
                    }}
                  />
                  <div className="flex w-full flex-col gap-3">
                    <label className="flex flex-col gap-1 text-xs text-white/55">
                      Speed limit
                      <Slider
                        aria-label="Speed limit"
                        value={driveSpeed}
                        min={0.1}
                        max={1}
                        step={0.05}
                        onChange={setDriveSpeed}
                        format={(v) => `${Math.round(v * 100)} %`}
                      />
                    </label>
                    <div className="flex gap-2">
                      <HoldButton
                        label="Turn left"
                        icon={<RotateCcw />}
                        disabled={!canDrive}
                        active={canDrive && otherDrive.turn > 0}
                        onHold={(held) => {
                          turn.current = held ? 1 : 0
                          pushHold()
                        }}
                      />
                      <HoldButton
                        label="Turn right"
                        icon={<RotateCw />}
                        disabled={!canDrive}
                        active={canDrive && otherDrive.turn < 0}
                        onHold={(held) => {
                          turn.current = held ? -1 : 0
                          pushHold()
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            )}

            {shownTab === "navigate" && (
              <div role="tabpanel" aria-label="Navigate" className="flex flex-col gap-4">
                {nav ? (
                  <NavControls ctl={navCtl} />
                ) : !mapOn || !mapStatus ? (
                  <p className="flex items-center gap-2 text-sm text-white/55">
                    <Loader2 className="size-4 animate-spin" />
                    Loading the map…
                  </p>
                ) : (
                  <div className="flex flex-col gap-3" data-testid="nav-setup">
                    <p className="text-sm text-white/75">
                      Choose a saved map to drive to waypoints.
                    </p>
                    <MapToolbar enabled mapStatus={mapStatus} send={sendMap} />
                    <p className="text-xs text-white/50">{navSetupHint(mapStatus)}</p>
                  </div>
                )}
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  )
}

type ControlTab = "arm" | "jog" | "lift" | "drive" | "navigate"
const CONTROL_TAB_KEY = "axolTeleopTab"
const CONTROL_TABS: readonly string[] = ["arm", "jog", "lift", "drive", "navigate"]

function loadControlTab(): ControlTab {
  const saved = loadSetting(CONTROL_TAB_KEY, "axolJogTab")
  return saved && CONTROL_TABS.includes(saved) ? (saved as ControlTab) : "arm"
}

/** The keyboard and controller guide, opened from the controls' help button. */
function ControlsHelp({ gamepad }: { gamepad: string | null }) {
  return (
    <div className="flex flex-col gap-3 rounded-lg border border-white/10 bg-white/[0.02] p-3 text-xs text-white/60">
      <ControlList
        title="Keyboard"
        rows={[
          [<KeyCombo key="k" keys={["W", "A", "S", "D"]} />, "Drive Jelly"],
          [<KeyCombo key="k" keys={["Left", "Right"]} />, "Turn Jelly in place"],
          [<KeyCombo key="k" keys={["Up", "Down"]} />, "Raise or lower the lift"],
        ]}
      />
      <ControlList
        title="Controller"
        rows={[
          ["Left stick", "Drive Jelly"],
          ["Right stick", "Turn Jelly in place"],
          ["D-pad up and down", "Raise or lower the lift"],
          ["D-pad left and right", "Choose the left or right arm"],
          ["Hold LT", "Move the gripper: left stick across, right stick up and down"],
          ["Hold RT", "Turn the gripper: left stick tilts, right stick turns"],
        ]}
      />
      <p className="text-[11px] text-white/45">
        {gamepad === ""
          ? "The browser can't read this controller's buttons. On a Logitech controller, move the switch on the back to the other letter (D on a Mac), then press a button."
          : gamepad === null
            ? "To use a game controller, plug it in, click this page and press any button on it."
            : "The gripper moves along the axes and at the speed set on the Jog tab."}{" "}
        Everything stops when you let go or leave this page.
      </p>
    </div>
  )
}

function KeyCombo({ keys }: { keys: string[] }) {
  return (
    <span className="flex flex-wrap gap-1">
      {keys.map((k) => (
        <Kbd key={k}>{k}</Kbd>
      ))}
    </span>
  )
}

function ControlList({ title, rows }: { title: string; rows: [ReactNode, string][] }) {
  return (
    <div className="flex flex-col gap-2">
      <span className="text-[11px] font-medium tracking-wide text-white/40 uppercase">{title}</span>
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5">
        {rows.map(([control, action], i) => (
          <div key={i} className="contents">
            <dt className="text-white/80">{control}</dt>
            <dd>{action}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}
