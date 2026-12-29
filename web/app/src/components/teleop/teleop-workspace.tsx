/**
 * Teleop's workspace: the 3D view (robot, lidar map and scan, fused RGB-D
 * scene) with the camera feeds floating on it, and beside it the headset
 * card, the controls and the telemetry. The view's toolbars hold **View
 * from**, the layers, the camera panels, the session settings, **Stop
 * motion** and **Full screen**, which fills the window with the view and
 * floats the controls on it. The control panel's operation screen wraps it
 * in the same header, checklist and run details as every other operation,
 * and starts and stops the run. On an older host it is the Jog page: no
 * headset card and no scene.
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
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ChevronDown,
  CircleQuestionMark,
  Crosshair,
  Eraser,
  Activity,
  Gamepad2,
  Hand,
  House,
  Layers as LayersIcon,
  Loader2,
  Maximize2,
  Minimize2,
  Move3d,
  OctagonX,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  ShieldCheck,
  SlidersHorizontal,
  ScanEye,
  Square,
  Target,
  Video,
  VideoOff,
  Zap,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { Select, SelectOption } from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { Switch } from "@/components/ui/switch"
import { LidarControls } from "@/components/lidar/lidar-controls"
import { MapToolbar } from "@/components/lidar/map-toolbar"
import { NavControls } from "@/components/lidar/nav-controls"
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
import { SessionSettings } from "@/components/session-settings"
import { AgentBubble } from "@/components/teleop/agent-chat"
import { CameraPanels } from "@/components/teleop/camera-panels"
import { HeadsetCard, HeadsetPopover } from "@/components/teleop/headset-card"
import { OverlayPopover, TOOLBAR_BUTTON } from "@/components/teleop/overlay"
import { FEED_ASPECT, useCameraFeeds } from "@/lib/camera-feeds"
import { authorizeCert } from "@/lib/cert-accept"
import { useVrSocket, vrHostname } from "@/lib/vr-socket"
import {
  anyPanelShown,
  defaultPlace,
  loadPanelLayout,
  savePanelLayout,
  toggleAllPanels,
  type PanelLayout,
} from "@/lib/floating-panels"
import {
  cameraFov,
  cameraViewsFor,
  loadViewFrom,
  saveViewFrom,
  shownViewFrom,
  type ViewFrom,
} from "@/lib/camera-view"
import type { SceneMiss, ScenePick } from "@/components/teleop/scene-layer"
import { cameraPanelNotices, sceneStatusLine, useSceneStream } from "@/lib/scene-stream"
import type { SceneAge } from "@/lib/scene-cloud"
import { closestArm, graspFromHit, type GraspApproach } from "@/lib/grasp"
import type { SimRobot } from "@/components/sim-robot-picker"
import { useToast } from "@/components/ui/toast"
import { cn } from "@/lib/utils"
import {
  armOwner,
  cancelJogMove,
  centerHead,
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
  planArms,
  planJogMove,
  planJogMoves,
  scanLine,
  reachLine,
  reachPlanLine,
  reachRunning,
  scanRunning,
  setJogGrip,
  startJogScan,
  reportedLiftRaised,
  useJogLink,
  viewState,
  withArmJog,
  type HeadTurn,
  type JogArm,
  type JogFrame,
  type JogHold,
  type JogPlan,
  type JogPreview,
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
  type JellyBattery,
  type JellyDesign,
  type WristCamera,
  type JellyStatus,
  type SessionInfo,
} from "@/lib/supervisor"
import { BatteryIndicator } from "@/components/jelly-status"

import type { GizmoHandles } from "@/components/teleop/teleop-viewer"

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
const LIVE_KEY = "axolTeleopShowLive"
const EARLIER_KEY = "axolTeleopShowEarlierViews"
const HANDLES_KEY = "axolTeleopGizmoHandles"
const PICK_KEY = "axolTeleopPick"
// What a click on the scene that picked nothing says.
const SCENE_MISS: Record<SceneMiss, string> = {
  nothing: "No scene point there. Click on something the cameras see.",
  empty: "The 3D scene has no points yet. Wait for the cameras, then click again.",
  robot: "The robot is in front of that point. Turn the view, then click again.",
}

/** How a click on the scene aims the gripper (see lib/grasp). */
interface PickSettings {
  approach: GraspApproach
  /** How far before the point the gripper stops (cm), 0 at the point. */
  stopCm: number
  /** The gripper's turn about the approach (degrees), or null for the least wrist turn. */
  angle: number | null
  /** How far the gripper opens on the way (%). */
  openPct: number
}

const DEFAULT_PICK: PickSettings = { approach: "above", stopCm: 10, angle: null, openPct: 100 }

function loadPick(): PickSettings {
  try {
    const saved = JSON.parse(loadSetting(PICK_KEY) ?? "null") as Partial<PickSettings> | null
    if (!saved || typeof saved !== "object") return DEFAULT_PICK
    const num = (v: unknown, lo: number, hi: number, fallback: number) =>
      typeof v === "number" && Number.isFinite(v) ? Math.min(Math.max(v, lo), hi) : fallback
    return {
      approach: saved.approach === "surface" ? "surface" : "above",
      stopCm: num(saved.stopCm, 0, 20, DEFAULT_PICK.stopCm),
      angle:
        saved.angle === null || saved.angle === undefined ? null : num(saved.angle, -90, 90, 0),
      openPct: num(saved.openPct, 0, 100, DEFAULT_PICK.openPct),
    }
  } catch {
    return DEFAULT_PICK
  }
}
const AVOID_SCENE_KEY = "axolTeleopAvoidScene"

/** Which arm a click on the scene moves: the one on the point's side, or a chosen one. */
type PickArm = "closest" | "left" | "right"
const PICK_ARM_KEY = "axolTeleopPickArm"

function loadPickArm(): PickArm {
  const value = loadSetting(PICK_ARM_KEY)
  return value === "left" || value === "right" ? value : "closest"
}

function loadHandles(): GizmoHandles {
  const value = loadSetting(HANDLES_KEY)
  return value === "arrows" || value === "rings" ? value : "ball"
}
const DOCK_KEY = "axolTeleopDockOpen"
const AGENT_KEY = "axolTeleopAgentOpen"
const TELEMETRY_KEY = "axolTeleopTelemetryOpen"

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

const NO_TARGETS: Partial<Record<JogArm, JogPose | null>> = {}

/** The arm the jog and target buttons move. The 3D view's gizmos move either. */
function ArmSelect({ arm, onSelect }: { arm: JogArm; onSelect: (arm: JogArm) => void }) {
  return (
    <label className="flex items-center justify-between text-xs text-white/55">
      Arm
      <Select
        aria-label="Arm"
        className="h-8 w-24"
        value={arm}
        onChange={(event) => onSelect(event.target.value as JogArm)}
      >
        <SelectOption value="left" label="Left" />
        <SelectOption value="right" label="Right" />
      </Select>
    </label>
  )
}

function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd className="rounded border border-white/20 bg-white/[0.06] px-1 font-mono text-[10px] text-white/70">
      {children}
    </kbd>
  )
}

/**
 * Let go of a held control that leaves the page. A second finger can switch
 * the tab or fold the controls during a hold, and the removed control never
 * hears its pointer go up.
 */
function useReleaseOnUnmount(held: boolean, release: () => void) {
  const latest = useRef({ held, release })
  useLayoutEffect(() => {
    latest.current = { held, release }
  })
  useLayoutEffect(
    () => () => {
      if (latest.current.held) latest.current.release()
    },
    []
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
  useReleaseOnUnmount(held, () => onHold(false))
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
  useReleaseOnUnmount(knob !== null, () => onDrive([0, 0, 0]))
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

/**
 * One condensed table of everything moving: both arms, the lift and the
 * base. Folded, it shows one line: the lift and the base speed.
 */
function RobotStatus({
  state,
  activeArm,
  plan,
  open,
  onToggle,
  className,
}: {
  state: JogState | null
  activeArm: JogArm
  plan: JogPlan | null
  open: boolean
  onToggle: () => void
  className?: string
}) {
  const arms = state?.arms
  const planParts = plan ? planArms(plan) : {}
  const planSides = (["left", "right"] as const).filter((side) => planParts[side])
  const lift = state?.lift
  const base = state?.base
  const head = state?.head
  const row = "contents"
  const name = "text-white/50"
  const value = "text-right font-mono text-white/80 tabular-nums"
  const armHeader = (side: JogArm) =>
    cn("text-right font-medium", side === activeArm ? "text-[#eff483]" : "text-white/50")
  const summary = [
    lift?.raised != null ? `Lift ${Math.round(lift.raised * 100)} %` : null,
    base ? `Base ${Math.hypot(base.velocity[0], base.velocity[1]).toFixed(2)} m/s` : null,
  ]
    .filter(Boolean)
    .join(" · ")
  return (
    <Card data-testid="jog-status" className={cn("gap-3 px-4 py-3", className)}>
      <button
        type="button"
        aria-expanded={open}
        onClick={onToggle}
        className="flex items-center gap-2 text-left"
      >
        <Activity className="size-4 shrink-0 text-white/45" />
        <span className="text-sm font-medium text-white/85">Telemetry</span>
        <span className="ml-auto truncate font-mono text-[11px] text-white/50">
          {!open && summary}
        </span>
        <ChevronDown
          className={cn("size-4 shrink-0 text-white/40 transition-transform", open && "rotate-180")}
        />
      </button>
      {open && (
        <>
          <div
            className={cn(
              "grid gap-x-3 gap-y-1 text-xs",
              planSides.length === 2
                ? "grid-cols-[1fr_auto_auto_auto_auto]"
                : planSides.length === 1
                  ? "grid-cols-[1fr_auto_auto_auto]"
                  : "grid-cols-[1fr_auto_auto]"
            )}
          >
            <span className={name}>Joint</span>
            <span className={armHeader("left")}>Left</span>
            <span className={armHeader("right")}>Right</span>
            {planSides.map((side) => (
              <span key={side} className="text-right font-medium text-[#ff9a3c]">
                Plan {side === "left" ? "L" : "R"}
              </span>
            ))}
            {JOINT_LABELS.map((label, i) => (
              <div key={label} className={row}>
                <span className={name}>{label}</span>
                <span data-testid={`joint-left-${i}`} className={value}>
                  {arms ? deg(arms.left[i]) : "–"}
                </span>
                <span data-testid={`joint-right-${i}`} className={value}>
                  {arms ? deg(arms.right[i]) : "–"}
                </span>
                {planSides.map((side) => (
                  <span key={side} className="text-right font-mono text-[#ff9a3c] tabular-nums">
                    {deg(planParts[side]!.joints[i])}
                  </span>
                ))}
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
            {head && (
              <>
                <span className={name}>Head pan / tilt</span>
                <span data-testid="status-head" className={value}>
                  {deg(head.pan)} / {deg(head.tilt)}
                </span>
              </>
            )}
            {head?.fault && (
              <span className="col-span-2 text-amber-300">
                <Zap className="mr-1 inline size-3.5" />
                The head stopped. {head.fault}
              </span>
            )}
            {base?.fault && (
              <span className="col-span-2 text-amber-300">
                <Zap className="mr-1 inline size-3.5" />A wheel is faulted.
              </span>
            )}
          </div>
        </>
      )}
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
  cameraSlots = null,
  modelId = "",
  battery = null,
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
  /** The camera slots set up on the robot (`overhead`, `left_arm`, ...), for
   *  **View from**; null when unknown. A sim run offers every camera its model has. */
  cameraSlots?: readonly string[] | null
  /** The calibrated robot model's id: the 3D view loads the robot again when it changes. */
  modelId?: string
  /** Jelly's battery, shown in full screen where the page's Jelly card is
   *  hidden (null: no battery to show). */
  battery?: JellyBattery | null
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
  const [handles, setHandles] = useState<GizmoHandles>(loadHandles)
  // Plans and previews keep the arms clear of the 3D scene.
  const [avoidScene, setAvoidScene] = useState(() => loadFlag(AVOID_SCENE_KEY, true))
  const [jogSpeed, setJogSpeed] = useState(0.5)
  // The epoch each arm's shown preview was asked for.
  const [previewFor, setPreviewFor] = useState<Partial<Record<JogArm, string>>>({})

  const holdRef = useRef<JogHold>({ ...IDLE_HOLD })
  const pad = useRef<Vec3>([0, 0, 0])
  const turn = useRef<-1 | 0 | 1>(0)
  const lift = useRef<-1 | 0 | 1>(0)
  const headTurn = useRef<HeadTurn>([0, 0])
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
    holdRef.current = {
      ...withArmJog(base, arm, twist, jogFrame, jogSpeed),
      head: headTurn.current,
    }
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
    previews,
    requestPreview,
  } = useJogLink(true, holdRef)

  // Let go of everything when the window loses focus: a missed pointer-up
  // must never leave the base, lift, head or an arm running.
  useEffect(() => {
    const releaseAll = () => {
      pad.current = [0, 0, 0]
      turn.current = 0
      lift.current = 0
      headTurn.current = [0, 0]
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
      : (hostRobot?.jelly ?? "v1")
  // The sim runs the host's wrist camera setting too.
  const camera: WristCamera = hostRobot?.camera ?? "zed_x_one_s"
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
  // run on Jelly v2 simulates one).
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
  const [liveOn, setLiveOn] = useState(() => loadFlag(LIVE_KEY, true))
  const [earlierOn, setEarlierOn] = useState(() => loadFlag(EARLIER_KEY, true))
  // A robot with no camera set up has no scene to show.
  const sceneUsable =
    headsetSupported && sceneAvailable && (sim || cameraSlots === null || cameraSlots.length > 0)
  const sceneWanted = sceneUsable && sceneOn
  const scene = useSceneStream(sceneWanted)
  const sceneFrame = scene.status?.frame ?? "base"
  // The cameras stream only while Teleop runs: before that the scene needs
  // Teleop started, whatever camera the host reports missing.
  const sceneLine = sceneStatusLine(scene, jogSession !== null)
  const cameraNotices = cameraPanelNotices(scene.status)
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
  })
  const lidarMount = lidarStatus.mount
  // Driving to places on a saved map: pins, tools and the panel share one controller.
  const nav = lidarAvailable && mapOn ? (mapStatus?.nav ?? null) : null
  const navCtl = useNavController({
    nav: nav ?? IDLE_NAV,
    send: sendMap,
    replies: navReplies,
  })
  const [tab, setTab] = useState<ControlTab>(loadControlTab)
  // The map's tools (Go here, waypoints) belong to the Navigate tab. On the
  // others the map only shows the pins and any drive.
  const navTools = tab === "navigate"
  const navShown = useMemo(
    () => ({
      ...navCtl.layer,
      tool: "select" as const,
      draft: null,
      previewPath: [],
      editable: false,
      clickGo: false,
    }),
    [navCtl.layer]
  )
  const navLayer = nav ? (navTools ? navCtl.layer : navShown) : null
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
  // A reach plan moves the lift and base before the arm.
  const reachRun = state?.reach ?? null
  const reaching = reachRunning(reachRun)
  // Edits and plans belong to one session and one arm pose: starting a new
  // session or finishing a move puts the targets back on the grippers.
  const epoch = `${jogSession?.id ?? ""}:${state?.lastExecution?.id ?? ""}`
  const tips = running ? state?.tips : null
  // Each arm's target: where the operator moved it, else on its gripper.
  const editedPoses: Partial<Record<JogArm, JogPose>> = edits.epoch === epoch ? edits.poses : {}
  const targets: Record<JogArm, JogPose | null> = {
    left: editedPoses.left ?? tips?.left ?? null,
    right: editedPoses.right ?? tips?.right ?? null,
  }
  // The arm the jog buttons move, and its target.
  const target = targets[arm]
  const plan = running && planned?.epoch === epoch ? planned.plan : null
  const setPlan = (next: JogPlan | null) => setPlanned(next ? { epoch, plan: next } : null)
  // The live previews belong to edited targets of this session.
  const shownPreviews: Partial<Record<JogArm, JogPreview>> = {}
  if (running)
    for (const side of ["left", "right"] as const) {
      const answer = previews[side]
      if (editedPoses[side] && answer && previewFor[side] === epoch) shownPreviews[side] = answer
    }
  const previewArms = (["left", "right"] as const).filter((side) => shownPreviews[side])

  const askPreview = (side: JogArm, pose: JogPose) => {
    if (!running || !state?.ready) return
    requestPreview(side, pose, { avoidScene })
    setPreviewFor((current) => (current[side] === epoch ? current : { ...current, [side]: epoch }))
  }
  // Move one arm's target (the gizmos move either; the buttons and a
  // picked point move the jog buttons' arm).
  const changeTargetOf = (side: JogArm, pose: JogPose) => {
    setEdits((current) => ({
      epoch,
      poses: { ...(current.epoch === epoch ? current.poses : {}), [side]: pose },
    }))
    setPlan(null)
    askPreview(side, pose)
  }
  const changeTarget = (pose: JogPose) => changeTargetOf(arm, pose)
  const releaseArmJog = () => {
    armJog.current = [...NO_TWIST]
    pushHold()
  }
  const selectArm = (next: JogArm) => {
    releaseArmJog()
    setArm(next)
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
      setPreviewFor({})
    } else if (!armJog.current.some((v) => v !== 0)) {
      for (const side of ["left", "right"] as const) {
        const pose = editedPoses[side]
        if (pose) askPreview(side, pose)
      }
    }
  }
  // A plan or preview made with the other setting no longer applies.
  const toggleAvoidScene = (on: boolean) => {
    setAvoidScene(on)
    saveSetting(AVOID_SCENE_KEY, on ? "1" : "0")
    setPlan(null)
    if (!running || !state?.ready) return
    for (const side of ["left", "right"] as const) {
      const pose = editedPoses[side]
      if (pose) requestPreview(side, pose, { avoidScene: on })
    }
  }
  // Back on the grippers: both targets follow them again, jogs included.
  const resetTargets = () => {
    setEdits({ epoch, poses: {} })
    setPlan(null)
  }
  // The targets a plan moves: every target moved off its gripper, or the
  // jog buttons' arm when none was.
  const planTargets: Partial<Record<JogArm, JogPose>> = Object.keys(editedPoses).length
    ? editedPoses
    : target
      ? { [arm]: target }
      : {}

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
      if (!Object.keys(planTargets).length) return
      if (headsetSupported) {
        setPlan(await planJogMoves(planTargets, { avoidScene, reach: true }))
        return
      }
      // An older host plans one arm at a time: the chosen arm, if it was moved.
      const side = planTargets[arm] ? arm : arm === "left" ? "right" : "left"
      const pose = planTargets[side]
      if (pose) setPlan(await planJogMove(side, pose))
    })
  // Plan straight to a picked point, with any other target already moved,
  // opening the gripper on the way. Only the latest pick's plan is shown.
  const pickPlans = useRef(0)
  const pickTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(
    () => () => {
      if (pickTimer.current) clearTimeout(pickTimer.current)
    },
    []
  )
  const planPicked = (side: JogArm, pose: JogPose, opening: number, delayMs = 0) => {
    const ask = ++pickPlans.current
    if (pickTimer.current) clearTimeout(pickTimer.current)
    const send = () => {
      pickTimer.current = null
      if (ask !== pickPlans.current) return
      void run("plan", async () => {
        const next = await planJogMoves(
          { ...editedPoses, [side]: pose },
          {
            avoidScene,
            grips: { [side]: opening },
            reach: true,
          }
        )
        if (ask === pickPlans.current) setPlan(next)
      })
    }
    if (delayMs > 0) pickTimer.current = setTimeout(send, delayMs)
    else send()
  }
  // The jog arm's gripper, moved straight from its slider (not part of a plan).
  const [gripDraft, setGripDraft] = useState<{ arm: JogArm; pct: number } | null>(null)
  const gripSent = useRef(0)
  const gripTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const gripDraftTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(
    () => () => {
      if (gripTimer.current) clearTimeout(gripTimer.current)
      if (gripDraftTimer.current) clearTimeout(gripDraftTimer.current)
    },
    []
  )
  const liveGrip = state?.grip?.[arm === "left" ? 0 : 1]
  const gripPct =
    gripDraft?.arm === arm ? gripDraft.pct : liveGrip == null ? 0 : Math.round(liveGrip * 100)
  const moveGripper = (pct: number) => {
    setGripDraft({ arm, pct })
    const side = arm
    const send = () => {
      gripSent.current = Date.now()
      setJogGrip(side, pct / 100).catch((reason: unknown) =>
        toast.error(reason instanceof Error ? reason.message : String(reason))
      )
    }
    // At most ten requests a second while the slider moves, and always the last value.
    if (gripTimer.current) clearTimeout(gripTimer.current)
    gripTimer.current = null
    if (Date.now() - gripSent.current > 100) send()
    else gripTimer.current = setTimeout(send, 100)
    // Show the live opening again once the gripper has had time to get there.
    if (gripDraftTimer.current) clearTimeout(gripDraftTimer.current)
    gripDraftTimer.current = setTimeout(() => setGripDraft(null), 2500)
  }
  const scan = state?.scan ?? null
  const scanning = scanRunning(scan)
  const wristDepth = (scene.status?.cameras ?? []).some(
    (c) => (c.slot === "left_arm" || c.slot === "right_arm") && c.depth && c.state === "live"
  )
  const startScan = () =>
    run("scan", async () => {
      await startJogScan()
    })
  const execute = () =>
    run("execute", async () => {
      if (plan) await executeJogPlan(plan.id)
    })
  const cancel = () => run("cancel", () => cancelJogMove())
  const rest = () =>
    run("rest", async () => {
      const move = await goToRest({ avoidScene })
      if (move.reached === false)
        toast.warning(
          "The scene blocks the way to rest, so the arms stop short. Clear the way or turn off Avoid scene, then press Go to rest again."
        )
    })

  const nudge = (kind: "move" | "turn", axis: 0 | 1 | 2, sign: 1 | -1) => {
    if (!target) return
    const amount = kind === "move" ? (sign * stepMm) / 1000 : (sign * stepDeg * Math.PI) / 180
    changeTarget(nudgePose(target, kind, axis, amount))
  }

  const planned_ = plan ? planArms(plan) : {}
  const plannedArms = (["left", "right"] as const).filter((side) => planned_[side])
  const planShort = plannedArms.flatMap((side) => {
    const part = planned_[side]!
    return part.reachable
      ? []
      : [{ side, error: describePlanError(part), blocked: Boolean(part.blocked) }]
  })
  const previewShort = previewArms.flatMap((side) => {
    const part = shownPreviews[side]!
    return part.reachable
      ? []
      : [{ side, error: describePlanError(part), blocked: Boolean(part.blocked) }]
  })
  const armName = (side: JogArm) => (side === "left" ? "Left" : "Right")
  const liftState = state?.lift ?? null
  const baseState = state?.base ?? null
  // The headset drives the arms while either grip is held: the page's arm
  // controls wait until both are released.
  const owner = running ? armOwner(state) : "none"
  const headset = running ? (state?.headset ?? null) : null
  const headsetDriving = owner === "headset"
  const canMoveArm = ready && Boolean(state?.hasArms) && !executing && !reaching && !headsetDriving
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
  const headState = state?.head ?? null
  const canTurnHead =
    running && headState !== null && headState.powered !== false && !headState.fault
  const turnHead = (turn: HeadTurn, held: boolean) => {
    headTurn.current = held ? turn : [0, 0]
    pushHold()
  }
  // A connected controller: its id, "" for one without the standard layout,
  // or null; and what its sticks control.
  const [gamepad, setGamepad] = useState<string | null>(null)
  const [gamepadMode, setGamepadMode] = useState<GamepadMode>("drive")

  // The controls, one tab at a time. The keyboard and a controller work on
  // every tab. The lift and the base only exist on Axol on Jelly, and the
  // head only where one is attached.
  const controlTabs: { key: ControlTab; label: string }[] = [
    { key: "arm", label: "Arm" },
    { key: "jog", label: "Jog" },
    ...(robotModel === "mobile"
      ? [
          { key: "lift" as const, label: "Lift" },
          { key: "drive" as const, label: "Drive" },
        ]
      : []),
    ...(headState ? [{ key: "head" as const, label: "Head" }] : []),
    // Driving to waypoints needs the lidar. Without a saved map the tab
    // says how to choose or make one.
    ...(robotModel === "mobile" && lidarAvailable
      ? [{ key: "navigate" as const, label: "Navigate" }]
      : []),
  ]
  const shownTab = controlTabs.some((t) => t.key === tab) ? tab : "arm"
  // Driving the base: the arms can't be moved, so the 3D view drops their controls.
  const driving = shownTab === "drive" || shownTab === "navigate"
  const selectTab = (next: ControlTab) => {
    // A map tool (Go here, Add waypoint) belongs to the Navigate tab.
    if (next !== "navigate") navCtl.cancel()
    // Navigating works on the map, so show it.
    if (next === "navigate" && !mapOn) toggleMap(true)
    setTab(next)
    saveSetting(CONTROL_TAB_KEY, next)
  }

  // Picking on the scene (Arm tab): click a point, and the target moves to
  // a gripper pose that comes in along the surface or from above, and the
  // move is planned at once. The arm on the point's side picks unless the
  // operator chose one (Pick with).
  const [pickArm, setPickArm] = useState<PickArm>(loadPickArm)
  const [picked, setPicked] = useState<{ epoch: string; arm: JogArm; hit: ScenePick } | null>(null)
  const [pick, setPick] = useState<PickSettings>(loadPick)
  const sceneShown = sceneWanted && scene.link === "open"
  // With no depth camera and nothing seen, there is nothing to pick or avoid.
  const pickable =
    sceneShown &&
    ((scene.status?.voxels ?? 0) > 0 || (scene.status?.cameras ?? []).some((c) => c.depth))
  // What to do when the scene is in the way (the switch shows with the scene).
  const blockedHint = pickable ? "Move the target, or turn off Avoid scene." : "Move the target."
  const scenePicking = pickable && shownTab === "arm" && canMoveArm
  const shownPick = picked?.epoch === epoch && picked.arm === arm ? picked.hit : null
  const aimAtPick = (
    hit: ScenePick,
    settings: PickSettings = pick,
    settle = false,
    side: JogArm = arm
  ) => {
    const tip = tips?.[side]?.quaternion ?? [0, 0, 0, 1]
    const grasp = graspFromHit(hit.point, hit.normal, tip, hit.T_torso_scene, {
      approach: settings.approach,
      standoff: settings.stopCm / 100,
      angle: settings.angle === null ? null : (settings.angle * Math.PI) / 180,
    })
    changeTargetOf(side, grasp.approach)
    // A slider being dragged plans once it settles.
    planPicked(side, grasp.approach, settings.openPct / 100, settle ? 300 : 0)
  }
  const changePick = (patch: Partial<PickSettings>, settle = false) => {
    const next = { ...pick, ...patch }
    setPick(next)
    saveSetting(PICK_KEY, JSON.stringify(next))
    if (shownPick) aimAtPick(shownPick, next, settle)
  }
  const onScenePick = (hit: ScenePick) => {
    const side = pickArm === "closest" ? closestArm(hit.point, hit.T_torso_scene) : pickArm
    if (side !== arm) selectArm(side)
    setPicked({ epoch, arm: side, hit })
    aimAtPick(hit, pick, false, side)
  }
  const onSceneMiss = (reason: SceneMiss) => toast.warning(SCENE_MISS[reason])
  // Stop everything that moves on its own: an arm move and a drive to a goal.
  // Held controls stop when they are let go.
  const stopMotion = () => {
    if (executing || reaching) cancel()
    if (navCtl.driving) navCtl.stop()
    navCtl.cancel()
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

  // The robot's camera feeds, as floating panels on the 3D view. They come
  // from the VR server, which only streams video on a real robot.
  const showCameras = running && sessionMode === "hardware"
  const [vrSocket, setVrSocket] = useState<WebSocket | null>(null)
  const feedState = useCameraFeeds(video.host, video.vrPort, {
    enabled: showCameras,
    onSocket: setVrSocket,
  })
  const feeds = feedState.feeds
  const teleopScene = sceneShown
    ? {
        cloud: scene.cloud,
        stream: scene.stream,
        frame: sceneFrame,
        age: sceneAge,
        frusta: frustaOn,
        live: liveOn,
        views: earlierOn,
        picking: scenePicking,
        marker: shownPick,
        onPick: onScenePick,
        onMiss: onSceneMiss,
      }
    : null
  const [panels, setPanels] = useState<PanelLayout>(loadPanelLayout)
  const changePanels = useCallback((next: PanelLayout) => {
    setPanels(next)
    savePanelLayout(next)
  }, [])
  const feedNames = useMemo(() => feeds.map((f) => f.name), [feeds])
  const panelsShown = anyPanelShown(panels, feedNames)
  const stage = useRef<HTMLDivElement>(null)
  const toggleCameras = () => {
    const rect = stage.current?.getBoundingClientRect()
    const bounds = { width: rect?.width || 800, height: rect?.height || 600 }
    changePanels(
      toggleAllPanels(panels, feedNames, (_name, i) => defaultPlace(i, bounds, FEED_ASPECT))
    )
  }

  // The live session settings come from the VR server: on the camera feeds'
  // connection on a real robot, on one of their own in sim.
  const settingsWanted = running && headsetSupported
  const ownSocket = useVrSocket(video.host, video.vrPort, settingsWanted && !showCameras)
  const settingsSocket = showCameras ? vrSocket : ownSocket
  const vrOrigin = `https://${vrHostname(video.host)}:${video.vrPort}`

  // View from: the free orbit view, or one of the robot's cameras. Only the
  // cameras the robot model has, and on a real robot the ones set up.
  const [cameraLinks, setCameraLinks] = useState<string[] | null>(null)
  const offeredViews = useMemo(
    () => cameraViewsFor(cameraLinks, viewMode === "hardware" ? cameraSlots : null),
    [cameraLinks, viewMode, cameraSlots]
  )
  const [viewFrom, setViewFrom] = useState<ViewFrom>(loadViewFrom)
  const shownView = shownViewFrom(viewFrom, offeredViews)
  const chooseView = useCallback((next: ViewFrom) => {
    setViewFrom(next)
    saveViewFrom(next)
  }, [])
  const viewFree = useCallback(() => chooseView("free"), [chooseView])
  const viewSource = offeredViews.find((v) => v.key === shownView) ?? null
  const sceneStream = sceneShown ? scene.stream : null
  const viewCamera = useMemo(
    () =>
      viewSource
        ? {
            link: viewSource.link,
            fov: () => cameraFov(viewSource, sceneStream?.cameras ?? []),
          }
        : null,
    [viewSource, sceneStream]
  )

  // Full screen: the 3D view fills the window and the controls float on it.
  // An in-page overlay, not the browser's Fullscreen API: there the browser
  // keeps Esc to leave full screen, and Esc must stop motion here.
  const [fullScreen, setFullScreen] = useState(false)
  useEffect(() => {
    if (!fullScreen) return
    const overflow = document.body.style.overflow
    document.body.style.overflow = "hidden"
    return () => {
      document.body.style.overflow = overflow
    }
  }, [fullScreen])
  const [popover, setPopover] = useState<"headset" | "layers" | "settings" | null>(null)
  const popoverProps = (key: "headset" | "layers" | "settings") => ({
    open: popover === key,
    onOpenChange: (open: boolean) =>
      setPopover((current) => (open ? key : current === key ? null : current)),
  })
  const [dockOpen, setDockOpen] = useState(() => loadFlag(DOCK_KEY, true))
  // The agent's chat (full screen only).
  const [agentOpen, setAgentOpen] = useState(() => loadFlag(AGENT_KEY, false))
  const toggleAgent = (open: boolean) => {
    setAgentOpen(open)
    saveSetting(AGENT_KEY, open ? "1" : "0")
  }
  const [telemetryOpen, setTelemetryOpen] = useState(() => loadFlag(TELEMETRY_KEY, false))
  const showDock = !fullScreen || dockOpen
  // In full screen on a phone the toolbar shows icons only, so it stays clear
  // of the controls.
  const compactLabel = fullScreen ? "max-sm:sr-only" : undefined

  const layersAvailable = lidarAvailable || sceneUsable
  const layerOptions = (
    <>
      <div role="group" aria-label="Layers" className="flex flex-wrap items-center gap-1.5">
        {lidarAvailable && (
          <>
            <LayerChip
              label="Scan"
              on={scanOn}
              onChange={toggleScan}
              title="What the lidar sees now"
            />
          </>
        )}
        {sceneUsable && (
          <>
            <LayerChip
              label="Scene"
              on={sceneOn}
              onChange={(on) => {
                setSceneOn(on)
                saveSetting(SCENE_KEY, on ? "1" : "0")
              }}
              title="The 3D scene built from the depth cameras"
            />
            {sceneOn && (
              <LayerChip
                label="Live view"
                on={liveOn}
                onChange={(on) => {
                  setLiveOn(on)
                  saveSetting(LIVE_KEY, on ? "1" : "0")
                }}
                title="What each depth camera sees now, in its own colors"
              />
            )}
            {sceneOn && (
              <LayerChip
                label="Earlier views"
                on={earlierOn}
                onChange={(on) => {
                  setEarlierOn(on)
                  saveSetting(EARLIER_KEY, on ? "1" : "0")
                }}
                title="What the cameras saw before, until they see that spot again"
              />
            )}
            {sceneOn && (
              <LayerChip
                label="View cones"
                on={frustaOn}
                onChange={(on) => {
                  setFrustaOn(on)
                  saveSetting(FRUSTA_KEY, on ? "1" : "0")
                }}
                title="Where each depth camera looks"
              />
            )}
          </>
        )}
      </div>
      {sceneUsable && sceneOn && (
        <section className="flex flex-col gap-2 border-t border-white/10 pt-3">
          <div className="flex items-center gap-2">
            <span className="text-white/55">Scene</span>
            <span
              data-testid="scene-status"
              className={cn(
                "ml-auto flex items-center gap-1.5 text-right",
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
          </div>
          <label className="flex items-center gap-2 text-white/55">
            Scene age
            <Select
              aria-label="Scene age"
              className="ml-auto h-7 w-32 text-xs"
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
          {sceneShown && scene.status && scene.status.state !== "off" && (
            <div className="flex gap-1.5">
              <Button
                variant="outline"
                size="sm"
                className="h-7 flex-1 px-2 text-xs"
                onClick={() => scene.stream.pause(scene.status?.state !== "paused")}
                title="Stop adding to the scene, or start again"
              >
                {scene.status.state === "paused" ? <Play /> : <Pause />}
                {scene.status.state === "paused" ? "Resume scene" : "Pause scene"}
              </Button>
              <Button
                variant="outline"
                size="sm"
                className="h-7 flex-1 px-2 text-xs"
                onClick={() => {
                  scene.stream.reset()
                  setPicked(null)
                }}
                title="Forget the scene and build it again from what the cameras see now"
              >
                <Eraser /> Clear scene
              </Button>
            </div>
          )}
        </section>
      )}
      {lidarAvailable && scanOn && (
        <section className="flex flex-col gap-2 border-t border-white/10 pt-3">
          <div className="flex items-center gap-3 text-white/55">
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
        </section>
      )}
      {lidarAvailable && (scanOn || mapOn) && (
        <section className="border-t border-white/10 pt-3">
          <LidarControls
            settings={lidarSettings}
            onChange={(next) => {
              setLidarSettings(next)
              saveLidarSettings(next)
            }}
          />
        </section>
      )}
    </>
  )

  const viewHint = viewSource
    ? `Looking from the ${viewSource.label.toLowerCase()}. Drag or scroll the view to go back to the free view.`
    : fullScreen
      ? null
      : driving
        ? "Drag to orbit, scroll to zoom."
        : handles === "arrows"
          ? "Drag the ball to move the target where you look. Drag an arrow or square to move it along the gripper's axes. Drag empty space to orbit, scroll to zoom."
          : handles === "rings"
            ? "Drag the ball to move the target where you look. Drag a ring to turn it. Drag empty space to orbit, scroll to zoom."
            : "Drag the ball to move the target where you look, and scroll while dragging to push it away or pull it closer. Drag empty space to orbit, scroll to zoom."
  const targetShown = target && !driving
  const footer = (viewHint || targetShown || plan || previewArms.length > 0) && (
    <div
      className={cn(
        "flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-white/50",
        fullScreen
          ? "pointer-events-none absolute bottom-3 left-1/2 z-10 max-w-[min(44rem,calc(100%-9rem))] -translate-x-1/2 justify-center rounded-lg border border-white/10 bg-black/65 px-3 py-1.5 backdrop-blur"
          : "border-t border-white/10 px-4 py-2.5"
      )}
    >
      {viewHint && (
        <span className="flex items-center gap-1.5">
          {viewSource ? (
            <Video className="size-4 shrink-0" />
          ) : (
            <Move3d className="size-4 shrink-0" />
          )}
          {viewHint}
        </span>
      )}
      {targetShown && (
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
      {plan && plannedArms.length > 0 && (
        <span
          className={cn(
            !fullScreen && "ml-auto",
            planShort.length ? "text-amber-300" : "text-emerald-300"
          )}
        >
          {plan.reach
            ? reachPlanLine(plan.reach)
            : planShort.length === 0
              ? `Reaches ${plannedArms.length > 1 ? "both targets" : "the target"} in ${plan.duration.toFixed(1)} s`
              : planShort
                  .map(
                    ({ side, error, blocked }) =>
                      `${plannedArms.length > 1 ? `${armName(side)}: closest` : "Closest"} ${blocked ? "pose clear of the scene" : "reachable pose"} is ${error.mm.toFixed(0)} mm and ${error.degrees.toFixed(0)}° from the target`
                  )
                  .join(". ") + (planShort.some((p) => p.blocked) ? `. ${blockedHint}` : "")}
        </span>
      )}
      {!plan && previewArms.length > 0 && (
        <span
          data-testid="jog-preview"
          className={cn(
            !fullScreen && "ml-auto",
            previewShort.length ? "text-amber-300" : "text-emerald-300"
          )}
        >
          {previewShort.length === 0
            ? previewArms.length > 1
              ? "Preview: both grippers reach their targets"
              : "Preview: the gripper reaches the target"
            : previewShort
                .map(
                  ({ side, error, blocked }) =>
                    `Preview${previewArms.length > 1 ? ` (${side})` : ""}: closest ${blocked ? "pose clear of the scene" : "pose"} is ${error.mm.toFixed(0)} mm and ${error.degrees.toFixed(0)}° away`
                )
                .join(". ") + (previewShort.some((p) => p.blocked) ? `. ${blockedHint}` : "")}
        </span>
      )}
    </div>
  )

  const overlayCard = fullScreen
    ? "pointer-events-auto border-white/15 bg-[#121214]/90 shadow-xl shadow-black/40 backdrop-blur"
    : ""

  return (
    <div className="flex min-w-0 flex-col gap-4">
      {runProblem && !fullScreen && (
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

      {/* One tree in both layouts, so the 3D view keeps its state when it
          goes full screen. On the page, the view and a column of controls
          sit side by side; in full screen the view fills the window and the
          column floats on its right edge. */}
      <div
        data-testid="teleop-layout"
        data-fullscreen={fullScreen ? "true" : undefined}
        className={cn(
          fullScreen
            ? "fixed inset-0 z-50 bg-[#0d0d0f]"
            : "grid gap-4 lg:grid-cols-[minmax(0,1fr)_360px] lg:items-start"
        )}
      >
        <div
          className={cn(
            fullScreen
              ? "absolute inset-0"
              : "flex min-w-0 flex-col rounded-xl border border-white/10 bg-white/[0.02]"
          )}
        >
          <div
            ref={stage}
            data-testid="teleop-stage"
            className={cn(
              "relative isolate",
              fullScreen
                ? "h-full"
                : running
                  ? "h-[clamp(420px,72vh,1000px)]"
                  : "h-[clamp(420px,64vh,680px)]",
              (placing || scenePicking) && "cursor-crosshair"
            )}
          >
            <div className={cn("absolute inset-0 overflow-hidden", !fullScreen && "rounded-t-xl")}>
              <Suspense
                fallback={
                  <div className="flex h-full items-center justify-center gap-2 text-sm text-white/45">
                    <Loader2 className="size-4 animate-spin" /> Loading the 3D view…
                  </div>
                }
              >
                <TeleopViewer
                  key={`${robotModel}:${gripper}:${jelly}:${camera}:${modelId}`}
                  robotModel={robotModel}
                  gripper={gripper}
                  jelly={jelly}
                  camera={camera}
                  modelId={modelId}
                  state={viewerState}
                  plan={plan}
                  preview={shownPreviews}
                  activeArm={arm}
                  targets={canMoveArm || plan ? targets : NO_TARGETS}
                  handles={handles}
                  onTargetChange={changeTargetOf}
                  onSelectArm={selectArm}
                  lidar={jogLidar}
                  armControls={!driving}
                  scene={teleopScene}
                  followArm={followArm}
                  viewCamera={viewCamera}
                  onViewFree={viewFree}
                  onCameraLinks={setCameraLinks}
                />
              </Suspense>
            </div>
            {showCameras && (
              <CameraPanels
                feeds={feeds}
                layout={panels}
                onLayout={changePanels}
                container={stage}
                notices={cameraNotices}
              />
            )}

            {/* The toolbars along the top edge. */}
            <div className="pointer-events-none absolute inset-x-3 top-3 z-30 flex flex-wrap items-start gap-2">
              <div className="pointer-events-auto flex flex-wrap items-center gap-1.5">
                {fullScreen && headsetSupported && (
                  <HeadsetPopover
                    headset={headset}
                    owner={owner}
                    running={running}
                    {...popoverProps("headset")}
                  />
                )}
                {offeredViews.length > 0 && (
                  <label
                    className={cn(
                      TOOLBAR_BUTTON,
                      "pr-1",
                      shownView !== "free" && "border-[#eff483]/50 text-[#eff483]"
                    )}
                    title="Look at the scene from one of the robot's cameras"
                  >
                    <Video />
                    <span className={compactLabel}>View from</span>
                    <select
                      aria-label="View from"
                      value={shownView}
                      onChange={(event) => chooseView(event.target.value as ViewFrom)}
                      className="h-6 cursor-pointer rounded bg-white/[0.06] px-1 text-xs text-white outline-none"
                    >
                      <option value="free" className="bg-[#1a1a1a]">
                        Free
                      </option>
                      {offeredViews.map((v) => (
                        <option key={v.key} value={v.key} className="bg-[#1a1a1a]">
                          {v.label}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {layersAvailable && (
                  <OverlayPopover
                    label="Layers"
                    compact={fullScreen}
                    icon={<LayersIcon />}
                    title="Choose what the 3D view shows"
                    {...popoverProps("layers")}
                  >
                    {layerOptions}
                  </OverlayPopover>
                )}
                {showCameras &&
                  (feeds.length > 0 ? (
                    <button
                      type="button"
                      aria-pressed={panelsShown}
                      onClick={toggleCameras}
                      title="Show or hide the camera panels"
                      className={TOOLBAR_BUTTON}
                    >
                      {panelsShown ? <VideoOff /> : <Video />}
                      <span className={compactLabel}>
                        {panelsShown ? "Hide cameras" : "Show cameras"}
                      </span>
                    </button>
                  ) : feedState.certHint ? (
                    <button
                      type="button"
                      onClick={() => authorizeCert(feedState.vrOrigin)}
                      title="If the camera video never connects, authorize the camera certificate once."
                      className={TOOLBAR_BUTTON}
                    >
                      <ShieldCheck /> Authorize cameras
                    </button>
                  ) : feedState.videoOff ? (
                    <span
                      className={cn(TOOLBAR_BUTTON, "text-white/50")}
                      title="Teleop isn't streaming video. Turn on streaming in the camera settings."
                    >
                      <VideoOff /> No camera video
                    </span>
                  ) : (
                    <span className={cn(TOOLBAR_BUTTON, "text-white/50")}>
                      <Loader2 className="animate-spin" /> Waiting for cameras
                    </span>
                  ))}
              </div>
              <div className="pointer-events-auto ml-auto flex flex-wrap items-center justify-end gap-1.5">
                {settingsWanted && (
                  <OverlayPopover
                    label="Session settings"
                    compact={fullScreen}
                    icon={<SlidersHorizontal />}
                    align="right"
                    title="Box mode, grip force, reach and the other live settings"
                    panelClassName="w-[min(26rem,calc(100vw-2rem))]"
                    {...popoverProps("settings")}
                  >
                    <SessionSettings socket={settingsSocket} embedded />
                    {!settingsSocket && (
                      <div className="flex flex-wrap items-center gap-2 border-t border-white/10 pt-3 text-white/45">
                        <span className="min-w-0 flex-1">
                          If the settings never load, authorize the robot&apos;s certificate once.
                        </span>
                        <Button variant="outline" size="sm" onClick={() => authorizeCert(vrOrigin)}>
                          <ShieldCheck /> Authorize
                        </Button>
                      </div>
                    )}
                  </OverlayPopover>
                )}
                {running && (
                  <button
                    type="button"
                    onClick={stopMotion}
                    title="Stop an arm move or a drive to a goal. Held controls stop when you let go."
                    className="flex h-8 items-center gap-1.5 rounded-md border border-red-400/60 bg-red-600/90 px-3 text-xs font-medium text-white shadow-lg shadow-black/40 transition-colors hover:bg-red-600 [&_svg]:size-3.5"
                  >
                    <OctagonX /> Stop motion <Kbd>Esc</Kbd>
                  </button>
                )}
                {fullScreen && battery && (
                  <span
                    data-testid="fullscreen-battery"
                    className="flex h-8 items-center rounded-md border border-white/15 bg-black/65 px-2.5 backdrop-blur"
                  >
                    <BatteryIndicator battery={battery} />
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setPopover(null)
                    setFullScreen((on) => !on)
                  }}
                  title={
                    fullScreen
                      ? "Back to the page"
                      : "Fill the window with the 3D view. Press F11 to hide the browser's bars too."
                  }
                  className={TOOLBAR_BUTTON}
                >
                  {fullScreen ? <Minimize2 /> : <Maximize2 />}
                  <span className={compactLabel}>
                    {fullScreen ? "Exit full screen" : "Full screen"}
                  </span>
                </button>
              </div>
            </div>

            {/* Status, centred under the toolbars and above the footer. */}
            <div
              className={cn(
                "pointer-events-none absolute inset-x-3 top-14 z-10 flex flex-col items-center gap-2",
                fullScreen && "max-sm:top-24"
              )}
            >
              {runProblem && fullScreen && (
                <span
                  role="alert"
                  className="rounded-lg border border-amber-400/30 bg-black/75 px-3 py-1.5 text-xs text-amber-200"
                >
                  {runProblem}
                </span>
              )}
              {scenePicking && (
                <span className="flex items-center gap-2 rounded-full border border-[#eff483]/40 bg-black/70 px-3 py-1.5 text-xs text-[#eff483]">
                  <Crosshair className="size-3.5" /> Click a point on the scene to plan a move of
                  the {arm} gripper there.
                </span>
              )}
              {running && !ready && (
                <span className="flex items-center gap-2 rounded-full border border-white/10 bg-black/60 px-3 py-1.5 text-xs text-white/70">
                  <Loader2 className="size-3.5 animate-spin" /> Starting the IK solver…
                </span>
              )}
            </div>
            <div
              className={cn(
                "pointer-events-none absolute inset-x-3 z-10 flex justify-center",
                fullScreen ? "bottom-14" : "bottom-3"
              )}
            >
              {lostLink ? (
                <span className="flex items-center gap-2 rounded-full border border-amber-400/30 bg-black/70 px-3 py-1.5 text-xs text-amber-200">
                  <Loader2 className="size-3.5 animate-spin" /> Reconnecting to the robot…
                </span>
              ) : (
                !running && (
                  <span className="rounded-full border border-white/10 bg-black/60 px-3 py-1.5 text-xs text-white/70">
                    {fullScreen
                      ? "Exit full screen and press Start to drive Axol."
                      : "Press Start to drive Axol."}
                  </span>
                )
              )}
            </div>
            {fullScreen && (
              // With the controls open on a wide enough screen, the chat
              // opens left of them. With them closed, it opens at the right
              // edge, below the collapsed controls bar.
              <AgentBubble
                open={agentOpen}
                onOpenChange={toggleAgent}
                panelClassName={dockOpen ? "min-[800px]:right-[calc(360px+1.5rem)]" : "top-32"}
              />
            )}
            {fullScreen && footer}
          </div>
          {!fullScreen && footer}
        </div>

        <aside
          aria-label="Controls"
          className={cn(
            "flex min-w-0 flex-col gap-3",
            fullScreen &&
              "pointer-events-none absolute top-14 right-3 bottom-[4.5rem] z-20 w-[min(360px,calc(100%-1.5rem))] overflow-y-auto max-sm:top-1/2"
          )}
        >
          {!fullScreen && headsetSupported && (
            <HeadsetCard headset={headset} owner={owner} running={running} />
          )}

          <Card className={cn("gap-3 p-4", overlayCard)}>
            <div className="flex items-center gap-1.5">
              <div
                role="tablist"
                aria-label="Controls"
                className="flex min-w-0 flex-1 rounded-lg border border-white/10 bg-white/[0.02] p-0.5"
              >
                {controlTabs.map((t) => (
                  <button
                    key={t.key}
                    type="button"
                    role="tab"
                    aria-selected={shownTab === t.key}
                    onClick={() => {
                      selectTab(t.key)
                      if (fullScreen && !dockOpen) {
                        setDockOpen(true)
                        saveSetting(DOCK_KEY, "1")
                      }
                    }}
                    className={cn(
                      "min-w-0 flex-auto rounded-md px-2 py-1.5 text-xs whitespace-nowrap transition-colors",
                      shownTab === t.key
                        ? "bg-[#eff483]/10 text-[#eff483]"
                        : "text-white/55 hover:bg-white/[0.05] hover:text-white/85"
                    )}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
              {showDock && (
                <Button
                  variant="ghost"
                  size="sm"
                  aria-expanded={helpOpen}
                  aria-label="Controls help"
                  title="Keyboard and controller"
                  onClick={() => setHelpOpen((open) => !open)}
                  className={cn("shrink-0 px-1.5", helpOpen && "text-[#eff483]")}
                >
                  <CircleQuestionMark />
                </Button>
              )}
              {fullScreen && (
                <Button
                  variant="ghost"
                  size="sm"
                  aria-expanded={dockOpen}
                  aria-label={dockOpen ? "Hide controls" : "Show controls"}
                  title={dockOpen ? "Hide controls" : "Show controls"}
                  onClick={() => {
                    setDockOpen(!dockOpen)
                    saveSetting(DOCK_KEY, dockOpen ? "0" : "1")
                  }}
                  className="shrink-0 px-1.5"
                >
                  <ChevronDown className={cn("transition-transform", dockOpen && "rotate-180")} />
                </Button>
              )}
            </div>
            {showDock && (
              <>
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
                    {pickable && (
                      <div className="flex flex-col gap-2 rounded-lg border border-white/10 bg-white/[0.02] p-3">
                        <div className="flex flex-wrap items-center gap-2">
                          <label className="flex items-center gap-2 text-xs text-white/55">
                            <Crosshair className="size-3.5" />
                            Pick with
                            <Select
                              aria-label="Pick with"
                              className="h-8 w-36"
                              value={pickArm}
                              onChange={(event) => {
                                const next = event.target.value as PickArm
                                setPickArm(next)
                                saveSetting(PICK_ARM_KEY, next)
                              }}
                              title="The arm a click on the scene moves"
                            >
                              <SelectOption value="closest" label="Closest arm" />
                              <SelectOption value="left" label="Left arm" />
                              <SelectOption value="right" label="Right arm" />
                            </Select>
                          </label>
                          {wristDepth &&
                            (scanning ? (
                              <Button variant="outline" size="sm" onClick={cancel}>
                                <Square /> Stop scan
                              </Button>
                            ) : (
                              <Button
                                variant="outline"
                                size="sm"
                                onClick={startScan}
                                disabled={!canMoveArm || Boolean(busy) || Boolean(executing)}
                                title="Move the wrist cameras to see what the head camera can't"
                              >
                                {busy === "scan" ? (
                                  <Loader2 className="animate-spin" />
                                ) : (
                                  <ScanEye />
                                )}{" "}
                                Fill gaps
                              </Button>
                            ))}
                          <span className="text-[11px] text-white/45">
                            {shownPick
                              ? shownPick.source === "server"
                                ? "Point picked. Check the preview, then plan the move."
                                : "Point picked from the view. Check the preview, then plan the move."
                              : "Click an object in the 3D view to aim the gripper at it."}
                          </span>
                        </div>
                        {scan && (
                          <p
                            className={`text-[11px] ${scan.state === "failed" ? "text-red-300" : "text-white/55"}`}
                            role="status"
                            aria-label="Scan status"
                          >
                            {scanLine(scan)}
                          </p>
                        )}
                        <label className="flex items-center justify-between gap-3 text-xs text-white/55">
                          Approach
                          <Select
                            aria-label="Approach"
                            className="h-8 w-36"
                            value={pick.approach}
                            onChange={(event) =>
                              changePick({ approach: event.target.value as GraspApproach })
                            }
                          >
                            <SelectOption value="above" label="From above" />
                            <SelectOption value="surface" label="Along surface" />
                          </Select>
                        </label>
                        <div className="flex flex-col gap-1 text-xs text-white/55">
                          <span>Stop before the point</span>
                          <Slider
                            aria-label="Stop before the point"
                            value={pick.stopCm}
                            min={0}
                            max={20}
                            step={1}
                            format={(v) => (v === 0 ? "At point" : `${v} cm`)}
                            onChange={(v) => changePick({ stopCm: v }, true)}
                          />
                        </div>
                        <div className="flex flex-col gap-1 text-xs text-white/55">
                          <div className="flex items-center justify-between">
                            <span>Angle</span>
                            <label className="flex items-center gap-1.5 text-[11px] text-white/45">
                              <input
                                type="checkbox"
                                aria-label="Set the angle"
                                className="accent-[#eff483]"
                                checked={pick.angle !== null}
                                onChange={(event) =>
                                  changePick({ angle: event.target.checked ? 0 : null })
                                }
                              />
                              Set
                            </label>
                          </div>
                          {pick.angle === null ? (
                            <span className="text-[11px] text-white/40">
                              The wrist turns as little as it can.
                            </span>
                          ) : (
                            <Slider
                              aria-label="Angle"
                              value={pick.angle}
                              min={-90}
                              max={90}
                              step={5}
                              format={(v) => `${v}°`}
                              onChange={(v) => changePick({ angle: v }, true)}
                            />
                          )}
                        </div>
                        <div className="flex flex-col gap-1 text-xs text-white/55">
                          <span>Open gripper to</span>
                          <Slider
                            aria-label="Open gripper to"
                            value={pick.openPct}
                            min={0}
                            max={100}
                            step={5}
                            format={(v) => `${v}%`}
                            onChange={(v) => changePick({ openPct: v }, true)}
                          />
                        </div>
                        <label
                          className="flex items-center justify-between text-xs text-white/55"
                          title="Plans keep the arms clear of what the cameras see."
                        >
                          Avoid scene
                          <Switch
                            aria-label="Avoid scene"
                            checked={avoidScene}
                            onChange={toggleAvoidScene}
                          />
                        </label>
                      </div>
                    )}
                    <label className="flex items-center justify-between text-xs text-white/55">
                      Handles
                      <Select
                        aria-label="Handles"
                        className="h-8 w-28"
                        value={handles}
                        title="Which handles the 3D view shows on each target."
                        onChange={(event) => {
                          const next = event.target.value as GizmoHandles
                          setHandles(next)
                          saveSetting(HANDLES_KEY, next)
                        }}
                      >
                        <SelectOption value="ball" label="Ball only" />
                        <SelectOption value="arrows" label="Arrows" />
                        <SelectOption value="rings" label="Rings" />
                      </Select>
                    </label>
                    <div className="flex gap-2">
                      <Button
                        className="flex-1"
                        onClick={planMove}
                        disabled={!canMoveArm || !Object.keys(planTargets).length || Boolean(busy)}
                        title="Plan one move for every target you moved. Both arms move together."
                      >
                        {busy === "plan" ? <Loader2 className="animate-spin" /> : <Target />} Plan
                        move
                      </Button>
                      {executing || reaching ? (
                        <Button variant="destructive" className="flex-1" onClick={cancel}>
                          <Square /> Stop move
                        </Button>
                      ) : (
                        <Button
                          className="flex-1"
                          onClick={execute}
                          disabled={!plan || !canMoveArm || Boolean(busy)}
                        >
                          {busy === "execute" ? <Loader2 className="animate-spin" /> : <Play />}{" "}
                          Execute move
                        </Button>
                      )}
                    </div>
                    {reachRun && reachRun.state !== "done" && (
                      <p
                        className={`text-[11px] ${reachRun.state === "failed" ? "text-red-300" : "text-white/55"}`}
                        role="status"
                        aria-label="Reach status"
                      >
                        {reachLine(reachRun)}
                      </p>
                    )}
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
                          resetTargets()
                          setPicked(null)
                        }}
                        disabled={!canMoveArm}
                      >
                        <RotateCcw /> Reset targets
                      </Button>
                      <Button
                        variant="outline"
                        className="flex-1"
                        onClick={rest}
                        disabled={!canMoveArm || Boolean(busy)}
                        title="Move both arms to the rest pose. Stop move halts it."
                      >
                        {busy === "rest" ? <Loader2 className="animate-spin" /> : <House />} Go to
                        rest
                      </Button>
                    </div>
                    <div className="flex flex-col gap-2 border-t border-white/10 pt-4">
                      <ArmSelect arm={arm} onSelect={selectArm} />
                      {headsetSupported && (
                        <div className="flex items-center gap-3 text-xs text-white/55">
                          <span className="shrink-0">Gripper</span>
                          <Slider
                            aria-label="Gripper opening"
                            value={gripPct}
                            min={0}
                            max={100}
                            step={5}
                            disabled={!canMoveArm}
                            format={(v) => (v === 0 ? "Closed" : `${v}%`)}
                            onChange={moveGripper}
                          />
                        </div>
                      )}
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
                    <ArmSelect arm={arm} onSelect={selectArm} />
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

                {shownTab === "head" && headState && (
                  <div role="tabpanel" aria-label="Head" className="flex flex-col gap-4">
                    <p className="text-xs text-white/50">
                      {headState.powered === false
                        ? "Turn on Motors to move the head."
                        : "Hold a button to turn the head. It stops when you let go."}
                    </p>
                    <div className="grid grid-cols-2 gap-2">
                      <HoldButton
                        label="Left"
                        icon={<ArrowLeft />}
                        disabled={!canTurnHead}
                        onHold={(held) => turnHead([1, 0], held)}
                      />
                      <HoldButton
                        label="Right"
                        icon={<ArrowRight />}
                        disabled={!canTurnHead}
                        onHold={(held) => turnHead([-1, 0], held)}
                      />
                      <HoldButton
                        label="Up"
                        icon={<ArrowUp />}
                        disabled={!canTurnHead}
                        onHold={(held) => turnHead([0, 1], held)}
                      />
                      <HoldButton
                        label="Down"
                        icon={<ArrowDown />}
                        disabled={!canTurnHead}
                        onHold={(held) => turnHead([0, -1], held)}
                      />
                    </div>
                    <Button
                      variant="outline"
                      disabled={!canTurnHead}
                      onClick={() =>
                        centerHead().catch((error: Error) => toast.error(error.message))
                      }
                    >
                      <House />
                      Look straight ahead
                    </Button>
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
                    <section aria-label="Map" className="flex flex-col gap-2 text-xs text-white/55">
                      <div className="flex items-center gap-3">
                        <LayerChip
                          label="Map"
                          on={mapOn}
                          onChange={toggleMap}
                          title="Build a map as you drive, or find the robot on a saved map"
                        />
                        {mapOn && (
                          <span
                            data-testid="map-status"
                            className={cn(
                              "ml-auto flex items-center gap-1 text-right",
                              mapLine.tone === "bad" ? "text-amber-300" : "text-white/45"
                            )}
                          >
                            {mapLine.tone === "wait" && (
                              <Loader2 className="size-3.5 animate-spin" />
                            )}
                            {mapLine.text}
                          </span>
                        )}
                      </div>
                      {mapOn && nav && (
                        <MapToolbar enabled label={false} mapStatus={mapStatus} send={sendMap} />
                      )}
                    </section>
                    {!mapOn ? (
                      <p className="text-sm text-white/55">
                        Turn on the map to drive to waypoints.
                      </p>
                    ) : nav ? (
                      <NavControls ctl={navCtl} />
                    ) : !mapStatus ? (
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
              </>
            )}
          </Card>

          <RobotStatus
            state={running ? (state ?? null) : null}
            activeArm={arm}
            plan={plan}
            open={telemetryOpen}
            onToggle={() => {
              setTelemetryOpen(!telemetryOpen)
              saveSetting(TELEMETRY_KEY, telemetryOpen ? "0" : "1")
            }}
            className={overlayCard}
          />
        </aside>
      </div>
    </div>
  )
}

type ControlTab = "arm" | "jog" | "lift" | "drive" | "head" | "navigate"
const CONTROL_TAB_KEY = "axolTeleopTab"
const CONTROL_TABS: readonly string[] = ["arm", "jog", "lift", "drive", "head", "navigate"]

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
