import { useEffect, useRef, useState } from "react"

export type FieldType = "boolean" | "number" | "select" | "text" | "vector"

/** A single configurable leaf in a command's config (serve/introspect.py). */
export interface SchemaField {
  kind: "field"
  key: string
  label: string
  type: FieldType
  /** For "vector" fields the default is the numeric array itself. */
  default: string | number | boolean | number[] | null
  options?: string[] | null
  required: boolean
  /** Optional one-line help (argparse commands carry their flag help). */
  help?: string | null
  /** Widget hint for a per-run field (CommandSpec.fieldUi), e.g. a slider. */
  ui?: SettingsFieldUI
  /** Advanced-tree fields shown only while another setting holds a value. */
  showWhen?: ShowWhen
  /** Shown only while the host suggests a value for it (Calibrate cameras'
   * Continue the last run, when a stopped run can be continued). */
  hideWithoutSuggestions?: boolean
}

/** A nested config section (a dataclass / dict in the config tree). */
export interface SchemaGroup {
  kind: "group"
  key: string
  label: string
  children: SchemaNode[]
}

export type SchemaNode = SchemaField | SchemaGroup

/** A launchable CLI command plus its full introspected config schema. */
export interface CommandSpec {
  id: string
  cli: string
  label: string
  description: string
  /** Catalog group: "Operate" | "Cameras" | "Calibrate" | "Setup". */
  category: string
  simCapable: boolean
  requiresHardware: boolean
  /** Needs the motors' CAN bus (false for a camera-only operation). Older hosts omit it. */
  usesCanBus?: boolean
  available: boolean
  error: string | null
  schema: SchemaNode[]
  required: string[]
  // The operation surface (serve/commands.py CommandDef). Optional because a
  // serve host older than the command registry doesn't send them — the panel
  // then falls back to its built-in operation list (see OPERATIONS).
  /** Runs in-process, so it gets an operation panel of its own. */
  isOperation?: boolean
  /** Needs at least one camera serial configured before it can start. */
  requiresCameras?: boolean
  /** Config keys the panel asks for per run; the rest come from Settings. */
  perRunFields?: string[]
  /** Widget hints for per-run fields (CommandDef ``field_ui``), by field key. */
  fieldUi?: Record<string, SettingsFieldUI>
  /** Per-run fields with a server-side pick list (/api/commands/{id}/suggestions/{field}). */
  suggestedFields?: string[]
  /** Suggested fields whose value must be one of the suggestions (rendered as a select). */
  strictFields?: string[]
  /** Drives episodes the panel can start / save / discard. */
  episodeControl?: boolean
  /** Arg name that means "no hardware", or null when the robot is required. */
  simFlag?: string | null
  /** Arg names that skip the arm-robot gates without being sim (mantis). */
  robotFreeFlags?: string[]
  /** Default-on boolean arg that *off* makes the run arm-free (teleop's `arms`,
   * the Robot tab's "Axol arms" switch); null when the op always uses the arms. */
  armsFlag?: string | null
  /** Whether this operation can run against the Mantis hardware profile. */
  supportsMantis?: boolean
  /** Connected hardware profiles on which this command may be launched. */
  hardwareProfiles?: HardwareProfile[]
  /** Driven from the VR headset, so the panel shows the connect hint. */
  usesHeadset?: boolean
  /** Runs while Teleop runs, and needs it: it only listens. */
  besideTeleop?: boolean
  /** Diagnostics-dashboard grouping: "helper" | "test" | "tuning". */
  section?: string | null
  /** Honors the camera spec's headset-stream branch during this operation. */
  streamsVideo?: boolean
}

/** Catalog category display order (matches serve/commands.py CATEGORY_ORDER). */
export const CATEGORY_ORDER = ["Operate", "Diagnostics", "Calibrate", "Setup"]

export type SessionStatus = "starting" | "running" | "stopping" | "exited" | "error"

/** The startup steps an operation reports while it gets ready. Step keys
 *  are the host's ids ("arms", "ik", ...); the panel owns their labels. */
export interface OperationProgress {
  steps: string[]
  /** Index into `steps` of the step under way; -1 before the first. */
  current: number
  /** When the current step began, in seconds since the epoch. */
  stepStartedAt: number | null
  ready: boolean
}

export interface SessionInfo {
  id: string
  command: string
  args: Record<string, unknown>
  status: SessionStatus
  exitCode: number | null
  error: string | null
  startedAt: number
  pid: number | null
  /** Older hosts, and operations that report no steps, leave this out. */
  progress?: OperationProgress | null
}

/** A submitted form value; vector fields carry one entry per component
 * (numbers once parseable, the raw text while mid-edit). Numbers appear when
 * a form is seeded from stored settings (the server keeps them typed). */
export type FormValue = string | number | boolean | (number | string)[]

const MAX_LINES = 5000

// All API/WebSocket calls target this base (the machine running `axol serve`).
// Empty means same-origin — used when the panel is served by that machine
// directly; the hosted site (axol.almond.bot) sets it to the entered address.
let apiBase = ""

/** Point the client at a serve address (host, host:port, or full URL). */
export function setServerBase(host: string): void {
  apiBase = serverHttpBase(host)
}

/**
 * Normalize a user-entered address to an `https://host:port` origin (or "").
 * Defaults to HTTPS + port 8001 since the local serve is TLS by default and an
 * HTTPS page cannot call a plain-HTTP server (mixed content).
 */
export function serverHttpBase(host: string): string {
  const h = host.trim()
  if (!h) return ""
  const withScheme = /^https?:\/\//.test(h) ? h : `https://${h}`
  try {
    const u = new URL(withScheme)
    if (!u.port) u.port = "8001"
    return u.origin
  } catch {
    return ""
  }
}

export function apiUrl(path: string): string {
  return `${apiBase}${path}`
}

/**
 * Whether this bundle is the one `axol serve` hosts from web/app/dist — a
 * commit mismatch with the backend then means that local bundle is stale.
 * Only a production build on the backend's own origin qualifies: the Vite dev
 * server also proxies /api same-origin, but it serves its own working-tree
 * code, not the backend's dist, so dev is never "served by the backend".
 * An explicit server base still counts when it points back at the origin
 * that served the page (e.g. a host entered on this panel earlier).
 */
export function servedByBackend(): boolean {
  return !import.meta.env.DEV && (apiBase === "" || apiBase === window.location.origin)
}

/** WebSocket origin for the current server base (ws(s)://host[:port]). */
export function wsBaseUrl(): string {
  const base = apiBase || window.location.origin
  const u = new URL(base)
  const proto = u.protocol === "https:" ? "wss" : "ws"
  return `${proto}://${u.host}`
}

export class ApiRequestError extends Error {
  readonly status: number
  /** False when the host says that asking again won't help by itself. */
  readonly retryable: boolean

  constructor(message: string, status: number, retryable = true) {
    super(message)
    this.name = "ApiRequestError"
    this.status = status
    this.retryable = retryable
  }
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new ApiRequestError(
      (body as { error?: string }).error ?? `HTTP ${res.status}`,
      res.status,
      (body as { retryable?: boolean }).retryable !== false
    )
  }
  // A non-JSON 200 means whatever answered isn't axol serve (typically the
  // static site itself when no host is configured, answering index.html for
  // /api/*) — say that instead of surfacing a JSON SyntaxError.
  try {
    return (await res.json()) as T
  } catch {
    throw new Error("this address is not a Host Computer. Check the address.")
  }
}

export interface ServerInfo {
  hostname: string
  lanIp: string
  viewerPort: number
  vrPort: number
  /** Installed release version of the serve host, e.g. "0.1.2". */
  version?: string | null
  /** Git commit the serve host is running (PEP 610 pin or checkout HEAD). */
  commit?: string | null
  /** Tag-pinned git tool install (true) vs dev checkout (false). */
  releaseInstall?: boolean
}

export async function fetchInfo(): Promise<ServerInfo> {
  return json(await fetch(apiUrl("/api/info")))
}

// ---------------------------------------------------------------------------
// Self-update (read-only release-tag check + user-initiated upgrade)
// ---------------------------------------------------------------------------

export type UpdateState = "idle" | "updating" | "error"

/**
 * Where the robot software comes from: the latest release (PyPI, the
 * installer's default), the head of the main branch, or the head of another
 * branch.
 */
export type UpdateChannel = "release" | "main" | "branch"

/** A channel to switch to; `branch` names the branch on the branch channel. */
export interface UpdateTarget {
  channel: UpdateChannel
  branch?: string | null
}

/** Current step while an update is applying; null when not updating. */
export type UpdatePhase = "upgrading" | "provisioning" | "restarting" | "rebooting"

/** A safety fix an update carries: the release that first has it and what it prevents. */
export interface SafetyFix {
  /** The release that first carries the fix, e.g. "0.2.59". */
  version: string
  /** What could go wrong without it. */
  title: string
  /** What to do until the update is installed. */
  action: string
  /** The pull request, when known. */
  pr: number | null
  /** The release's notes. */
  url: string
}

export interface UpdateStatus {
  /** Updatable: installed from git as a uv tool with uv available. */
  enabled: boolean
  /** The channel the install follows. Absent on older hosts (release only). */
  channel?: UpdateChannel
  /** The branch a main or branch install tracks; null on release. Absent on older hosts. */
  branch?: string | null
  /** Installed release version, e.g. "0.1.2". */
  version: string | null
  /** Installed git commit; null for a PyPI release install. Absent on older hosts. */
  commit?: string | null
  /** Latest release version (highest vX.Y.Z tag), or null until first resolved/offline. */
  remoteVersion: string | null
  /**
   * Head commit of the tracked branch (main on a release install), or null
   * until first resolved/offline. Absent on older hosts.
   */
  remoteCommit?: string | null
  /** Head commit of main, or null until first resolved/offline. Absent on older hosts. */
  mainCommit?: string | null
  /**
   * Newer code exists on the installed channel: a higher release version, or
   * (on main) a different head commit.
   */
  updateAvailable: boolean
  /**
   * Safety fixes in releases newer than the installed version, oldest first.
   * Empty when none or not yet known. Absent on older hosts.
   */
  safetyFixes?: SafetyFix[]
  /** Safe to restart now (no op running). */
  idle: boolean
  state: UpdateState
  /**
   * The channel being installed while state is "updating"; it differs from
   * `channel` during a channel switch. Null otherwise. Absent on older hosts.
   */
  target?: UpdateChannel | null
  /** The branch being installed when `target` is "branch". Absent on older hosts. */
  targetBranch?: string | null
  /** Step while state is "updating" (upgrading/provisioning/restarting/rebooting); else null. */
  phase: UpdatePhase | null
  /** Last update failure, surfaced to the operator; null otherwise. */
  error: string | null
  /**
   * Optional provisioning steps (Lighthouse tracking, camera plugins) the last
   * provision could not install; the robot runs without them. Absent on older
   * hosts.
   */
  warning?: string | null
  /** A reinstall or `axol provision` is running; power actions are refused. Absent on older hosts. */
  installing?: boolean
  /** "bundle" while installing an uploaded offline bundle; null otherwise. Absent on older hosts. */
  source?: "bundle" | null
  /** The version being installed from an offline bundle; null otherwise. */
  targetVersion?: string | null
  /** The uploaded offline bundle (Install from file). Absent on older hosts. */
  bundle?: BundleStatus
}

/** Where an uploaded offline bundle is: uploading, being checked, ready to install, or refused. */
export type BundleState = "idle" | "uploading" | "checking" | "ready" | "error"

export interface BundleStatus {
  state: BundleState
  /** Set while uploading; chunks are sent to this upload. */
  uploadId: string | null
  /** File name and size of the upload. */
  name: string | null
  size: number
  /** Bytes the host has stored so far. */
  received: number
  /** The bundle's Axol version, once checked. */
  version: string | null
  error: string | null
  /** "older" (allowed after confirming), "installed" or "space". */
  errorCode: string | null
}

/** The size of each upload request. */
export const BUNDLE_CHUNK_BYTES = 32 * 1024 * 1024

/** Start uploading an offline bundle, or resume the host's unfinished upload of the same file. */
export async function beginBundleUpload(name: string, size: number): Promise<BundleStatus> {
  return json(
    await fetch(apiUrl("/api/update/bundle"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, size }),
    })
  )
}

/**
 * Send one chunk starting at `offset`. A 409 carries the host's current
 * status, so the caller resumes from `bundle.received`.
 */
export async function uploadBundleChunk(
  uploadId: string,
  offset: number,
  chunk: Blob
): Promise<BundleStatus> {
  const res = await fetch(
    apiUrl(`/api/update/bundle/${encodeURIComponent(uploadId)}?offset=${offset}`),
    { method: "PUT", headers: { "Content-Type": "application/octet-stream" }, body: chunk }
  )
  if (res.status === 409) {
    const body = (await res.json().catch(() => ({}))) as { bundle?: BundleStatus; code?: string }
    if (body.code === "offset" && body.bundle) return body.bundle
  }
  return json(res)
}

/** Ask the host to check the complete upload (signature, platform, version, files). */
export async function checkBundleUpload(uploadId: string): Promise<BundleStatus> {
  return json(
    await fetch(apiUrl(`/api/update/bundle/${encodeURIComponent(uploadId)}/check`), {
      method: "POST",
    })
  )
}

/** Check the uploaded bundle again, accepting a version older than the installed one. */
export async function recheckBundle(allowOlder: boolean): Promise<BundleStatus> {
  return json(
    await fetch(apiUrl("/api/update/bundle/recheck"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ allowOlder }),
    })
  )
}

/** Delete the uploaded bundle (or the unfinished upload) from the host. */
export async function discardBundle(): Promise<BundleStatus> {
  return json(await fetch(apiUrl("/api/update/bundle"), { method: "DELETE" }))
}

/** Install the checked offline bundle; the host restarts onto it when idle. */
export async function startBundleUpdate(): Promise<{ started: boolean }> {
  return json(
    await fetch(apiUrl("/api/update/start"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ bundle: true }),
    })
  )
}

/**
 * Fetch the update indicator. Pass `force` on connect / page load to make the
 * server resolve the latest release tag synchronously (bypassing its debounce),
 * so the result is immediately current rather than a stale cached value.
 */
export async function fetchUpdateStatus(force = false): Promise<UpdateStatus> {
  return json(await fetch(apiUrl(`/api/update/status${force ? "?refresh=1" : ""}`)))
}

/**
 * Trigger the on-demand upgrade; the server restarts onto new code when idle.
 * Pass `target` to switch to the latest release, main or another branch.
 */
export async function startUpdate(target?: UpdateTarget): Promise<{ started: boolean }> {
  const body = target
    ? { channel: target.channel, ...(target.channel === "branch" ? { branch: target.branch } : {}) }
    : null
  return json(
    await fetch(apiUrl("/api/update/start"), {
      method: "POST",
      ...(body
        ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
        : {}),
    })
  )
}

/** Branches the software can switch to, main first. */
export async function fetchUpdateBranches(refresh = false): Promise<string[]> {
  const res = await json<{ branches: string[] }>(
    await fetch(apiUrl(`/api/update/branches${refresh ? "?refresh=1" : ""}`))
  )
  return res.branches
}

/**
 * Power off the serve host (`shutdown -h now`). Refused (409) while an
 * operation or session is running.
 */
export async function shutdownHost(): Promise<{ ok: boolean }> {
  return json(await fetch(apiUrl("/api/host/shutdown"), { method: "POST" }))
}

/**
 * Reboot the serve host (`shutdown -r now`). Refused (409) while an
 * operation or session is running.
 */
export async function restartHost(): Promise<{ ok: boolean }> {
  return json(await fetch(apiUrl("/api/host/restart"), { method: "POST" }))
}

// ---------------------------------------------------------------------------
// Robot connection (detached CAN + 1 Hz motor ping)
// ---------------------------------------------------------------------------

export type RobotState = "disconnected" | "connecting" | "connected" | "busy" | "error"
export type HardwareProfile = "axol" | "mantis"

/**
 * The system-wide device selection — which hardware every operation runs on.
 * Stored with the shared settings on the serve host under this key (so every
 * operator device agrees), mirrored to localStorage for hosts too old to have
 * it, and translated into each run's `mantis` flag at start.
 */
export const HARDWARE_PROFILE_SETTING = "system.hardware_profile"
/** The per-run config flag the device selection becomes on Mantis-capable ops. */
export const HARDWARE_PROFILE_ARG = "mantis"
const HARDWARE_PROFILE_STORAGE = "axolHardwareProfile"

export function parseHardwareProfile(value: unknown): HardwareProfile | null {
  return value === "axol" || value === "mantis" ? value : null
}

export function loadLocalHardwareProfile(): HardwareProfile {
  try {
    return parseHardwareProfile(localStorage.getItem(HARDWARE_PROFILE_STORAGE)) ?? "axol"
  } catch {
    return "axol"
  }
}

export function saveLocalHardwareProfile(profile: HardwareProfile): void {
  try {
    localStorage.setItem(HARDWARE_PROFILE_STORAGE, profile)
  } catch {
    // ignore storage failures (private mode / quota)
  }
}

/** Per-run flags that only make sense on the Axol profile (sim drives the arm
 *  simulator, never the handheld rigs). `jelly_only` is the retired per-run
 *  Jelly-only toggle older hosts still list — Jelly is now inferred from the
 *  attached CAN devices, with the Robot tab's "Axol arms" switch for
 *  arm-free runs. */
const AXOL_ONLY_RUN_FLAGS = new Set(["sim", "jelly_only"])

/**
 * Whether a per-run field is shown/sent for the given device. The legacy
 * `mantis` toggle is never per-run any more, and Axol-only run modes are
 * hidden while Mantis is the selected device.
 */
export function runFieldVisible(key: string, profile: HardwareProfile): boolean {
  if (key === HARDWARE_PROFILE_ARG) return false
  if (profile === "mantis" && AXOL_ONLY_RUN_FLAGS.has(key)) return false
  return true
}

export interface MotorHealth {
  arm: string
  joint: string
  /** null while a task owns the CAN bus: nobody is reading this motor, so its
   *  reachability is unknown rather than last-known. */
  reachable: boolean | null
  /** MotorStatus name from the idle ping (e.g. "OK", "OVER_TEMPERATURE"). */
  status: string | null
  temperature: number | null
  voltage: number | null
}

/** A motor an operation must not drive through: unreachable or errored. */
export interface MotorFault {
  arm: string
  joint: string
  /** Human-readable problem, e.g. "unreachable", "over temperature". */
  problem: string
  temperature: number | null
}

/** The CAN interfaces the robot link opens; null = that arm is disabled. */
export interface RobotChannels {
  left: string | null
  right: string | null
}

export interface RobotStatus {
  state: RobotState
  connected: boolean
  error: string | null
  lastPing: number | null
  motors: MotorHealth[]
  motorCount: number
  reachableCount: number
  /** Faulted motors while connected (server-computed); [] otherwise. */
  faults?: MotorFault[]
  /** Configured CAN interfaces (older hosts omit this). */
  channels?: RobotChannels
  /** Hardware currently shown by the idle diagnostics link. */
  profile?: HardwareProfile
  /** Whether this robot has grippers (older hosts omit this = true). */
  hasGripper?: boolean
}

/** Short display label for a fault, e.g. "L elbow: over temperature (78°C)". */
export function motorFaultLabel(f: MotorFault): string {
  const joint = f.joint.replace(/_/g, " ").toLowerCase()
  const temp =
    f.problem.includes("temp") && f.temperature != null ? ` (${Math.round(f.temperature)}°C)` : ""
  return `${f.arm[0].toUpperCase()} ${joint}: ${f.problem}${temp}`
}

/**
 * The "Before you start" lines for a robot's motor faults, grouped so a
 * powered-off robot reads as one problem instead of one line per motor:
 * - every motor unreachable: one line to turn the device on;
 * - every motor of one side unreachable: one line for that arm (or gripper);
 * - anything else: one line per motor, with `motorFaultLabel`.
 * `device` is "Axol" or "Mantis".
 */
export function motorFaultBlockers(
  faults: MotorFault[],
  motors: MotorHealth[],
  device: "Axol" | "Mantis"
): string[] {
  if (faults.length === 0) return []
  const unreachable = faults.filter((f) => f.problem === "unreachable")
  if (motors.length > 0 && unreachable.length === motors.length) {
    return [`${device} isn't answering. Turn on its power.`]
  }
  const part = device === "Mantis" ? "gripper" : "arm"
  const deadSides = new Set<string>()
  for (const side of new Set(motors.map((m) => m.arm))) {
    const total = motors.filter((m) => m.arm === side).length
    const down = unreachable.filter((f) => f.arm === side).length
    if (total > 1 && down === total) deadSides.add(side)
  }
  const lines = [...deadSides].map(
    (side) =>
      `${side[0].toUpperCase()}${side.slice(1)} ${part} isn't answering. Check its power and cable.`
  )
  for (const f of faults) {
    if (f.problem === "unreachable" && deadSides.has(f.arm)) continue
    lines.push(`Fix the motor fault on ${motorFaultLabel(f)}`)
  }
  return lines
}

/** What keeps a run from using the robot, from the robot link's status. */
export interface RobotReadiness {
  /** The "Before you start" lines; empty when nothing is in the way. */
  blockers: string[]
  /** The same problem in a few words, for an operation's tile; null when none. */
  short: string | null
}

/**
 * Whether the robot a run drives is there to drive: the link is up on the
 * right device and its motors answer without faults. The operation's
 * checklist and its tile both read this, so they always agree.
 *
 * `robotFree` runs (sim, arms off) never touch the Axol arms and skip the
 * Axol checks. A Mantis run always needs its Mantis link.
 */
export function robotReadiness({
  requiresRobot,
  robotFree,
  mantis,
  robot,
}: {
  requiresRobot: boolean
  robotFree: boolean
  mantis: boolean
  robot: RobotStatus | null
}): RobotReadiness {
  const clear: RobotReadiness = { blockers: [], short: null }
  if (!requiresRobot) return clear
  const linked = robot?.state === "connected"
  const profile = robot?.profile ?? "axol"
  if (mantis) {
    if (!linked || profile !== "mantis") {
      return {
        blockers: [linked ? "Connect Mantis instead of Axol" : "Connect Mantis"],
        short: "Connect Mantis",
      }
    }
  } else {
    if (robotFree) return clear
    if (!linked || profile !== "axol") {
      return {
        blockers: [linked ? "Connect Axol instead of Mantis" : "Connect Axol"],
        short: "Connect Axol",
      }
    }
  }
  const device = mantis ? "Mantis" : "Axol"
  const faults = robot?.faults ?? []
  const motors = robot?.motors ?? []
  const blockers = motorFaultBlockers(faults, motors, device)
  if (blockers.length === 0) return clear
  const allDown =
    motors.length > 0 && faults.filter((f) => f.problem === "unreachable").length === motors.length
  return { blockers, short: allDown ? `Turn on ${device}` : "Check the motors" }
}

export async function fetchRobotStatus(): Promise<RobotStatus> {
  return json(await fetch(apiUrl("/api/robot/status")))
}

/**
 * Connect the robot link. An explicit `channels` selection (the CAN adapter
 * picker, used when the Axol hub adapter isn't present) is persisted on the
 * host and reused by every later connect and operation; omit it to connect
 * with the stored/default interfaces.
 */
export async function robotConnect(
  channels?: RobotChannels,
  profile: HardwareProfile = "axol",
  automatic = false
): Promise<RobotStatus> {
  const init: RequestInit = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      leftChannel: channels?.left ?? null,
      rightChannel: channels?.right ?? null,
      channelsSet: channels != null,
      profile,
      automatic,
    }),
  }
  return json(await fetch(apiUrl("/api/robot/connect"), init))
}

export async function robotDisconnect(): Promise<RobotStatus> {
  return json(await fetch(apiUrl("/api/robot/disconnect"), { method: "POST" }))
}

/** One SocketCAN interface on the serve host. */
export interface CanInterface {
  name: string
  up: boolean
}

/** Presence of one configured hardware profile in the host's CAN inventory. */
export interface CanProfilePresence {
  channels: RobotChannels
  /** Configured channels exist, or their exact persisted USB hub is attached. */
  present: boolean
  /** Every configured channel netdev exists and is administratively up. */
  up: boolean
  /** This exact profile/map was manually disconnected on the serve host. */
  automaticConnectSuppressed?: boolean
}

export type CanProfileInventory = Record<HardwareProfile, CanProfilePresence>

export type CanDiscoveryStatus =
  | "ready"
  | "needed"
  | "running"
  | "configured"
  | "partial"
  | "unidentified"
  /** Each arm is on its own adapter: the operator must show which is which. */
  | "identify_arms"
  | "error"

/** Server-owned discovery of an attached, not-yet-trusted Axol/Mantis hub. */
export interface CanDiscoveryState {
  status: CanDiscoveryStatus
  candidateCount: number
  /** Opaque server-local epoch; changes when unresolved attached hardware changes. */
  generation: number
  message?: string
  /** Ends of the serial numbers of leftover adapters nothing answers on. */
  silentAdapters?: string[]
}

/** Presence of one Jelly device's pinned CAN interface in the host's inventory. */
export interface CanDevicePresence {
  /** The interface the device rides on (the lift shares the wheel bus when it
   *  has no chest adapter of its own). */
  channel: string
  present: boolean
  up: boolean
  /** This device was manually disconnected on the serve host. */
  automaticConnectSuppressed?: boolean
}

export type CanDeviceInventory = Record<JellyDevice, CanDevicePresence>

export interface CanInterfaceInventory {
  /** Opaque app-lifetime identity; omitted by older serve releases. */
  serverInstanceId?: string
  interfaces: CanInterface[]
  /** Omitted by serve releases that predate hardware-aware auto-connect. */
  profiles?: CanProfileInventory
  /** Jelly wheel/lift bus presence; omitted by serve releases without Jelly links. */
  devices?: CanDeviceInventory
  /** Omitted by serve releases that predate safe, non-interactive discovery. */
  discovery?: CanDiscoveryState
  /** Each arm is on its own adapter, so the operator can show which is which. */
  canIdentifyArms?: boolean
}

export async function fetchCanInterfaces(): Promise<CanInterfaceInventory> {
  return json(await fetch(apiUrl("/api/can/interfaces")))
}

/** Identify and persist any attached, unassigned Axol/Mantis hub. */
export async function discoverCanHardware(force = false): Promise<CanInterfaceInventory> {
  const path = force ? "/api/can/discover?force=true" : "/api/can/discover"
  return json(await fetch(apiUrl(path), { method: "POST" }))
}

export type ArmSide = "left" | "right"

/** The host waiting for the operator to move one arm by hand. */
export interface ArmIdentificationState {
  phase: "idle" | "starting" | "waiting" | "saving" | "done" | "timeout" | "cancelled" | "error"
  /** The arm the operator is asked to move. */
  arm?: ArmSide
  /** How many arms answer on their own adapters. */
  armsAnswering?: number
  /** Only one arm answers, and the operator must say which one it is. */
  sideNeeded?: boolean
  bothMoved?: boolean
  /** Movement seen so far, 0 to 1. */
  progress?: number
  message?: string
}

/**
 * Start waiting for `arm` to be moved, or switch a running wait to it.
 * `confirm` says that the only arm answering is `arm`.
 */
export async function startArmIdentification(
  arm: ArmSide,
  confirm = false
): Promise<ArmIdentificationState> {
  const query = `arm=${arm}${confirm ? "&confirm=true" : ""}`
  return json(await fetch(apiUrl(`/api/can/identify-arms?${query}`), { method: "POST" }))
}

/** Progress. The host stops waiting when nobody asks for it any more. */
export async function fetchArmIdentification(): Promise<ArmIdentificationState> {
  return json(await fetch(apiUrl("/api/can/identify-arms")))
}

export async function cancelArmIdentification(): Promise<ArmIdentificationState> {
  return json(await fetch(apiUrl("/api/can/identify-arms"), { method: "DELETE" }))
}

// ---------------------------------------------------------------------------
// Jelly wheels + lift (detached CAN + 1 Hz status poll)
// ---------------------------------------------------------------------------

/** Jelly's two auxiliary devices, each on its own idle link. */
export type JellyDevice = "wheels" | "lift"
export const JELLY_DEVICES: readonly JellyDevice[] = ["wheels", "lift"]
export const JELLY_DEVICE_LABELS: Record<JellyDevice, string> = {
  wheels: "Jelly wheels",
  lift: "Jelly lift",
}

/** One wheel motor from the idle ping (IDs 1–4, Damiao). */
export interface WheelMotorHealth {
  /** "front_left" | "front_right" | "back_left" | "back_right" */
  name: string
  id: number
  /** null while a task owns the bus or the link is down. */
  reachable: boolean | null
  status: string | null
  temperature: number | null
  voltage: number | null
}

/** The jelly_legs board's latest status frame. */
export interface LiftBoardStatus {
  homed: boolean
  /** Percent of homed travel (0 = lowered); null until homed. */
  heightPercent: number | null
  moving: boolean
  homing: boolean
  stallFault: boolean
  /** The legs are at different heights; the lift refuses to move. */
  legsUneven?: boolean
  atLower: boolean
  atUpper: boolean
  /** Firmware v0.4+ driver health; null on legacy frames. */
  driversEnabled: boolean | null
  vmPresent: boolean | null
  driverFaultMask: number | null
}

interface JellyLinkStatusBase {
  state: RobotState
  connected: boolean
  error: string | null
  lastPing: number | null
  channel: string
}

export interface JellyWheelsStatus extends JellyLinkStatusBase {
  motors: WheelMotorHealth[]
  motorCount: number
  reachableCount: number
}

/**
 * Jelly's battery, estimated from the 24 V rail the lift board measures
 * (two LiFePO4 packs in parallel; see almond_axol/robot/battery.py).
 */
export interface JellyBattery {
  /** Pack volts (smoothed while resting). */
  voltage: number
  /** State of charge, 0-100, from the resting-voltage curve. */
  percent: number
  /** Rail held above any resting voltage: a charger is connected. */
  charging: boolean
  /** Only a reading taken under lift/wheel load so far: reads low. */
  underLoad: boolean
  /** Seconds since the reading, measured on the robot. */
  ageSeconds: number
  /** False while a task owns the bus or the board went quiet: last known. */
  live: boolean
  /** Where the reading comes from: the packs' BMS, or the lift board's voltage estimate (default). */
  source?: "bms" | "voltage"
  /** BMS only: amps, positive charging. */
  current?: number
  /** BMS only: hours left at the average draw of the last few minutes. */
  hoursLeft?: number | null
  /** BMS only: active protections reported by a pack. */
  protections?: string[]
  /** BMS only: paired packs that are not answering. */
  packsMissing?: number
}

export interface JellyLiftStatus extends JellyLinkStatusBase {
  /** Whether the board answered recently; null while nobody polls it. */
  reachable: boolean | null
  status: LiftBoardStatus | null
  /** Absent on older hosts; null before a reading, with no pack, or on old firmware. */
  battery?: JellyBattery | null
}

export interface JellyStatus {
  wheels: JellyWheelsStatus
  lift: JellyLiftStatus
}

export async function fetchJellyStatus(): Promise<JellyStatus> {
  return json(await fetch(apiUrl("/api/jelly/status")))
}

export async function jellyConnect(device: JellyDevice, automatic = false): Promise<JellyStatus> {
  return json(
    await fetch(apiUrl(`/api/jelly/${device}/connect`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ automatic }),
    })
  )
}

export async function jellyDisconnect(device: JellyDevice): Promise<JellyStatus> {
  return json(await fetch(apiUrl(`/api/jelly/${device}/disconnect`), { method: "POST" }))
}

// ---------------------------------------------------------------------------
// Jelly's LiTime battery packs (BMS over Bluetooth)
// ---------------------------------------------------------------------------

/** One pack's BMS reading (almond_axol/robot/battery_packs.py pack_status_dict). */
export interface BatteryPackReading {
  /** Volts, sum of the cells. */
  voltage: number
  terminalVoltage: number
  /** Amps, positive charging, negative discharging. */
  current: number
  power: number
  /** The BMS's own state of charge, 0-100. */
  soc: number
  /** State of health, %. */
  soh: number
  remainingAh: number
  fullCapacityAh: number
  cycles: number
  dischargedAhTotal: number
  cellTemperature: number
  bmsTemperature: number
  cellVoltages: number[]
  cellSpread: number
  state: string
  charging: boolean
  /** The discharge output was switched off from the LiTime app. */
  dischargeOff: boolean
  protections: string[]
  protectionMask: number
  failureMask: number
  balancingMask: number
}

export interface BatteryPack {
  address: string
  /** Advertised name, e.g. L-24050BNNA70-C01952. */
  name: string | null
  /** The name's unit code (C01952), printed on the pack's QR label. */
  unit: string | null
  connected: boolean
  connecting: boolean
  /** Read in the last few seconds. */
  live: boolean
  ageSeconds: number | null
  error: string | null
  status: BatteryPackReading | null
}

/** The paired packs as one battery (they run in parallel). */
export interface BatteryCombined {
  soc: number
  remainingAh: number
  fullCapacityAh: number
  current: number
  power: number
  voltage: number
  charging: boolean
  maxTemperature: number
  minTemperature: number
  protections: string[]
  dischargeOff: boolean
  /**
   * Hours left at the average draw of the last few minutes; null while
   * charging, until the draw has been measured, or when a pack is silent.
   */
  hoursLeft: number | null
  /** Average amps behind hoursLeft (null until measured; older hosts omit it). */
  averageDraw?: number | null
  /** Seconds the average covers. */
  averageSeconds?: number | null
}

export interface BatteryFindResult {
  address: string
  name: string | null
  unit: string | null
  rssi: number | null
  /** Its current followed this robot's load: one of this robot's packs. */
  matched: boolean
  /** No pack followed the load, and this one is clearly closest to the robot. */
  suggested?: boolean
  /** Extra amps the pack supplied while the load was on. */
  step: number
  score: number
  correlation: number
  meanCurrent: number
  paired: boolean
}

export type BatteryFindState = "idle" | "scanning" | "connecting" | "measuring" | "done" | "error"

export interface BatteryFind {
  state: BatteryFindState
  progress?: number
  /** Length of the measuring step. */
  seconds?: number
  results?: BatteryFindResult[]
  skipped?: { address: string; name: string | null; reason: string }[]
  error?: string
  /** Started by the server on a Jelly with nothing paired. */
  auto?: boolean
  /** That automatic run paired the packs it found. */
  autoPaired?: boolean
}

export interface BatteryPacksStatus {
  /** False when the host has no usable Bluetooth. */
  available: boolean
  unavailableReason: string | null
  paired: boolean
  packs: BatteryPack[]
  /** Live packs combined; null before any reading. */
  combined: BatteryCombined | null
  /** Every paired pack read in the last few seconds. */
  allLive: boolean
  find: BatteryFind
  /** The server finds the packs by itself on a Jelly with none paired. */
  autoFind?: boolean
}

export async function fetchBatteryStatus(): Promise<BatteryPacksStatus> {
  return json(await fetch(apiUrl("/api/battery/status")))
}

export async function startBatteryFind(): Promise<BatteryPacksStatus> {
  return json(await fetch(apiUrl("/api/battery/find"), { method: "POST" }))
}

export async function cancelBatteryFind(): Promise<BatteryPacksStatus> {
  return json(await fetch(apiUrl("/api/battery/find/cancel"), { method: "POST" }))
}

export async function pairBatteryPacks(
  packs: { address: string; name?: string | null }[]
): Promise<BatteryPacksStatus> {
  return json(
    await fetch(apiUrl("/api/battery/pair"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ packs }),
    })
  )
}

/** Forget one pack, or every pack when `address` is omitted. */
export async function unpairBatteryPacks(address?: string): Promise<BatteryPacksStatus> {
  return json(
    await fetch(
      apiUrl("/api/battery/unpair"),
      address
        ? {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ address }),
          }
        : { method: "POST" }
    )
  )
}

// ---------------------------------------------------------------------------
// Jelly safety board (software E-stop; always connected, tasks included)
// ---------------------------------------------------------------------------

/** One status frame from the safety board (almond_axol/robot/safety.py). */
export interface SafetyBoardStatus {
  /** The E-Stop is released and its loop is fed. */
  estopOk: boolean
  /** The start latch is sealed in. */
  latched: boolean
  /** The contactor is closed: Axol has power. */
  outputOn: boolean
  /** No software stop is in force. */
  softwareEnable: boolean
  remoteStartActive: boolean
  /** A firmware update is running: power stays off until it finishes. Absent on older hosts. */
  updateLocked?: boolean
  heartbeatOn: boolean
  /** The 24 V rail is high enough to switch the contactor. */
  supplyOk: boolean
  supplyVolts: number
  outputVolts: number
  /** Why the software enable is off: "none" | "can" | "heartbeat" | "console" | "update". */
  stopCause: string
  firmware: string
  faults: {
    /** Any relay reading back wrong: the board needs service. */
    relay: boolean
    k2Stuck: boolean
    k2NoClose: boolean
    k1PoleB: boolean
    remoteStartFailed: boolean
    heartbeatLost: boolean
    /** The 24 V supply dipped since the last start (firmware 0.4+). Absent on older hosts. */
    supplyDip?: boolean
  }
}

export interface SafetyLinkStatus {
  channel: string
  /** The host has the board's bus open. */
  connected: boolean
  /** Closed for CAN discovery. */
  paused: boolean
  /** A power cycle is running. Absent on older hosts. */
  powerCycling?: boolean
  /** A safety board has answered since the server started. False on a Jelly without one. */
  detected: boolean
  /** The board answered within the last second. */
  reachable: boolean
  ageSeconds: number | null
  /** The latest frame (kept, with `reachable` false, when the board goes quiet). */
  status: SafetyBoardStatus | null
  error: string | null
}

export async function fetchSafetyStatus(): Promise<SafetyLinkStatus> {
  return json(await fetch(apiUrl("/api/safety/status")))
}

/** Software E-stop. Rejects unless the board confirmed that power is off. */
export async function safetyStop(): Promise<SafetyLinkStatus> {
  return json(await fetch(apiUrl("/api/safety/stop"), { method: "POST" }))
}

/** Switch power back on, like the green on-switch. Rejects with the reason it did not. */
export async function safetyStart(): Promise<SafetyLinkStatus> {
  return json(await fetch(apiUrl("/api/safety/start"), { method: "POST" }))
}

/**
 * Switch Axol's power off for a few seconds and back on, which resets every
 * motor on it. Rejects with the reason when the board refuses or power does
 * not come back.
 */
export async function safetyPowerCycle(): Promise<SafetyLinkStatus> {
  return json(await fetch(apiUrl("/api/safety/power-cycle"), { method: "POST" }))
}

/** A firmware image the serve host validated and stored for `lift.update`, `safety.update` or `mantis.update`. */
export interface FirmwareUpload {
  /** Host-side path, passed as the run's `--firmware` argument. */
  path: string
  version: string
  built: string
  buildId: string
  size: number
}

export type LiftFirmwareUpload = FirmwareUpload

/** Which board a firmware file is for: the lift (jelly_legs), the safety board or the Mantis trigger. */
export type FirmwareBoard = "lift" | "safety" | "mantis"

/** Upload a board's firmware.bin; the host rejects any other board's file. */
export async function uploadFirmware(board: FirmwareBoard, file: Blob): Promise<FirmwareUpload> {
  return json(
    await fetch(apiUrl(`/api/${board}/firmware`), {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    })
  )
}

/** Upload a jelly_legs firmware.bin; the host rejects anything else. */
export async function uploadLiftFirmware(file: Blob): Promise<FirmwareUpload> {
  return uploadFirmware("lift", file)
}

/** Healthy = reachable on CAN and reporting no error status. */
export function wheelMotorHealthy(m: WheelMotorHealth): boolean {
  return m.reachable === true && (m.status === "OK" || m.status === "DISABLED" || m.status == null)
}

/** Faulted wheels while connected: unreachable or in an error state. */
export function wheelFaults(status: JellyWheelsStatus | null | undefined): WheelMotorHealth[] {
  if (!status || !status.connected) return []
  return status.motors.filter((m) => m.reachable != null && !wheelMotorHealthy(m))
}

/** Lift board problems worth a red dot: silent board, uneven legs, stall, or driver fault. */
export function liftFaultLabel(status: JellyLiftStatus | null | undefined): string | null {
  if (!status || status.state !== "connected") return null
  if (status.reachable === false) return "Lift board not answering"
  const board = status.status
  if (!board) return null
  if (board.legsUneven) return "Lift legs uneven"
  if (board.stallFault) return "Lift stalled"
  if (board.driverFaultMask) return "Lift driver fault"
  if (board.vmPresent === false) return "No power to lift motors"
  return null
}

/** A busy race, transport interruption, or server fault may retry on the next inventory poll. */
export function canDiscoveryRequestCanRetry(error: unknown): boolean {
  return (
    error instanceof TypeError ||
    (error instanceof ApiRequestError && (error.status === 409 || error.status >= 500))
  )
}

// ---------------------------------------------------------------------------
// Local ZED cameras (attached to the serve machine)
// ---------------------------------------------------------------------------

/** One ZED camera detected on the serve machine. */
export interface CameraDevice {
  serial: number
  model: string
  /** "mono" (ZED-X One) | "stereo" (ZED X). */
  kind: string
}

export interface CameraDetectResult {
  devices: CameraDevice[]
  /** Why detection failed (e.g. pyzed not installed); null when it worked. */
  error: string | null
}

export async function detectCameras(): Promise<CameraDetectResult> {
  return json(await fetch(apiUrl("/api/cameras/detect")))
}

export async function restartCameraDaemon(): Promise<{ ok: boolean; error: string | null }> {
  return json(await fetch(apiUrl("/api/cameras/restart-daemon"), { method: "POST" }))
}

// -- Quest over USB (adb reverse pose tunnel) -----------------------------

export interface UsbStatus {
  installed: boolean
  serial: string | null
  // "none" | "device" | "unauthorized" | "offline" | raw adb state string
  state: string
  reverseActive: boolean
  ready: boolean
}

export async function fetchUsbStatus(): Promise<UsbStatus> {
  return json(await fetch(apiUrl("/api/usb/status")))
}

export async function usbConnect(): Promise<UsbStatus> {
  return json(await fetch(apiUrl("/api/usb/connect"), { method: "POST" }))
}

/**
 * Disable (true) or restore (false) the headset's proximity sensor over adb.
 * Disabled, the Quest stays awake with nobody wearing it — headless sessions
 * keep their pose stream. Holds until restored or the headset reboots.
 */
export async function setQuestProximityDisabled(disabled: boolean): Promise<{ ok: boolean }> {
  return json(
    await fetch(apiUrl("/api/usb/proximity"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ disabled }),
    })
  )
}

// ---------------------------------------------------------------------------
// In-process operations (teleop / gravity-comp / collect-data / run-policy)
// ---------------------------------------------------------------------------

/** An in-process operation's id. Open-ended: the set comes from the connected
 *  serve host's command registry, which a downstream package can add to. */
export type OperationId = string

/** Episode lifecycle phase, surfaced so the control panel on any
 *  computer shows the right episode controls (not just the tab that started it).
 *  Open-ended: an episode control can define its own phases (collect-data's
 *  "countdown" / "contact", or a downstream package's) — the panel renders the
 *  server-driven `message`/`controls` then and never needs to know them. */
export type PolicyPhase = string

/** One episode-control button the running op offers right now (server-driven). */
export interface EpisodeControlSpec {
  /** Command pushed to /api/op/episode when clicked. */
  command: string
  label: string
  /** Arm on first click and require a second, confirming click — the panel's
   *  stand-in for the headset's double-press save/discard confirmation. */
  confirm?: boolean
  /** Render as a text field + submit button instead of a plain button;
   *  submitting posts `${command} ${text}` (e.g. a downstream op's
   *  post-episode notes). */
  input?: boolean
  /** The input's placeholder — doubles as the operator instruction (e.g.
   *  which episode the text attaches to). */
  placeholder?: string
  /** The current server-side text, prefilled whenever the input (re)appears
   *  so a submitted value survives phase changes and can be edited. */
  value?: string
  /** Send the text by itself shortly after typing stops (no Enter or submit
   *  button needed); a click on one of the box's buttons sends pending text
   *  first. For inputs whose value the op reads later, e.g. the next
   *  episode's task name read when recording starts. */
  autoSubmit?: boolean
  /** Clearing the field sends the bare command, so the op drops its text
   *  (otherwise an empty field sends nothing and the op keeps its value). */
  allowEmpty?: boolean
}

/** One labelled line of an episode brief; a list value renders one entry per line. */
export interface EpisodeBriefItem {
  label: string
  value: string | string[]
  /** Call it out (e.g. which arm to use). */
  emphasis?: boolean
}

/** One thing drawn in a cell of an episode brief's layout grid. */
export interface EpisodeBriefPlacement {
  /** Keys into the grid's `cols` / `rows`. */
  col: string
  row: string
  label: string
  detail?: string
  /** How it is drawn: `object` (what the episode manipulates), `target` (where
   *  it goes), `zone` (an area to keep clear / place into), `reference`,
   *  `container`, `distractor`. Unknown roles draw neutrally. */
  role?: string
  /** Orientation in degrees, counter-clockwise seen from above. */
  rotation?: number
}

/** A top-down layout diagram: rows run away from the viewer (first row
 *  farthest), columns left to right; `footer` names the near edge. */
export interface EpisodeBriefGrid {
  cols: { key: string; label: string }[]
  rows: { key: string; label: string }[]
  items: EpisodeBriefPlacement[]
  footer?: string
}

/**
 * A structured instruction card for the episode about to record (or
 * recording): e.g. a scripted scene's setup, so an operator can arrange the
 * workspace without reading a spreadsheet. Everything but `title` optional.
 */
export interface EpisodeBrief {
  /** Small caption above the title (a section / group name). */
  eyebrow?: string
  title: string
  /** Short status chip beside the title ("Already recorded"). */
  tag?: string
  /** `done` tints the card as completed. */
  tone?: "default" | "done"
  /** The instruction itself, shown large. */
  headline?: string
  items?: EpisodeBriefItem[]
  note?: string
  progress?: { done: number; total: number; label?: string }
  grid?: EpisodeBriefGrid
}

export interface TrackingDiagnostics {
  enabled: boolean
  state:
    | "disabled"
    | "waiting_for_ready"
    | "armed"
    | "capturing"
    | "saving"
    | "saved"
    | "error"
    | "closed"
  armed?: boolean
  capture_count?: number
  capture_limit?: number
  pending_capture?: boolean
  latest_path?: string | null
  error?: string | null
  counters?: Record<string, number>
}

export interface TrackingQuality {
  /** Automatic fault capture is independent of tracking and episode validity. */
  diagnostics?: TrackingDiagnostics
  controlState?: "engaged" | "recovering" | "awaiting_engagement"
  reengageRequired?: boolean
  triggersLive?: { left: boolean; right: boolean }
  pairSkewMs?: number
  status: "checking" | "ready" | "warning" | "error"
  reasons: string[]
  faultCount: number
  lastFault: string | null
  /** Persistent setup faults require a new validation, not visibility recovery. */
  calibrationRequired?: boolean
  /** The tracking process exited or its reader failed. */
  nativeFailure?: boolean
  /** Remains set for the failed take, even after live tracking recovers. */
  retakeRequired: boolean
  /** Preserved after rejecting a take, until the next recording starts. */
  lastEpisodeFault?: string | null
  trackers?: Record<string, unknown>
}

export interface PolicyState {
  phase: PolicyPhase
  episodesRecorded: number
  /** Operator status line; when present it replaces the panel's built-in
   *  phase text (lets the op mirror what the headset HUD would say). */
  message?: string
  /** Buttons to render; when present they replace the panel's built-in
   *  run-policy Start/Save/Discard set. */
  controls?: EpisodeControlSpec[]
  /** 1-based number of the episode being recorded next/now, when the op
   *  tracks a dataset episode index (mirrors the headset HUD readout). */
  episode?: number
  /** The dataset this session records into (the dataset preview follows it). */
  dataset?: { repoId: string; root: string }
  /** What to set up / do for this episode, as a card above the status line. */
  brief?: EpisodeBrief
  /** Why the last episode was not saved (quality-gate rejection, capture or
   *  save failure). Persists until the next episode starts recording. */
  notice?: { level: "error"; message: string }
  /** Live Mantis pose checks and the current take's latched failure state. */
  trackingQuality?: TrackingQuality
}

/**
 * How the robot computer keeps Teleop running with no page open: the
 * cameras, the 3D scene and the IK solver, with the arm motors off. It never
 * turns the arm motors on: that is the Motors switch.
 */
export interface KeepReadyStatus {
  /** The robot computer starts Teleop by itself. */
  enabled: boolean
  /** `paused`: an operator stopped Teleop, and it stays stopped until started. */
  state: "off" | "paused" | "waiting" | "connecting" | "starting" | "ready"
  /** Why Teleop isn't running yet, for the operator. */
  message: string | null
}

/** The running Teleop's arm motors. */
export interface MotorsState {
  on: boolean
  /** A switch on its way: the arms move to rest first. */
  changing: "on" | "off" | null
  /** Why the last switch did not happen. */
  error: string | null
  /** Teleop can turn the motors off and keep running (on the robot, not in the simulator). */
  switchable: boolean
}

export interface OpStatus {
  running: boolean
  session: SessionInfo | null
  /** Present only while an op declaring an episode control is running
   *  (collect-data / run-policy / waypoints); null otherwise. */
  policy: PolicyState | null
  /** An operation could not confirm it disabled the motors and the server's
   *  own probe afterwards could not prove them torque-free either, so it
   *  keeps the robot reserved (older hosts omit this). */
  lockout?: boolean
  /** How the host keeps Teleop ready (absent on a host that predates it). */
  keepReady?: KeepReadyStatus
  /** The running Teleop's arm motors; null while no Teleop runs (absent on
   *  a host that predates the Motors switch). */
  motors?: MotorsState | null
}

export async function fetchOpStatus(): Promise<OpStatus> {
  return json(await fetch(apiUrl("/api/op/status")))
}

/**
 * Start an operation. With `prepare`, the robot computer first connects the
 * hardware the run needs (the arms, Jelly's wheels and lift).
 */
export async function startOperation(
  op: OperationId,
  args: Record<string, FormValue>,
  cameras?: CameraSpec,
  prepare = false
): Promise<SessionInfo> {
  return json(
    await fetch(apiUrl("/api/op/start"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ op, args, cameras: cameras ?? null, ...(prepare ? { prepare } : {}) }),
    })
  )
}

/**
 * Turn the running Teleop's arm motors on (the arms then move to rest) or
 * off (after the arms move to rest). Teleop keeps running.
 */
export async function setTeleopMotors(on: boolean): Promise<MotorsState> {
  const answer = await json<{ motors: MotorsState }>(
    await fetch(apiUrl("/api/teleop/motors"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ on }),
    })
  )
  return answer.motors
}

/** What a teleop Stop does with the arms: park them, or leave them holding. */
export type StopArms = "rest" | "hold"

export async function stopOperation(arms?: StopArms): Promise<SessionInfo> {
  return json(
    await fetch(apiUrl("/api/op/stop"), {
      method: "POST",
      ...(arms
        ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify({ arms }) }
        : {}),
    })
  )
}

/**
 * Stop, unless teleop's arms are away from rest: then nothing stops and the
 * answer is `{ needsChoice: true }`, so the panel can ask what the arms do.
 */
export async function stopOperationOrAsk(): Promise<SessionInfo | { needsChoice: true }> {
  return json(
    await fetch(apiUrl("/api/op/stop"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ arms: "ask" }),
    })
  )
}

/**
 * Lift the hardware-cleanup lockout. The server pings every motor first and
 * refuses (409) unless each one reads disabled or does not answer, so this is
 * a request to re-check the hardware rather than an override.
 */
export async function clearOperationLockout(): Promise<{ cleared: boolean }> {
  return json(await fetch(apiUrl("/api/op/clear-lockout"), { method: "POST" }))
}

/** run-policy episode control: ``start`` | ``s`` (save) | ``r`` (rerecord) | ``q`` (quit). */
export async function sendEpisodeCommand(command: string): Promise<{ ok: boolean }> {
  return json(
    await fetch(apiUrl("/api/op/episode"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command }),
    })
  )
}

// ---------------------------------------------------------------------------
// Datasets on disk (the operation panels' shared repo-id picker)
// ---------------------------------------------------------------------------

/** How a dataset is stored: a LeRobot dataset, or one MCAP file per episode. */
export type DatasetFormat = "lerobot" | "mcap"

/** One dataset found on the serve host (see /api/datasets). */
export interface DatasetInfo {
  /** Repo id relative to the datasets root — accepted by dataset operations. */
  repoId: string
  /** Absolute dataset directory on the serve host. */
  root: string
  episodes: number | null
  fps: number | null
  /** Missing on older hosts, which list LeRobot datasets only. */
  format?: DatasetFormat
  /** MCAP recordings: the files' total size. */
  sizeBytes?: number | null
}

/** The format of a listed dataset (LeRobot when the host doesn't say). */
export function datasetFormat(
  dataset: { format?: DatasetFormat } | null | undefined
): DatasetFormat {
  return dataset?.format ?? "lerobot"
}

/** Datasets on the serve host, newest first. Empty on older hosts (404). */
export async function fetchDatasets(): Promise<DatasetInfo[]> {
  const res: { datasets?: DatasetInfo[] } = await json(await fetch(apiUrl("/api/datasets")))
  return res.datasets ?? []
}

/** Where one camera's frames for an episode sit inside its mp4 (seconds). */
export interface EpisodeVideoSpan {
  from: number
  to: number
}

/** One recorded camera of an MCAP episode, as its metadata describes it. */
export interface McapCamera {
  topic: string
  frames: number
  fps: number | null
  width: number | null
  height: number | null
}

/** One topic of an MCAP episode and how many messages it holds. */
export interface McapTopic {
  topic: string
  type: string
  messages: number
}

/** An MCAP episode's file details (see recording/mcap/browser.py). */
export interface McapEpisodeDetails {
  file: string
  sizeBytes: number
  /** When the episode started, ISO 8601. */
  startTime: string
  uuid: string
  operator: string
  /** "success" or "failure" (a discarded take saved as one), or "". */
  outcome: string
  robotSerial: string
  softwareVersion: string
  codec: string
  keyframeInterval: number
  /** Keyed by camera (the video topic without /video). */
  cameras: Record<string, McapCamera>
  topics: McapTopic[]
  /** The Episode metadata pairs saved with it. */
  custom: Record<string, string>
}

/** One saved episode, as the dataset preview lists it. */
export interface DatasetEpisode {
  /** LeRobot's 0-based episode_index, or the MCAP file's number. */
  index: number
  length: number
  durationS: number
  tasks: string[]
  /** Keyed by camera feature (e.g. observation.images.overhead), or by the
   *  MCAP camera (e.g. /head/left). */
  videos: Record<string, EpisodeVideoSpan>
  /** MCAP episodes only. */
  mcap?: McapEpisodeDetails
}

export interface DatasetEpisodes {
  repoId: string
  root: string
  /** Missing on older hosts (LeRobot). */
  format?: DatasetFormat
  fps: number
  cameras: string[]
  /** Every task string in the dataset, in task_index order. */
  tasks: string[]
  episodes: DatasetEpisode[]
  /** meta/episodes files (or MCAP files) that could not be read: a save in
   *  progress, or a file cut short. */
  unreadableFiles: number
  /** MCAP recordings: the files' total size. */
  sizeBytes?: number
}

/** The URL that downloads one MCAP episode's file. */
export function mcapDownloadUrl(repoId: string, episode: number): string {
  const q = new URLSearchParams({ repo_id: repoId, episode: String(episode) })
  return apiUrl(`/api/datasets/mcap?${q}`)
}

/** A dataset's saved episodes (includes a live session's, once saved). */
export async function fetchDatasetEpisodes(repoId: string): Promise<DatasetEpisodes> {
  const q = new URLSearchParams({ repo_id: repoId })
  return json(await fetch(apiUrl(`/api/datasets/episodes?${q}`)))
}

/** One gripper mount's pose per frame, in the robot model's root frame:
 *  metres and an axis-angle vector (radians). */
export type EpisodePose = Record<"x" | "y" | "z" | "rx" | "ry" | "rz", (number | null)[]>

/** One saved episode's robot data (see the host's recording/episode_data.py). */
export interface EpisodeData {
  repoId: string
  episode: number
  fps: number
  frames: number
  /** "cartesian" when the state records gripper poses (Mantis), else joints. */
  space: "joint" | "cartesian"
  /** Seconds from the episode's first frame. */
  t: number[]
  /** Measured values per feature name ("left_elbow.pos", "left_ee.x", ...). */
  state: Record<string, (number | null)[]>
  /** Commanded values per feature name. */
  action: Record<string, (number | null)[]>
  /** Measured gripper-mount poses: recorded, or from the joints. */
  pose: Partial<Record<"left" | "right", EpisodePose>>
  /** Commanded gripper-mount poses. */
  actionPose: Partial<Record<"left" | "right", EpisodePose>>
  /** Mantis datasets: camera-to-tracker skew per frame, in ms. */
  poseLagMs: (number | null)[] | null
  /** DAgger datasets: frames where the operator took over. */
  intervention: boolean[] | null
  checks: {
    droppedFrames: number
    longestGapS: number
    jointJump: { name: string; deg: number; t: number } | null
    poseJump: { side: "left" | "right"; m: number; t: number } | null
  }
}

export async function fetchEpisodeData(repoId: string, episode: number): Promise<EpisodeData> {
  const q = new URLSearchParams({ repo_id: repoId, episode: String(episode) })
  return json(await fetch(apiUrl(`/api/datasets/episode-data?${q}`)))
}

/** Keep every Nth frame for a preview at `previewFps` (mirrors the host's
 *  `dataset_browser.preview_step`; 1 = every frame). */
export function previewStep(datasetFps: number, previewFps: number): number {
  if (previewFps <= 0 || datasetFps <= 0) return 1
  return Math.max(1, Math.round(datasetFps / previewFps))
}

/** Where a player finds one camera's episode: the URL and its span in it. */
export interface EpisodeVideoSource {
  url: string
  span: EpisodeVideoSpan
}

/**
 * One camera's episode video, as the host's player cut: just the episode
 * (starting at 0), with the mp4's index first so it plays before it has
 * downloaded, keeping every Nth frame for a `previewFps` below the dataset's
 * (0 = every frame). The media fragment makes the browser stop at the end.
 */
export function episodeVideoSource(
  repoId: string,
  episode: DatasetEpisode,
  camera: string,
  datasetFps: number,
  previewFps = 0
): EpisodeVideoSource {
  const original = episode.videos[camera]
  const span = { from: 0, to: original.to - original.from }
  const q = new URLSearchParams({
    repo_id: repoId,
    episode: String(episode.index),
    camera,
    fps: String(previewFps > 0 ? previewFps : datasetFps || 1),
  })
  const fragment = `#t=${span.from.toFixed(3)},${span.to.toFixed(3)}`
  return { url: apiUrl(`/api/datasets/video?${q}${fragment}`), span }
}

/** Rename a saved episode's task (409 while a save holds the dataset). */
export async function setEpisodeTask(
  repoId: string,
  episode: number,
  task: string
): Promise<DatasetEpisode> {
  const res: { episode: DatasetEpisode } = await json(
    await fetch(apiUrl(`/api/datasets/episodes/${episode}/task`), {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repoId, task }),
    })
  )
  return res.episode
}

/** One row of a per-run field's server-side pick list. */
export interface FieldSuggestionRow {
  value: string
  /** Secondary text shown next to the value (e.g. the run it came from). */
  label: string | null
}

/**
 * The pick list a command declares for one per-run field (CommandDef
 * ``field_suggestions``). A provider failure comes back as an empty list plus
 * the reason, so the caller can keep the plain input and say why; an
 * undeclared field (or an older host) is a 404 and throws.
 */
export async function fetchFieldSuggestions(
  command: string,
  field: string
): Promise<{ suggestions: FieldSuggestionRow[]; error: string | null }> {
  const res: { suggestions?: FieldSuggestionRow[]; error?: string | null } = await json(
    await fetch(
      apiUrl(
        `/api/commands/${encodeURIComponent(command)}/suggestions/${encodeURIComponent(field)}`
      )
    )
  )
  return { suggestions: res.suggestions ?? [], error: res.error ?? null }
}

/** Which eye(s) of a stereo ZED X to use, per branch. */
export type StereoEyes = "both" | "left" | "right"

export type CameraSlot = "overhead" | "left_arm" | "right_arm"

/** Per-camera participation in a branch (streaming or recording):
 * - `false` — camera opted out of this branch.
 * - `true` — mono camera opted in.
 * - an eye name — stereo camera opted in with that eye selection.
 */
export type BranchSel = boolean | StereoEyes

/** "off" disables a whole branch (streaming or recording) globally. */
export const RESOLUTION_OFF = "off"

/** Local camera setup forwarded with op starts (see serve/runner.py).
 *
 * The serials map camera slots to the ZED cameras attached to the serve
 * machine. Streaming (the headset feed) and recording (the dataset) are
 * configured independently — globally and per camera:
 *
 * - `stream_resolution` / `record_resolution` set the capture and dataset
 *   resolutions; `"off"` disables that whole branch.
 * - `stream` / `record` decide, per slot, whether the camera takes part (and,
 *   for stereo, which eyes) — so an operator can stream both eyes for depth
 *   while recording one, stream a camera without recording it (or vice versa),
 *   or turn either branch off entirely.
 */
export interface CameraSpec {
  serials: Record<CameraSlot, string>
  /** Mantis camera assignments. Missing slots inherit the legacy Axol map. */
  mantis_serials?: Partial<Record<CameraSlot, string>>
  /** Capture resolution → headset stream (full quality), or `"off"`. */
  stream_resolution?: string
  /** Dataset downscale target (collect-data recording), or `"off"`. */
  record_resolution?: string
  /** Per-slot streaming participation (headset feed). */
  stream?: Partial<Record<CameraSlot, BranchSel>>
  /** Per-slot recording participation (dataset). */
  record?: Partial<Record<CameraSlot, BranchSel>>
  /** @deprecated legacy single resolution; read as `stream_resolution`. */
  resolution?: string
  /** Neural depth model for Teleop's 3D scene, by camera role. A ZED SDK
   *  mode (`"NEURAL_PLUS"`), or `"auto"` / unset for the computer's default. */
  depth_models?: Partial<Record<DepthRole, string>>
}

/** Camera roles a depth model is picked for. */
export type DepthRole = "head" | "wrist"

/**
 * How long the reachability probe waits before declaring the host absent.
 * Without this, a fetch to an absent host sits in TCP retries for a minute or
 * more with the UI stuck on "Connecting…". Kept just high enough for a live
 * LAN host's worst case (mDNS .local resolution + TCP + TLS handshake over
 * Wi-Fi); much lower and slow-but-alive hosts get misreported as offline.
 */
const CONNECT_TIMEOUT_MS = 2_000

export async function fetchCommands(): Promise<CommandSpec[]> {
  // Fail fast on an absent host by racing the timer against a probe that
  // answers from memory (/api/op/status — any HTTP response, even a 404 from
  // an older host, proves it's alive). The timer must not cover /api/commands
  // itself: its first call after a serve start imports every command's config
  // module to build the schemas and can take well past the timeout, so racing
  // it misreported a slow-but-alive host as offline — the first connect after
  // a cert authorization always failed and only the retry (against the
  // then-warm schema cache) got through.
  try {
    await fetch(apiUrl("/api/op/status"), {
      signal: AbortSignal.timeout(CONNECT_TIMEOUT_MS),
    })
  } catch (e) {
    if (e instanceof DOMException && (e.name === "TimeoutError" || e.name === "AbortError")) {
      throw new Error(`no response from the Host Computer after ${CONNECT_TIMEOUT_MS / 1000}s`)
    }
    throw e
  }
  return json(await fetch(apiUrl("/api/commands")))
}

export async function fetchSessions(): Promise<SessionInfo[]> {
  return json(await fetch(apiUrl("/api/sessions")))
}

/** Whether Teleop uses the camera calibration (`/api/calibration/status`). */
export interface CalibrationUse {
  /** Teleop places the cameras or the arms from the calibration. */
  in_use: boolean
  /** One sentence for the Calibration tab. */
  message: string
  /** One sentence per part of the calibration that is left out. */
  problems?: string[]
  /** Changes when the robot model Teleop uses changes. Empty without a calibration. */
  model_id?: string
}

export async function fetchCalibrationUse(): Promise<CalibrationUse> {
  return json(await fetch(apiUrl("/api/calibration/status")))
}

export async function runCommand(
  command: string,
  args: Record<string, FormValue>
): Promise<SessionInfo> {
  return json(
    await fetch(apiUrl("/api/run"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command, args }),
    })
  )
}

export async function stopSession(id: string): Promise<SessionInfo> {
  return json(await fetch(apiUrl(`/api/sessions/${id}/stop`), { method: "POST" }))
}

/** Answer a session's interactive prompt (empty line = a bare "Enter"). */
export async function sendSessionInput(id: string, line = ""): Promise<{ ok: boolean }> {
  return json(
    await fetch(apiUrl(`/api/sessions/${id}/input`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ line }),
    })
  )
}

export type TrackerBackend = "survive"

export interface TrackerBinding {
  complete: boolean
  left: string | null
  right: string | null
}

export type TrackerTransformStatus = "measured" | "factory" | "candidate" | "missing"

export interface TrackerTransformReadiness {
  left: TrackerTransformStatus
  right: TrackerTransformStatus
}

export interface QuestTrackerReadiness {
  binding: "automatic-handedness"
  installed: boolean
  transforms: TrackerTransformReadiness
  calibrationKey: string | null
  controllerProfile: string | null
  poseSpace: "grip" | "target-ray" | null
  availableCalibrationKeys: string[]
  datumStatus: "configured" | "ambiguous" | "invalid" | "missing"
  liveDatum?: {
    left: { profile: string | null; poseSpace: "grip" | "target-ray" | null }
    right: { profile: string | null; poseSpace: "grip" | "target-ray" | null }
    commonKey: string | null
    observedAt: number
    ageSeconds: number
    live: boolean
  } | null
}

export interface LighthouseTrackerReadiness {
  binding: TrackerBinding
  installed: boolean
  available: boolean
  pairingCli: boolean
  pinnedBuild: boolean
  udevReady: boolean
  pinnedRef: string
  buildRevision: string
  installedRef: string | null
  installedBuildRevision: string | null
  issues: string[]
  transforms: TrackerTransformReadiness
  /**
   * Last base-station survey from Check base stations or Identify trackers.
   * `null` until one has run on this host; absent on older serve hosts.
   */
  baseStations?: LighthouseBaseStationSurvey | null
  expectedBaseStations?: number
  /**
   * Host-wide tracking policy. Only "strict" requires a passed validation
   * before collection and marks faulty takes for retake. Absent on older
   * serve hosts, which never enforced it.
   */
  qualityMode?: LighthouseQualityMode
  /** Absent on hosts without stationary tracking validation. */
  validation?: LighthouseValidation | null
}

export type LighthouseQualityMode = "standard" | "strict"

export async function saveLighthouseQualityMode(
  mode: LighthouseQualityMode
): Promise<{ mode: LighthouseQualityMode }> {
  return json(
    await fetch(apiUrl("/api/tracker/lighthouse/quality"), {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    })
  )
}

export interface LighthouseValidation {
  status: "passed" | "failed" | "stale" | "missing" | "needs_identification"
  valid: boolean
  checkedAt?: number | null
  expiresAt?: number | null
  expectedBaseStations?: number
  baseStations?: unknown
  trackers?: unknown
  metrics?: Record<string, unknown>
  problems: string[]
  calibrated?: boolean
  /**
   * Why a passed check went stale: "expired", "refined" (only the native
   * calibration changed), "setup" or "unverifiable". Absent on older hosts.
   */
  staleCauses?: Array<"expired" | "refined" | "setup" | "unverifiable">
}

export interface LighthouseBaseStationSurvey {
  checkedAt: number
  /**
   * Serials of the base stations a tracker actually received during the check,
   * keyed by the channel number reported by the runtime (1–16).
   */
  channels: Record<string, string[]>
  /** Stations libsurvive replayed from its saved calibration; not counted as seen. */
  savedChannels?: Record<string, string[]>
  clashingChannels: number[]
  baseStationCount: number
  /** How many stations the rig is expected to have; absent in older surveys. */
  expectedBaseStations?: number
  trackers: string[]
  /** Operator-facing problems, each ending with the fix. */
  problems: string[]
}

export interface TrackerSourceReadiness {
  quest: QuestTrackerReadiness
  lighthouse: LighthouseTrackerReadiness
}

export interface TrackerBindingsSnapshot {
  bindings: Record<TrackerBackend, TrackerBinding>
  /** Non-invasive setup checks; absent on older serve hosts. */
  sources?: TrackerSourceReadiness
  /** Resolved trigger/gripper channels; absent on older serve hosts. */
  channels?: RobotChannels
}

export async function fetchTrackerBindings(): Promise<TrackerBindingsSnapshot> {
  return json(await fetch(apiUrl("/api/tracker/bindings"), { cache: "no-store" }))
}

export type MantisTrackerSource = "quest" | "lighthouse"

export type TrackerCalibrationStatus = TrackerTransformStatus | "unbound"

export interface TrackerCalibrationSide {
  key: string | null
  status: TrackerCalibrationStatus
  /** Exact active and legacy/same-family entries eligible for explicit removal. */
  overrideKeys?: string[]
  /** Content revisions guarding confirmation-gated removal against stale tabs. */
  overrideRevisions?: Record<string, string>
  /** Measured saved values are returned; factory/candidate values stay null. */
  pos: [number, number, number] | null
  quat: [number, number, number, number] | null
}

export interface TrackerCalibrationSnapshot {
  path: string
  source: MantisTrackerSource
  keys: { left: string | null; right: string | null }
  left: TrackerCalibrationSide
  right: TrackerCalibrationSide
}

export interface TrackerCalibrationValue {
  /** Echoed active key; the host rejects the write if identification changed. */
  key: string
  pos: [number, number, number]
  quat: [number, number, number, number]
}

export type TrackerCalibrationUpdate = Partial<Record<"left" | "right", TrackerCalibrationValue>>

export async function fetchTrackerCalibration(
  source: MantisTrackerSource
): Promise<TrackerCalibrationSnapshot> {
  return json(
    await fetch(apiUrl(`/api/tracker/calibration/${source}`), {
      cache: "no-store",
    })
  )
}

export async function saveTrackerCalibration(
  source: MantisTrackerSource,
  update: TrackerCalibrationUpdate
): Promise<TrackerCalibrationSnapshot> {
  return json(
    await fetch(apiUrl(`/api/tracker/calibration/${source}`), {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(update),
    })
  )
}

export async function removeTrackerCalibration(
  source: MantisTrackerSource,
  side: "left" | "right",
  key: string,
  activeKey: string,
  revision: string
): Promise<TrackerCalibrationSnapshot> {
  const query = new URLSearchParams({ key, active_key: activeKey, revision })
  return json(
    await fetch(apiUrl(`/api/tracker/calibration/${source}/${side}?${query.toString()}`), {
      method: "DELETE",
    })
  )
}

// ---------------------------------------------------------------------------
// The robot's shared settings (serve/settings.py) — persisted on the serve
// host at ~/.almond/settings.json, read by the CLI and SDK too, and folded
// into every op start server-side. On the wire every value is keyed by its
// canonical dotted path ("axol.left.elbow.kp"); on disk the same keys form a
// nested tree (see settings-file.ts).
// ---------------------------------------------------------------------------

export type SettingValue = string | number | boolean | (number | string)[]

/** Optional widget hints for a settings field (slider ranges, pose editor,
 * toggle-number = a switch arming a numeric value where 0 means off). */
export interface SettingsFieldUI {
  widget?: "slider" | "pose" | "toggle-number" | "mount"
  min?: number
  max?: number
  step?: number
  /** toggle-number: value filled in when the switch turns on. */
  onValue?: number
  /** Shown only while another setting holds a value. */
  showWhen?: ShowWhen
}

/** Show a setting only while the setting `key` (its staged value, else its
 * default) equals `equals` or is one of `oneOf` — box mode's settings only
 * with a parcel gripper, say. */
export interface ShowWhen {
  key: string
  equals?: SettingValue
  oneOf?: SettingValue[]
}

export interface SettingsField {
  key: string
  label: string
  type: FieldType
  help: string
  options: string[] | null
  /** Resolved from the op config dataclass defaults (null if unresolvable). */
  default: SettingValue | null
  /** What a null default actually does (e.g. the LeRobot cache dir), for the placeholder. */
  defaultText?: string | null
  ui: SettingsFieldUI
  /** op id -> dotted config keys this setting drives on that op. */
  targets: Record<string, string[]>
}

export interface SettingsCategory {
  key: string
  label: string
  description: string
  settings: SettingsField[]
}

/** One canonical subsystem in the unified Advanced tree (serve/settings.py).
 * Its values apply to every operation that has the subsystem. */
export interface AdvancedSection {
  key: string
  label: string
  nodes: SchemaNode[]
}

export interface SettingsSnapshot {
  /** Every stored value keyed by canonical dotted key (sparse: only set
   * ones) — curated controls and the Advanced tree share this one map; the
   * server translates each key to every op's own config path. */
  values: Record<string, SettingValue>
  /** Stored camera spec, or null when never configured on this host. */
  cameras: CameraSpec | null
  /** The Axol version runs use (hosts that predate it only have classic). */
  robotModel?: AxolModel
  schema: SettingsCategory[]
  advancedSchema: AdvancedSection[]
}

export interface SettingsPatch {
  /** Per-key merge; null resets a key to its default. */
  values?: Record<string, SettingValue | null>
  cameras?: CameraSpec | null
  /** Must accompany `cameras: null` so clearing is distinguishable from omitting. */
  camerasSet?: boolean
}

export async function fetchSettings(): Promise<SettingsSnapshot> {
  return json(await fetch(apiUrl("/api/settings")))
}

export async function saveSettings(patch: SettingsPatch): Promise<SettingsSnapshot> {
  const res: Omit<SettingsSnapshot, "schema" | "advancedSchema"> = await json(
    await fetch(apiUrl("/api/settings"), {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    })
  )
  return { schema: [], advancedSchema: [], ...res }
}

/**
 * Which Axol hardware version the host runs: mobile whenever Jelly is enabled
 * (attached and not switched off in the Robot tab), otherwise the mount picked
 * in the Robot tab (`kinematics.mount`, legacy `classic` until one is). The
 * host derives it and reports it with the settings as `robotModel`.
 */
export type AxolModel = "classic" | "standalone" | "ox_cart" | "owl" | "mobile"

/** The versions to pick from without Jelly (the `kinematics.mount` options). */
export type AxolMount = Exclude<AxolModel, "mobile">

export const AXOL_MOUNTS: readonly AxolMount[] = ["classic", "standalone", "ox_cart", "owl"]

const URDF_FILES: Record<AxolModel, string> = {
  classic: "axol.urdf",
  standalone: "axol_standalone.urdf",
  ox_cart: "axol_ox_cart.urdf",
  owl: "axol_owl.urdf",
  mobile: "axol_jelly.urdf",
}

export function parseAxolModel(value: unknown): AxolModel | null {
  return typeof value === "string" && value in URDF_FILES ? (value as AxolModel) : null
}

/** A saved `kinematics.mount`, legacy (`classic`) when unset or unknown. */
export function parseAxolMount(value: unknown): AxolMount {
  return AXOL_MOUNTS.find((m) => m === value) ?? "classic"
}

/** The gripper model drawn on both arms. The parcel gripper's two versions
 * (`parcel_v1` and `parcel_v2` in the `axol.gripper` setting) look the same. */
export type GripperType = "parallel" | "parcel"

/** The gripper model for an `axol.gripper` value. `parcel` is what hosts
 * that know one parcel gripper call it. */
export function parseGripper(value: unknown): GripperType {
  return value === "parcel" || value === "parcel_v1" || value === "parcel_v2"
    ? "parcel"
    : "parallel"
}

/** Which Jelly the mobile Axol rides on (the `jelly.design` setting): Jelly
 * v1, or the smaller Jelly v2. */
export type JellyDesign = "v1" | "v2"

/** A `jelly.design` value, v1 when unset or unknown. Hosts that predate the
 * names save Jelly v2 as `parcel` (and v1 as `standard`). */
export function parseJellyDesign(value: unknown): JellyDesign {
  return value === "v2" || value === "parcel" ? "v2" : "v1"
}

/** The camera on each parallel gripper (the `axol.wrist_camera` setting):
 * the ZED X One S, or a ZED X Nano on its own mount. */
export type WristCamera = "zed_x_one_s" | "zed_x_nano"

/** An `axol.wrist_camera` value, the ZED X One S when unset or unknown. */
export function parseWristCamera(value: unknown): WristCamera {
  return value === "zed_x_nano" ? "zed_x_nano" : "zed_x_one_s"
}

/**
 * URL of an Axol version's URDF (meshes resolve relative to it via /api/urdf/…).
 * Each Jelly has one per gripper. With the parallel gripper, every version but
 * the classic one has one per wrist camera.
 */
export function urdfUrl(
  model: AxolModel = "classic",
  gripper: GripperType = "parallel",
  jelly: JellyDesign = "v1",
  camera: WristCamera = "zed_x_one_s",
  /** The calibrated model's id, so a changed calibration is fetched again. */
  version = ""
): string {
  let file = URDF_FILES[model]
  const v2 = model === "mobile" && jelly === "v2"
  if (model === "mobile" && gripper === "parcel") {
    file = v2 ? "axol_jelly_v2_parcel.urdf" : "axol_jelly_parcel.urdf"
  } else if (model !== "classic") {
    if (v2) file = "axol_jelly_v2.urdf"
    if (camera === "zed_x_nano") file = file.replace(/\.urdf$/, "_nano.urdf")
  }
  return apiUrl(`/api/urdf/${file}${version ? `?v=${encodeURIComponent(version)}` : ""}`)
}

export function cameraSerials(spec: CameraSpec, mantis?: boolean): Record<CameraSlot, string> {
  const axol = {
    overhead: spec.serials?.overhead ?? "",
    left_arm: spec.serials?.left_arm ?? "",
    right_arm: spec.serials?.right_arm ?? "",
  }
  if (mantis === true) {
    // Wrists fall back to the Axol layout. The Head slot is new to Mantis:
    // older wrist-only layouts must not inherit Axol's overhead camera.
    return {
      overhead: spec.mantis_serials?.overhead ?? "",
      left_arm: spec.mantis_serials?.left_arm ?? axol.left_arm,
      right_arm: spec.mantis_serials?.right_arm ?? axol.right_arm,
    }
  }
  return axol
}

export function cameraCount(spec: CameraSpec, mantis?: boolean): number {
  const values =
    mantis === undefined
      ? [...Object.values(spec.serials), ...Object.values(spec.mantis_serials ?? {})]
      : Object.values(cameraSerials(spec, mantis))
  return new Set(values.map((s) => s?.trim()).filter(Boolean)).size
}

function branchResolutionEnabled(spec: CameraSpec, branch: "stream" | "record"): boolean {
  const value =
    branch === "stream"
      ? (spec.stream_resolution ?? spec.resolution ?? "SVGA")
      : (spec.record_resolution ?? "SVGA")
  return value.trim() !== "" && value.toLowerCase() !== RESOLUTION_OFF
}

function cameraBranchEnabled(
  spec: CameraSpec,
  slot: CameraSlot,
  branch: "stream" | "record"
): boolean {
  if (!branchResolutionEnabled(spec, branch)) return false
  const raw: unknown = spec[branch]?.[slot]
  return raw !== false && raw !== null && raw !== "off" && raw !== ""
}

/** Assigned serials that an operation will actually open. */
export function participatingCameraSerials(
  spec: CameraSpec,
  mantis = false,
  branches: { stream: boolean; record: boolean } = { stream: true, record: true }
): string[] {
  const values = Object.entries(cameraSerials(spec, mantis))
    .filter(
      ([slot]) =>
        (branches.stream && cameraBranchEnabled(spec, slot as CameraSlot, "stream")) ||
        (branches.record && cameraBranchEnabled(spec, slot as CameraSlot, "record"))
    )
    .map(([, serial]) => serial?.trim() ?? "")
    .filter(Boolean)
  return [...new Set(values)]
}

/** Number of distinct assigned cameras included in the dataset branch. */
export function recordingCameraCount(spec: CameraSpec, mantis = false): number {
  return participatingCameraSerials(spec, mantis, { stream: false, record: true }).length
}

/**
 * Configured camera serials that are NOT among the detected ZED devices — i.e.
 * cameras the operator assigned but that aren't physically connected. An empty
 * result means every assigned camera was found.
 */
export function missingCameraSerials(
  spec: CameraSpec,
  detected: CameraDevice[],
  mantis = false,
  branches: { stream: boolean; record: boolean } = { stream: true, record: true }
): string[] {
  const present = new Set(detected.map((d) => String(d.serial)))
  return participatingCameraSerials(spec, mantis, branches).filter((s) => !present.has(s))
}

// ---------------------------------------------------------------------------
// Schema helpers
// ---------------------------------------------------------------------------

export function flattenFields(nodes: SchemaNode[]): SchemaField[] {
  const out: SchemaField[] = []
  for (const node of nodes) {
    if (node.kind === "group") out.push(...flattenFields(node.children))
    else out.push(node)
  }
  return out
}

/**
 * Prune a schema tree, dropping leaf fields whose key is in `exclude` (and any
 * groups left empty as a result). Used to render "everything else" beneath an
 * operation's curated common fields without showing them twice.
 */
export function filterSchema(nodes: SchemaNode[], exclude: Set<string>): SchemaNode[] {
  const out: SchemaNode[] = []
  for (const node of nodes) {
    if (node.kind === "field") {
      if (!exclude.has(node.key)) out.push(node)
    } else {
      const children = filterSchema(node.children, exclude)
      if (children.length > 0) out.push({ ...node, children })
    }
  }
  return out
}

/** Whether a setting gated by `showWhen` is visible: the controlling
 * setting's staged value (else its schema default) is a wanted one. */
export function settingShown(
  showWhen: ShowWhen | undefined,
  values: Record<string, SettingValue>,
  schema: SettingsCategory[]
): boolean {
  if (!showWhen) return true
  // A staged null is a reset to default, the same as nothing staged.
  const staged = values[showWhen.key] as SettingValue | null | undefined
  const value =
    staged != null
      ? staged
      : schema.flatMap((c) => c.settings).find((s) => s.key === showWhen.key)?.default
  if (showWhen.oneOf) return showWhen.oneOf.some((wanted) => wanted === value)
  return value === showWhen.equals
}

/** Drop the Advanced-tree fields whose `showWhen` doesn't hold (and any
 * groups left empty). */
export function visibleAdvancedSections(
  sections: AdvancedSection[],
  values: Record<string, SettingValue>,
  schema: SettingsCategory[]
): AdvancedSection[] {
  const hidden = new Set(
    sections
      .flatMap((s) => flattenFields(s.nodes))
      .filter((f) => !settingShown(f.showWhen, values, schema))
      .map((f) => f.key)
  )
  if (hidden.size === 0) return sections
  return sections
    .map((s) => ({ ...s, nodes: filterSchema(s.nodes, hidden) }))
    .filter((s) => s.nodes.length > 0)
}

export function defaultString(field: SchemaField): string {
  return field.default == null ? "" : String(field.default)
}

/** Has the user changed this field away from its default? */
export function isModified(field: SchemaField, value: FormValue | undefined): boolean {
  if (value === undefined) return false
  if (field.type === "boolean") return Boolean(value) !== Boolean(field.default)
  return String(value) !== defaultString(field)
}

/** Whether a form field gated by `showWhen` is shown: the controlling
 * field's staged value (else its default) is a wanted one. */
export function fieldShown(
  field: SchemaField,
  fields: SchemaField[],
  overrides: Record<string, FormValue>
): boolean {
  const when = field.showWhen
  if (!when) return true
  const staged = overrides[when.key]
  const value = staged != null ? staged : fields.find((f) => f.key === when.key)?.default
  if (when.oneOf) return when.oneOf.some((wanted) => wanted === value)
  return value === when.equals
}

/** The fields a form shows now. A value staged in a field that is hidden
 * again (Custom limits switched back to Standard) must not be sent. */
export function shownFields(
  fields: SchemaField[],
  overrides: Record<string, FormValue>
): SchemaField[] {
  return fields.filter((f) => fieldShown(f, fields, overrides))
}

/** Required fields with no value supplied yet (blocks Start). */
export function missingRequired(
  fields: SchemaField[],
  overrides: Record<string, FormValue>
): string[] {
  return fields
    .filter((f) => f.required)
    .filter((f) => {
      const v = overrides[f.key]
      return v === undefined || String(v).trim() === ""
    })
    .map((f) => f.key)
}

/**
 * The minimal args to send: every required field, plus any field the user
 * changed from its default. Unchanged optional fields are omitted so the
 * command falls back to its own defaults.
 */
export function computeArgs(
  fields: SchemaField[],
  overrides: Record<string, FormValue>
): Record<string, FormValue> {
  const args: Record<string, FormValue> = {}
  for (const field of fields) {
    const has = field.key in overrides
    if (field.required) {
      args[field.key] = has ? overrides[field.key] : ""
    } else if (has && isModified(field, overrides[field.key])) {
      args[field.key] = overrides[field.key]
    }
  }
  return args
}

// ---------------------------------------------------------------------------
// Operations. The connected serve host advertises which ones exist and what
// each one needs (/api/commands), so a host with extra operations registered
// gets panels for them here without a frontend change.
//
// Everything tunable-but-stable (stiffness, rates, codecs, the inference
// server, …) lives in the shared Settings dialog and is folded in server-side;
// the op panels only ask for what changes run to run. Field keys are the dotted
// draccus paths the backend understands (serve/commands.py build_argv).
// ---------------------------------------------------------------------------

export interface OperationMeta {
  id: OperationId
  label: string
  description: string
  /** Per-run config keys surfaced in the panel (required + run identity). */
  fields: string[]
  /** Per-run fields whose values the host suggests (typing stays free-form). */
  suggestedFields: string[]
  /** Suggested fields that take only a suggested value: a select, no free typing. */
  strictFields: string[]
  /** Needs the persistent robot connection (CAN) to run. */
  requiresRobot: boolean
  /** Needs at least one camera serial configured (collect-data / run-policy). */
  requiresCameras: boolean
  /** Can run in sim (no hardware) — only teleop today. */
  simCapable: boolean
  /** Arg that makes a run hardware-free; null when the robot is required. */
  simFlag: string | null
  /** Args that skip the arm-robot gates without being sim (teleop's mantis:
   * real hardware, but the arms and their CAN bus are never touched). */
  robotFreeFlags: string[]
  /** Default-on boolean arg that *off* makes the run arm-free (teleop's `arms`,
   * folded in from the Robot tab's "Axol arms" setting: the headset then drives
   * only Jelly). Null when the op always uses the arms. */
  armsFlag: string | null
  /** Runtime supports the Mantis hardware profile. */
  supportsMantis: boolean
  /** Shows the episode start / save / discard controls while running. */
  episodeControl: boolean
  /** Shows the "point the headset at this machine" hint while running. */
  usesHeadset: boolean
  /** Honors cameras selected for headset streaming, in addition to recording. */
  streamsVideo: boolean
}

/**
 * The operations every serve host has had since before the command registry.
 * Used verbatim when the host's /api/commands predates it, so an up-to-date
 * panel still drives an older robot.
 */
export const OPERATIONS: OperationMeta[] = [
  {
    id: "teleop",
    label: "Teleop",
    description: "Drive Axol from this page, or connect a VR headset.",
    fields: ["sim"],
    suggestedFields: [],
    strictFields: [],
    requiresRobot: true,
    requiresCameras: false,
    simCapable: true,
    simFlag: "sim",
    robotFreeFlags: ["mantis"],
    armsFlag: null,
    supportsMantis: true,
    episodeControl: false,
    usesHeadset: true,
    streamsVideo: true,
  },
  {
    id: "gravity-comp",
    label: "Gravity compensation",
    description: "Hold the arms weightless so you can move them by hand.",
    fields: ["free_joints"],
    suggestedFields: [],
    strictFields: [],
    requiresRobot: true,
    requiresCameras: false,
    simCapable: false,
    simFlag: null,
    robotFreeFlags: [],
    armsFlag: null,
    supportsMantis: false,
    episodeControl: false,
    usesHeadset: false,
    streamsVideo: false,
  },
  {
    id: "collect-data",
    label: "Collect data",
    description:
      "Record episodes with the ZED cameras. Mantis works with Quest or Lighthouse tracking.",
    fields: ["repo_id", "task"],
    suggestedFields: [],
    strictFields: [],
    requiresRobot: true,
    requiresCameras: true,
    simCapable: false,
    simFlag: null,
    robotFreeFlags: ["mantis"],
    armsFlag: null,
    supportsMantis: true,
    // Panel-driven episodes are newer than the registry, so a host old enough
    // to need this table can't serve them — the controls would sit on
    // "Preparing" forever. Its collect-data does run the VR server with the
    // camera tracks, so the feeds are safe to offer.
    episodeControl: false,
    usesHeadset: true,
    streamsVideo: true,
  },
  {
    id: "replay-dataset",
    label: "Replay dataset",
    description: "Replay a recorded episode of a LeRobot dataset on Axol, then return to rest.",
    fields: ["repo_id", "episode", "loop", "interpolate"],
    suggestedFields: [],
    strictFields: [],
    requiresRobot: true,
    requiresCameras: false,
    simCapable: false,
    simFlag: null,
    robotFreeFlags: [],
    armsFlag: null,
    supportsMantis: false,
    episodeControl: false,
    usesHeadset: false,
    streamsVideo: false,
  },
  {
    id: "run-policy",
    label: "Run policy",
    description: "Run a trained policy on Axol, on this computer or on a remote inference server.",
    fields: ["policy_path", "policy_type", "task", "repo_id"],
    suggestedFields: [],
    strictFields: [],
    requiresRobot: true,
    requiresCameras: true,
    simCapable: false,
    simFlag: null,
    robotFreeFlags: [],
    armsFlag: null,
    supportsMantis: false,
    episodeControl: true,
    usesHeadset: false,
    streamsVideo: false,
  },
]

/**
 * The operations the connected host offers, in catalog order.
 *
 * A host that predates the command registry answers /api/commands without the
 * operation fields; there is then nothing to read them from, so fall back to
 * the built-in list above rather than rendering an empty panel.
 */
export function operationsFromCommands(specs: CommandSpec[]): OperationMeta[] {
  const ops = specs.filter((s) => s.isOperation)
  if (ops.length === 0) return OPERATIONS
  return ops.map((s) => ({
    id: s.id,
    label: s.label,
    description: s.description,
    fields: s.perRunFields ?? [],
    suggestedFields: s.suggestedFields ?? [],
    strictFields: s.strictFields ?? [],
    // Every in-process operation drives the arms, except one that leaves the
    // motors' bus alone (Sensors streams only the cameras). A sim run doesn't
    // either, and that's decided per run from simFlag.
    requiresRobot: s.usesCanBus !== false,
    requiresCameras: Boolean(s.requiresCameras),
    simCapable: s.simCapable,
    simFlag: s.simFlag ?? null,
    robotFreeFlags: s.robotFreeFlags ?? [],
    armsFlag: s.armsFlag ?? null,
    supportsMantis: s.supportsMantis ?? Boolean(s.perRunFields?.includes("mantis")),
    episodeControl: Boolean(s.episodeControl),
    usesHeadset: Boolean(s.usesHeadset),
    streamsVideo: Boolean(s.streamsVideo),
  }))
}

/** Whether this run is hardware-free (so it skips the robot / fault gates). */
export function isSimRun(meta: OperationMeta, settings: Record<string, FormValue>): boolean {
  return meta.simFlag != null && Boolean(settings[meta.simFlag])
}

/** The shared setting behind teleop's `arms` flag (Robot tab → "Axol arms"). */
export const ARMS_SETTING = "robot.arms"

/**
 * Whether the run's arms flag is off. An explicit value in `args` wins;
 * otherwise the shared settings snapshot decides, with the flag defaulting
 * to on. For a *live* session pass `sharedValues: null`: its merged args are
 * the whole truth (a default-on flag is simply omitted from them), and the
 * operator flipping the saved switch mid-run must not relabel the run.
 */
export function isArmsOffRun(
  meta: OperationMeta,
  args: Record<string, FormValue>,
  sharedValues: Record<string, unknown> | null | undefined
): boolean {
  if (meta.armsFlag == null) return false
  const runValue = args[meta.armsFlag]
  if (runValue !== undefined && runValue !== null) return runValue === false
  return sharedValues?.[ARMS_SETTING] === false
}

/**
 * Whether this run leaves the arms (and their CAN bus) untouched — sim, a
 * robot-free flag, or (given the shared settings) the arms switched off. Such
 * a run skips the "Connect Axol" and motor-fault gates; an arms-off teleop
 * still drives real Jelly hardware.
 */
export function isRobotFreeRun(
  meta: OperationMeta,
  settings: Record<string, FormValue>,
  sharedValues?: Record<string, unknown> | null
): boolean {
  if (isSimRun(meta, settings)) return true
  if (meta.robotFreeFlags.some((flag) => Boolean(settings[flag]))) return true
  return isArmsOffRun(meta, settings, sharedValues)
}

/** Curated fields for an op, resolved from the introspected command schema. */
export function curatedFields(spec: CommandSpec, meta: OperationMeta): SchemaField[] {
  const byKey = new Map(flattenFields(spec.schema).map((f) => [f.key, f]))
  return meta.fields.map((k) => byKey.get(k)).filter((f): f is SchemaField => f != null)
}

/**
 * The fields an op panel shows (and the only args a start sends): the curated
 * per-run fields plus every required field, required first. Everything else
 * comes from the shared settings, folded in server-side. The device choice is
 * system-wide, so its flag (and, on Mantis, the Axol-only run modes) is never
 * one of them — even against a host that still lists it per run.
 */
export function perRunFields(
  spec: CommandSpec,
  meta: OperationMeta,
  profile: HardwareProfile = "axol"
): SchemaField[] {
  const byKey = new Map(curatedFields(spec, meta).map((f) => [f.key, f]))
  for (const f of flattenFields(spec.schema)) {
    if (f.required && !byKey.has(f.key)) byKey.set(f.key, f)
  }
  return [...byKey.values()]
    .filter((f) => runFieldVisible(f.key, profile))
    .map((f) => (spec.fieldUi?.[f.key] ? { ...f, ui: spec.fieldUi[f.key] } : f))
    .sort((a, b) => Number(b.required) - Number(a.required))
}

/** The `policy_type` value for the custom policy interface. */
export const CUSTOM_POLICY_TYPE = "custom"

const CUSTOM_POLICY_PATH_HELP =
  "Not used for a custom policy. Choose the model on your policy server."

/** Whether these run args select a custom policy server instead of a LeRobot checkpoint. */
export function isCustomPolicyRun(values: Record<string, unknown>): boolean {
  return values.policy_type === CUSTOM_POLICY_TYPE
}

/**
 * Per-run field rules that depend on the chosen policy type. A LeRobot policy
 * needs its checkpoint path; a custom policy endpoint selects its own model,
 * so the path is unused and is not sent. The host marks `policy_path` optional
 * so a custom run can start; this re-marks it required for every other policy
 * type. Ops without a `policy_type` field pass through untouched.
 */
export function applyPolicyTypeRules(fields: SchemaField[], custom: boolean): SchemaField[] {
  if (!fields.some((f) => f.key === "policy_type")) return fields
  return fields.map((f) => {
    if (f.key !== "policy_path") return f
    return custom
      ? { ...f, required: false, help: CUSTOM_POLICY_PATH_HELP }
      : { ...f, required: true }
  })
}

/** The shared setting that picks LeRobot or MCAP episodes. */
export const RECORDING_FORMAT_SETTING = "recording.format"

/** Collect data's per-run fields that only apply to MCAP episodes. */
const MCAP_ONLY_RUN_FIELDS = new Set(["operator", "episode_metadata"])

/**
 * Whether this run records MCAP episodes: the run's own `format` arg, else the
 * saved Recording format setting.
 */
export function isMcapRun(
  args: Record<string, unknown>,
  sharedValues: Record<string, unknown> | null | undefined
): boolean {
  const runValue = args.format
  if (runValue !== undefined && runValue !== null) return runValue === "mcap"
  return sharedValues?.[RECORDING_FORMAT_SETTING] === "mcap"
}

/** Drops the MCAP-only fields from a run that records a LeRobot dataset. */
export function applyRecordingFormatRules(fields: SchemaField[], mcap: boolean): SchemaField[] {
  return mcap ? fields : fields.filter((f) => !MCAP_ONLY_RUN_FIELDS.has(f.key))
}

// ---------------------------------------------------------------------------
// Per-operation settings: localStorage persistence + JSON import/export
// ---------------------------------------------------------------------------

const OP_SETTINGS_PREFIX = "axolOp:"

export function loadOpSettings(op: OperationId): Record<string, FormValue> {
  try {
    const raw = localStorage.getItem(`${OP_SETTINGS_PREFIX}${op}`)
    if (raw) {
      const parsed = JSON.parse(raw) as Record<string, FormValue>
      // The Axol/Mantis choice used to be a per-operation toggle stored here.
      // It is now the system-wide device selection, so a stale flag must not
      // linger as an "edited" per-run value.
      delete parsed[HARDWARE_PROFILE_ARG]
      return parsed
    }
  } catch {
    // ignore malformed storage
  }
  return {}
}

export function saveOpSettings(op: OperationId, settings: Record<string, FormValue>): void {
  try {
    localStorage.setItem(`${OP_SETTINGS_PREFIX}${op}`, JSON.stringify(settings))
  } catch {
    // ignore storage failures (private mode / quota)
  }
}

// ---------------------------------------------------------------------------
// Log streaming
// ---------------------------------------------------------------------------

function wsUrl(id: string): string {
  return `${wsBaseUrl()}/api/sessions/${id}/logs`
}

interface LogMessage {
  type: "log" | "status" | "error"
  line?: string
  message?: string
  session?: SessionInfo
}

/** Streams a session's log lines and live status over a WebSocket. */
export function useSessionLogs(sessionId: string | null): {
  lines: string[]
  status: SessionInfo | null
} {
  const [logState, setLogState] = useState<{
    sessionId: string | null
    lines: string[]
    status: SessionInfo | null
  }>({ sessionId: null, lines: [], status: null })
  const wsRef = useRef<WebSocket | null>(null)

  useEffect(() => {
    if (!sessionId) return

    const ws = new WebSocket(wsUrl(sessionId))
    wsRef.current = ws

    ws.onmessage = (event) => {
      const msg: LogMessage = JSON.parse(event.data)
      setLogState((previous) => {
        const current =
          previous.sessionId === sessionId ? previous : { sessionId, lines: [], status: null }
        if (msg.type === "log" && msg.line !== undefined) {
          const base =
            current.lines.length >= MAX_LINES ? current.lines.slice(-MAX_LINES + 1) : current.lines
          return { ...current, lines: [...base, msg.line] }
        }
        if (msg.type === "status" && msg.session) {
          return { ...current, status: msg.session }
        }
        if (msg.type === "error" && msg.message) {
          return { ...current, lines: [...current.lines, `[error] ${msg.message}`] }
        }
        return current
      })
    }

    return () => {
      ws.onmessage = null
      ws.close()
      wsRef.current = null
    }
  }, [sessionId])

  return logState.sessionId === sessionId
    ? { lines: logState.lines, status: logState.status }
    : { lines: [], status: null }
}
