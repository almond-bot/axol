import {
  BrainCircuit,
  CircleDot,
  Gamepad2,
  Hand,
  History,
  Merge,
  Move3d,
  Play,
  Radar,
  Route,
  type LucideIcon,
} from "lucide-react"
import type { OperationId, OperationMeta } from "@/lib/supervisor"

/**
 * The operations as the app presents them: names, icons, groups, one-line
 * summaries and what each needs. The app owns this, so the Operations screen
 * looks the same before the Host Computer is connected; the host only adds
 * what it knows (which operations it can run, their per-run fields, their
 * status). An operation a newer host adds that isn't listed here still shows,
 * under "More", with the host's own wording.
 */
export interface CatalogEntry {
  id: OperationId
  label: string
  /** One sentence: what the operation does. */
  summary: string
  icon: LucideIcon
  group: OperationGroup
  /** What the operator brings, shown on the tile ("VR headset", "Cameras"). */
  needs: string[]
  /** Runs without the Axol arms connected. */
  robotFree?: boolean
  /** Works with a VR headset, though it doesn't need one. */
  headsetOptional?: boolean
}

export type OperationGroup = "drive" | "record" | "playback" | "more"

export const OPERATION_GROUPS: { key: OperationGroup; label: string }[] = [
  { key: "drive", label: "Drive" },
  { key: "record", label: "Record" },
  { key: "playback", label: "Play back" },
  { key: "more", label: "More" },
]

/** Teleop: one page that drives Axol, with or without a VR headset. */
export const TELEOP_ENTRY: CatalogEntry = {
  id: "teleop",
  label: "Teleop",
  summary: "Drive Axol from this page, or connect a VR headset.",
  icon: Gamepad2,
  group: "drive",
  needs: [],
  headsetOptional: true,
}

/** The old name Teleop answers to: links and saved choices that say `jog`. */
export const JOG_ALIAS = "jog"

// An older host runs Teleop (VR only) and Jog (this page) as two operations.
const LEGACY_TELEOP: CatalogEntry = {
  id: "teleop",
  label: "Teleoperation",
  summary: "Drive Axol from a VR headset.",
  icon: Gamepad2,
  group: "drive",
  needs: ["VR headset"],
}
const LEGACY_JOG: CatalogEntry = {
  id: JOG_ALIAS,
  label: "Jog",
  summary: "Drag a gripper to a pose in 3D, and drive the lift and Jelly.",
  icon: Move3d,
  group: "drive",
  needs: [],
}

export const OPERATION_CATALOG: CatalogEntry[] = [
  TELEOP_ENTRY,
  {
    id: "gravity-comp",
    label: "Gravity compensation",
    summary: "Make the arms weightless so you can move them by hand.",
    icon: Hand,
    group: "drive",
    needs: [],
  },
  {
    id: "waypoints",
    label: "Waypoints",
    summary: "Record poses by hand, then replay them as a path.",
    icon: Route,
    group: "drive",
    needs: [],
  },
  {
    id: "sensors",
    label: "Sensors",
    summary: "See the cameras, the lidar and a live 3D map. Nothing moves.",
    icon: Radar,
    group: "drive",
    needs: [],
    robotFree: true,
  },
  {
    id: "collect-data",
    label: "Collect data",
    summary: "Record teleoperated episodes into a LeRobot dataset.",
    icon: CircleDot,
    group: "record",
    needs: ["VR headset", "Cameras"],
  },
  {
    id: "collect-dagger",
    label: "Collect DAgger data",
    summary: "Run a policy and take over with the controllers to correct it.",
    icon: Merge,
    group: "record",
    needs: ["Trained policy", "VR headset", "Cameras"],
  },
  {
    id: "replay-dataset",
    label: "Replay dataset",
    summary: "Play a recorded episode back on the arms.",
    icon: History,
    group: "playback",
    needs: ["Dataset"],
  },
  {
    id: "run-policy",
    label: "Run policy",
    summary: "Run a trained policy on Axol and record what it does.",
    icon: BrainCircuit,
    group: "playback",
    needs: ["Trained policy", "Cameras"],
  },
]

/** The catalog as an older host (no Teleop page) runs it: Teleoperation and Jog. */
export const LEGACY_CATALOG: CatalogEntry[] = OPERATION_CATALOG.flatMap((e) =>
  e.id === "teleop" ? [LEGACY_TELEOP] : e.id === "waypoints" ? [e, LEGACY_JOG] : [e]
)

const BY_ID = new Map(OPERATION_CATALOG.map((e) => [e.id, e]))
const LEGACY_BY_ID = new Map(LEGACY_CATALOG.map((e) => [e.id, e]))

/** The catalog for a host with (true) or without the Teleop page. */
export function operationCatalog(teleopPage = true): CatalogEntry[] {
  return teleopPage ? OPERATION_CATALOG : LEGACY_CATALOG
}

/** What the host says it can do (`/api/info` `features`), or null for an older host. */
export function hostFeatures(info: unknown): string[] | null {
  const features = (info as { features?: unknown } | null | undefined)?.features
  return Array.isArray(features) ? features.filter((f): f is string => typeof f === "string") : null
}

/**
 * Whether the host runs the one Teleop page. Before a host is connected the
 * app shows the current catalog; a connected host without the `teleop-page`
 * feature keeps Teleoperation and Jog apart.
 */
export function hasTeleopPage(info: unknown, connected: boolean): boolean {
  if (!connected) return true
  return hostFeatures(info)?.includes("teleop-page") ?? false
}

/** Whether the host streams the 3D scene (`scene` feature). */
export function hasScene(info: unknown): boolean {
  return hostFeatures(info)?.includes("scene") ?? false
}

/** The operation to open for an id: Jog's old id opens Teleop where Teleop has the page. */
export function canonicalOperation(id: OperationId, teleopPage: boolean): OperationId {
  return teleopPage && id === JOG_ALIAS ? "teleop" : id
}

/** A host command the launcher leaves out: an old name kept for one release. */
export function isHiddenCommand(spec: unknown): boolean {
  const s = spec as { hidden?: unknown; aliasOf?: unknown; alias_of?: unknown } | null
  return Boolean(
    s && (s.hidden === true || typeof s.aliasOf === "string" || typeof s.alias_of === "string")
  )
}

/** The catalog entry for an operation, or a generic one built from what the
 *  host says about an operation the app doesn't know yet. */
export function catalogEntry(
  id: OperationId,
  hostMeta?: OperationMeta | null,
  teleopPage = true
): CatalogEntry {
  return (
    (teleopPage ? BY_ID : LEGACY_BY_ID).get(id) ?? {
      id,
      label: hostMeta?.label ?? id,
      summary: hostMeta?.description ?? "",
      icon: Play,
      group: "more",
      needs: [],
    }
  )
}

/**
 * An operation the host doesn't report, described well enough to open its
 * screen: before a host is connected, or on a host without it. Start stays
 * off, since there is no host spec to run.
 */
export function catalogMeta(id: OperationId, teleopPage = true): OperationMeta | null {
  const entry = (teleopPage ? BY_ID : LEGACY_BY_ID).get(id)
  if (!entry) return null
  return {
    id,
    label: entry.label,
    description: entry.summary,
    fields: [],
    suggestedFields: [],
    strictFields: [],
    requiresRobot: !entry.robotFree,
    requiresCameras: entry.needs.includes("Cameras"),
    simCapable: false,
    simFlag: null,
    robotFreeFlags: [],
    armsFlag: null,
    supportsMantis: false,
    episodeControl: false,
    usesHeadset: entry.needs.includes("VR headset") || Boolean(entry.headsetOptional),
    streamsVideo: false,
  }
}

/**
 * The operations to show, in catalog order, then any the host adds. Before a
 * host is connected every catalog operation shows. Once connected, the host's
 * list decides for Mantis (which runs only some operations); for Axol, catalog
 * operations the host lacks still show, marked as not on this robot.
 */
export function launcherEntries({
  hostOperations,
  connected,
  mantis,
  teleopPage = true,
}: {
  hostOperations: OperationMeta[]
  connected: boolean
  mantis: boolean
  /** The host runs the one Teleop page (see {@link hasTeleopPage}). */
  teleopPage?: boolean
}): CatalogEntry[] {
  const catalog = operationCatalog(teleopPage)
  const byId = teleopPage ? BY_ID : LEGACY_BY_ID
  const hostIds = new Set(hostOperations.map((o) => o.id))
  const known = catalog.filter((e) => !connected || !mantis || hostIds.has(e.id))
  const extra = hostOperations
    .filter((o) => !byId.has(o.id) && !(teleopPage && o.id === JOG_ALIAS))
    .map((o) => catalogEntry(o.id, o, teleopPage))
  return [...known, ...extra]
}

export type OperationStatusTone = "running" | "ready" | "attention" | "off"

export interface OperationStatus {
  tone: OperationStatusTone
  label: string
}

/**
 * The one-line status on an operation's tile. It covers what the app can
 * tell without opening the operation; the operation's screen lists every
 * check before Start.
 */
export function operationStatus({
  entry,
  hostMeta,
  available,
  connected,
  running,
  otherRunning,
  needsMount,
  hasCameras,
  robotProblem = null,
}: {
  entry: CatalogEntry
  /** The host's description of this operation, or null if it has none. */
  hostMeta: OperationMeta | null
  /** Whether the host can run it (its software and hardware are present). */
  available: boolean
  connected: boolean
  running: boolean
  otherRunning: boolean
  needsMount: boolean
  hasCameras: boolean
  /** What keeps its next run from using the robot, in a few words
   *  (robotReadiness's `short`), or null. */
  robotProblem?: string | null
}): OperationStatus {
  if (running) return { tone: "running", label: "Running" }
  if (!connected) return { tone: "off", label: "Connect to start" }
  if (!hostMeta) return { tone: "off", label: "Not on this robot" }
  if (!available) return { tone: "off", label: "Not available" }
  if (otherRunning) return { tone: "off", label: "Another operation is running" }
  if (needsMount && hostMeta.requiresRobot) return { tone: "attention", label: "Choose a mount" }
  if (robotProblem) return { tone: "attention", label: robotProblem }
  if (hostMeta.requiresCameras && !hasCameras) {
    return { tone: "attention", label: "Assign cameras" }
  }
  return { tone: "ready", label: entry.needs.length ? entry.needs.join(" · ") : "Ready" }
}

const RECENT_KEY = "axolRecentOperations"

/** Operations this browser opened most recently, newest first. */
export function recentOperations(): OperationId[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(RECENT_KEY) ?? "[]")
    return Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === "string") : []
  } catch {
    return []
  }
}

export function rememberOperation(id: OperationId) {
  try {
    const next = [id, ...recentOperations().filter((o) => o !== id)].slice(0, 6)
    localStorage.setItem(RECENT_KEY, JSON.stringify(next))
  } catch {
    // Private mode or blocked storage: quick start falls back to defaults.
  }
}

/** The operations quick start offers: recent ones first, then the usual ones. */
export function quickStartOperations(
  entries: CatalogEntry[],
  recent: OperationId[],
  count = 3
): CatalogEntry[] {
  const order = [...recent, "teleop", "collect-data", "run-policy", "gravity-comp"]
  const picked: CatalogEntry[] = []
  for (const id of order) {
    const entry = entries.find((e) => e.id === id)
    if (entry && !picked.includes(entry)) picked.push(entry)
    if (picked.length === count) break
  }
  return picked
}
