import type { AxolSettingDef, AxolSettingValue } from "@/lib/axol-link"

/** The order the control panel shows the setting groups in; any other group
 * the server names follows them. */
export const GROUP_ORDER = ["Arms", "Haptics", "Box mode"]

export type SettingGroup = { name: string; defs: AxolSettingDef[] }

/** Settings for driving with a headset's controllers. */
const CONTROLLER_GROUPS = new Set(["Haptics", "Box mode"])
const CONTROLLER_KEYS = new Set(["reengage", "hold_to_engage", "position_multiplier"])

/** Whether a setting changes how the Teleop page drives the robot. */
export function drivesFromPage(def: AxolSettingDef): boolean {
  return !CONTROLLER_KEYS.has(def.key) && !CONTROLLER_GROUPS.has(def.group ?? "")
}

/**
 * The announced settings filed by group, in `GROUP_ORDER`, each keeping the
 * server's order. A setting whose `requires` toggle is off is left out, and
 * a group left empty is dropped.
 */
export function groupSettings(
  schema: AxolSettingDef[],
  values: Record<string, AxolSettingValue | undefined>
): SettingGroup[] {
  const byName = new Map<string, AxolSettingDef[]>()
  for (const def of schema) {
    if (def.requires && values[def.requires] !== true) continue
    const name = def.group || "Arms"
    const list = byName.get(name)
    if (list) list.push(def)
    else byName.set(name, [def])
  }
  const rank = (name: string) => {
    const i = GROUP_ORDER.indexOf(name)
    return i === -1 ? GROUP_ORDER.length : i
  }
  return [...byName.entries()]
    .map(([name, defs]) => ({ name, defs }))
    .sort((a, b) => rank(a.name) - rank(b.name))
}

const OPEN_KEY = "axolSessionSettingsOpen"
const TAB_KEY = "axolSessionSettingsTab"

/** Whether the viewer left the card open last time (closed by default). */
export function loadOpen(): boolean {
  try {
    return localStorage.getItem(OPEN_KEY) === "1"
  } catch {
    return false
  }
}

export function saveOpen(open: boolean): void {
  try {
    localStorage.setItem(OPEN_KEY, open ? "1" : "0")
  } catch {
    // Storage blocked: the card just opens closed next time.
  }
}

/** The group tab the viewer picked last, if any. */
export function loadTab(): string | null {
  try {
    return localStorage.getItem(TAB_KEY)
  } catch {
    return null
  }
}

export function saveTab(name: string): void {
  try {
    localStorage.setItem(TAB_KEY, name)
  } catch {
    // Storage blocked: the first group shows next time.
  }
}
