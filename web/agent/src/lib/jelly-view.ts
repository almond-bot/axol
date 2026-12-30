import {
  liftFaultLabel,
  type BatteryFind,
  type BatteryPackReading,
  type BatteryPacksStatus,
  wheelFaults,
  type CanDevicePresence,
  type JellyBattery,
  type JellyDevice,
  type JellyLiftStatus,
  type JellyStatus,
  type RobotState,
  type WheelMotorHealth,
} from "./supervisor"

/** Status-dot colour, shared by the connection tiles and the Jelly panels. */
export type StatusDot = "ok" | "busy" | "warn" | "err" | "idle"

export const STATUS_DOT_CLASS: Record<StatusDot, string> = {
  ok: "bg-emerald-400",
  busy: "bg-sky-400",
  warn: "bg-amber-400",
  err: "bg-red-400",
  idle: "bg-white/30",
}

export function wheelName(m: WheelMotorHealth): string {
  return m.name.replace(/_/g, " ")
}

/** The lift's one-line state: height and homed state, or why it is silent. */
export function liftSummaryText(status: JellyLiftStatus): string {
  const board = status.status
  if (status.reachable == null) return "unknown while in use"
  if (status.reachable === false) return "board not answering"
  if (board == null) return "waiting for status…"
  return [
    board.homing
      ? "homing…"
      : board.homed
        ? board.heightPercent != null
          ? `${Math.round(board.heightPercent)}% height`
          : "homed"
        : "not homed",
    board.moving ? "moving" : null,
    board.atLower ? "at lower stop" : board.atUpper ? "at upper stop" : null,
  ]
    .filter(Boolean)
    .join(" · ")
}

/** Below these the battery shows amber, then red (LiFePO4 falls off a cliff under ~10%). */
export const BATTERY_LOW_PERCENT = 25
export const BATTERY_CRITICAL_PERCENT = 10

/**
 * The battery reading worth showing: only while the lift link is up or lent
 * to a task (a stale reading is still labelled with its age), never from a
 * link the operator disconnected.
 */
export function jellyBattery(jelly: JellyStatus | null | undefined): JellyBattery | null {
  const lift = jelly?.lift
  if (!lift || (lift.state !== "connected" && lift.state !== "busy")) return null
  return lift.battery ?? null
}

export type BatteryLevel = "charging" | "ok" | "low" | "critical"

export function batteryLevel(battery: JellyBattery): BatteryLevel {
  if (battery.charging) return "charging"
  if (battery.percent <= BATTERY_CRITICAL_PERCENT) return "critical"
  if (battery.percent <= BATTERY_LOW_PERCENT) return "low"
  return "ok"
}

/** "12 s", "4 min", "2 h 5 min" */
export function formatAge(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)} s`
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `${minutes} min`
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return m ? `${h} h ${m} min` : `${h} h`
}

/**
 * Jelly's battery from its paired packs' BMS, or null when no pack is paired
 * or none has been read yet (the panel then falls back to the voltage
 * estimate). A pack that stopped answering dims the reading.
 */
export function packsBattery(status: BatteryPacksStatus | null | undefined): JellyBattery | null {
  if (!status?.paired || !status.combined) return null
  const c = status.combined
  const ages = status.packs.map((p) => p.ageSeconds ?? 0)
  return {
    source: "bms",
    voltage: c.voltage,
    percent: c.soc,
    charging: c.charging,
    underLoad: false,
    ageSeconds: ages.length ? Math.max(...ages) : 0,
    live: status.allLive,
    current: c.current,
    hoursLeft: c.hoursLeft,
    protections: c.protections,
    packsMissing: status.packs.filter((p) => !p.live).length,
  }
}

/** "over_discharge" -> "over discharge" */
export function protectionLabel(name: string): string {
  return name.replace(/_/g, " ")
}

/** "2.3 A" */
function amps(value: number): string {
  return `${Math.abs(value).toFixed(1)} A`
}

/** Short headline: "62%", "Charging", "~40%" for a reading taken under load. */
export function batteryText(battery: JellyBattery): string {
  if (battery.source === "bms") return `${Math.round(battery.percent)}%`
  if (battery.charging) return "Charging"
  const pct = `${Math.round(battery.percent)}%`
  return battery.underLoad ? `~${pct}` : pct
}

/** Hover detail: the voltage behind the number and how far to trust it. */
export function batteryTooltip(battery: JellyBattery): string {
  if (battery.source === "bms") return packsTooltip(battery)
  const lines = [
    battery.charging
      ? `Battery charging · ${battery.voltage.toFixed(2)} V`
      : `Battery ${Math.round(battery.percent)}% · ${battery.voltage.toFixed(2)} V`,
  ]
  if (!battery.live) lines.push(`Last reading ${formatAge(battery.ageSeconds)} ago`)
  if (battery.underLoad)
    lines.push("Measured while the lift or wheels were moving, so it reads low")
  lines.push("Estimated from the 24 V battery voltage")
  return lines.join("\n")
}

function packsTooltip(battery: JellyBattery): string {
  const pct = Math.round(battery.percent)
  const lines = [
    battery.charging
      ? `Battery charging · ${pct}%`
      : `Battery ${pct}% · ${battery.voltage.toFixed(2)} V`,
  ]
  const current = battery.current ?? 0
  if (current > 0.05) lines.push(`Charging at ${amps(current)}`)
  else if (current < -0.05) lines.push(`Drawing ${amps(current)}`)
  if (battery.hoursLeft != null)
    lines.push(`About ${formatHours(battery.hoursLeft)} left at the recent average draw`)
  for (const p of battery.protections ?? []) lines.push(`Pack protection: ${protectionLabel(p)}`)
  if (battery.packsMissing) {
    lines.push(
      battery.packsMissing === 1
        ? "1 pack is not answering"
        : `${battery.packsMissing} packs are not answering`
    )
  }
  if (!battery.live) lines.push(`Last reading ${formatAge(battery.ageSeconds)} ago`)
  lines.push("From the battery packs")
  return lines.join("\n")
}

/** "40 min", "3.5 h", "17 h" */
export function formatHours(hours: number): string {
  if (hours < 1) return `${Math.max(1, Math.round(hours * 60))} min`
  if (hours < 10) return `${hours.toFixed(1)} h`
  return `${Math.round(hours)} h`
}

export interface JellyDeviceView {
  state: RobotState
  dot: StatusDot
  label: string
  /** A fault worth a red dot while connected, else null. */
  fault: string | null
}

/**
 * One Jelly device's tile state: the link state when the host reports one,
 * else what the CAN inventory says about its interface. `supported` is false
 * on a host too old to expose the Jelly links at all.
 */
export function jellyDeviceView(
  device: JellyDevice,
  jelly: JellyStatus | null | undefined,
  presence: CanDevicePresence | null | undefined,
  supported: boolean
): JellyDeviceView {
  const status = jelly?.[device]
  const state: RobotState = status?.state ?? "disconnected"
  const detected = presence?.present ?? false
  let fault: string | null = null
  if (device === "wheels") {
    const faults = wheelFaults(jelly?.wheels)
    if (faults.length > 0) {
      const first = faults[0]
      const problem = first.reachable
        ? (first.status ?? "error").replace(/_/g, " ").toLowerCase()
        : "unreachable"
      const more = faults.length > 1 ? ` +${faults.length - 1}` : ""
      fault = `${wheelName(first)} ${problem}${more}`
    }
  } else {
    fault = liftFaultLabel(jelly?.lift)
  }
  if (!supported) {
    return { state, dot: "idle", label: "Not available on this host", fault: null }
  }
  const dot: StatusDot =
    state === "connected"
      ? fault
        ? "err"
        : "ok"
      : state === "busy"
        ? "busy"
        : state === "connecting"
          ? "warn"
          : state === "error"
            ? "err"
            : detected
              ? "warn"
              : "idle"
  const label =
    state === "connected"
      ? (fault ?? "Connected")
      : state === "busy"
        ? "Used by a running test or operation"
        : state === "connecting"
          ? "Connecting…"
          : state === "error"
            ? status?.error || "Error"
            : detected
              ? "Detected"
              : presence
                ? "Not detected"
                : "Disconnected"
  return { state, dot, label, fault }
}

/** A pack by the code on its label (C01952), else its full name or MAC address. */
export function packLabel(pack: {
  address: string
  name?: string | null
  unit?: string | null
}): string {
  if (pack.unit) return `Pack ${pack.unit}`
  return pack.name ?? pack.address
}

/** One pack's reading on a line: charge, volts, amps, temperature, wear. */
export function batteryPackSummary(s: BatteryPackReading): string {
  const current =
    Math.abs(s.current) < 0.05 ? "0 A" : `${s.current > 0 ? "+" : "−"}${amps(s.current)}`
  return [
    `${s.remainingAh.toFixed(1)} of ${s.fullCapacityAh.toFixed(1)} Ah`,
    `${s.voltage.toFixed(2)} V`,
    current,
    `${s.cellTemperature} °C`,
    `${s.cycles} cycles`,
    `health ${s.soh}%`,
  ].join(" · ")
}

/** The find-packs test is under way. */
export function findRunning(find: BatteryFind): boolean {
  return find.state === "scanning" || find.state === "connecting" || find.state === "measuring"
}

/** The packs' status dot: grey unpaired, red on a protection, amber when one is silent. */
export function packsDot(status: BatteryPacksStatus): StatusDot {
  if (!status.paired) return "idle"
  if (status.combined?.protections.length) return "err"
  return status.allLive ? "ok" : "warn"
}

/** The packs' one-line status, on the Jelly card and in Diagnostics. */
export function packsRowText(status: BatteryPacksStatus): string {
  if (findRunning(status.find)) return "Finding packs…"
  if (!status.available && status.unavailableReason) return status.unavailableReason
  if (!status.paired) return "Not paired"
  const count = status.packs.length
  const live = status.packs.filter((p) => p.live).length
  const noun = count === 1 ? "1 pack" : `${count} packs`
  if (live === 0)
    return status.packs.some((p) => p.connecting)
      ? `${noun} · connecting…`
      : `${noun} · not answering`
  const c = status.combined
  const parts = [noun]
  if (c) {
    parts.push(`${Math.round(c.soc)}%`)
    if (c.current < -0.05) parts.push(`${amps(c.current)} draw`)
    else if (c.current > 0.05) parts.push(`charging ${amps(c.current)}`)
  }
  if (live < count) parts.push(`${count - live} not answering`)
  return parts.join(" · ")
}

export interface RuntimeView {
  dot: StatusDot
  text: string
  /** Hover detail: what the estimate is based on. */
  title?: string
}

/**
 * The run time left on the packs, for the Jelly card. Null when no pack is
 * paired or none has been read, since the packs' row already says why.
 */
export function runtimeView(status: BatteryPacksStatus | null | undefined): RuntimeView | null {
  const c = status?.paired ? status.combined : null
  if (!status || !c) return null
  if (c.charging) return { dot: "busy", text: "Charging" }
  if (!status.allLive) return { dot: "idle", text: "Waiting for every pack to answer" }
  if (c.hoursLeft == null) return { dot: "idle", text: "Measuring the power draw…" }
  const level =
    c.soc <= BATTERY_CRITICAL_PERCENT ? "err" : c.soc <= BATTERY_LOW_PERCENT ? "warn" : "ok"
  const draw = c.averageDraw
  const minutes = c.averageSeconds != null ? formatAge(c.averageSeconds) : null
  return {
    dot: level,
    text:
      draw != null
        ? `About ${formatHours(c.hoursLeft)} left · ${draw.toFixed(1)} A average`
        : `About ${formatHours(c.hoursLeft)} left`,
    title: minutes ? `Based on the average power draw over the last ${minutes}.` : undefined,
  }
}

/** What the find-packs test is doing now. */
export function findStepText(find: BatteryFind): string {
  if (find.state === "scanning") return "Looking for packs nearby…"
  if (find.state === "connecting") return "Connecting to each pack…"
  if (find.state === "measuring") {
    const left = Math.max(0, Math.round((find.seconds ?? 40) * (1 - (find.progress ?? 0))))
    return `Switching the load on and off… about ${left} s left`
  }
  return ""
}
