/**
 * What Teleop's **Settings** popover holds, one tab at a time:
 *
 * - **Session**: the live settings of the running Teleop (box mode, grip
 *   force, reach), which apply as they change.
 * - **Robot**: the few saved settings a robot needs (its mount, gripper,
 *   wrist camera, arm stiffness, IK solver, Jelly). They apply when Teleop
 *   next starts, so a change offers **Restart Teleop**.
 * - **Cameras**: which camera sits where.
 * - **System**: the software version, its channel and its update, and the
 *   robot computer's power.
 */
import { useEffect, useRef, useState, type ReactNode } from "react"
import { Download, Loader2, Power, RefreshCw, RotateCw, ShieldAlert } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectOption } from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { Switch } from "@/components/ui/switch"
import { SoftwareChannel } from "@/components/teleop/software-channel"
import { ROSTER } from "@/lib/axol-roster"
import { CAMERA_SLOT_KEYS } from "@/lib/camera-spec"
import {
  availableText,
  installedChannel,
  installedTarget,
  installingText,
  releaseTag,
  safetyNotice,
} from "@/lib/update-view"
import { versionMismatch } from "@/lib/version"
import {
  cameraSerials,
  detectCameras,
  type AxolModel,
  type CameraDevice,
  type CameraSlot,
  type CameraSpec,
  type ServerInfo,
  type SettingsField,
  type SettingsPatch,
  type SettingsSnapshot,
  type SettingValue,
  type UpdateStatus,
  type UpdateTarget,
} from "@/lib/supervisor"
import { cn } from "@/lib/utils"

type Tab = "session" | "robot" | "cameras" | "calibration" | "system"
const TAB_KEY = "axolTeleopSettingsTab"
const TAB_LABEL: Record<Tab, string> = {
  session: "Session",
  robot: "Robot",
  cameras: "Cameras",
  calibration: "Calibration",
  system: "System",
}

function loadTab(): Tab {
  try {
    const saved = localStorage.getItem(TAB_KEY)
    return saved && saved in TAB_LABEL ? (saved as Tab) : "session"
  } catch {
    return "session"
  }
}

/** The saved settings the page offers, in order. */
export const ROBOT_SETTING_KEYS = [
  "kinematics.mount",
  "jelly.design",
  "jelly.wheels",
  "jelly.lift",
  "axol.gripper",
  "axol.wrist_camera",
  "axol.left_stiffness",
  "axol.right_stiffness",
  "teleop.park_to_zero",
  "kinematics.backend",
  "kinematics.use_calibration",
] as const

/** The settings of {@link ROBOT_SETTING_KEYS} this robot has: the mount
 * without Jelly, Jelly's own on Axol on Jelly. */
export function robotSettingFields(
  snapshot: SettingsSnapshot | null,
  model: AxolModel | null
): SettingsField[] {
  if (!snapshot) return []
  const byKey = new Map(snapshot.schema.flatMap((c) => c.settings).map((f) => [f.key, f]))
  return ROBOT_SETTING_KEYS.filter((key) =>
    key === "kinematics.mount"
      ? model !== "mobile"
      : key.startsWith("jelly.")
        ? model === "mobile"
        : true
  ).flatMap((key) => byKey.get(key) ?? [])
}

const OPTION_LABEL: Record<string, string> = {
  classic: ROSTER.classic.name,
  standalone: ROSTER.standalone.name,
  ox_cart: ROSTER.ox_cart.name,
  owl: ROSTER.owl.name,
  zed_x_one_s: "ZED X One S",
  zed_x_nano: "ZED X Nano",
  parallel: "Parallel",
  parcel_v1: "Parcel v1",
  parcel_v2: "Parcel v2",
  v1: "Jelly v1",
  v2: "Jelly v2",
  jax: "JAX",
  mink: "Mink",
}

/** A select option as the page shows it. */
export function optionLabel(value: string): string {
  if (OPTION_LABEL[value]) return OPTION_LABEL[value]
  const text = value.replace(/_/g, " ")
  return text.charAt(0).toUpperCase() + text.slice(1)
}

const CAMERA_LABEL: Record<CameraSlot, string> = {
  overhead: "Head camera",
  left_arm: "Left wrist camera",
  right_arm: "Right wrist camera",
}

const ROW = "flex items-center justify-between gap-3 text-white/60"

/** One saved setting: a switch, a menu, a slider or a number. */
function SettingRow({
  field,
  value,
  disabled,
  onChange,
}: {
  field: SettingsField
  value: SettingValue | null
  disabled: boolean
  onChange: (value: SettingValue) => void
}) {
  // A slider or number being edited shows its own value until it is saved.
  const [draft, setDraft] = useState<{ from: SettingValue | null; value: string } | null>(null)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current)
    },
    []
  )
  const shown = draft && draft.from === value ? draft.value : null

  if (field.type === "boolean") {
    return (
      <label className={ROW} title={field.help}>
        {field.label}
        <Switch
          aria-label={field.label}
          checked={value === true || value === "true"}
          disabled={disabled}
          onChange={onChange}
        />
      </label>
    )
  }
  if (field.type === "select" && field.options) {
    return (
      <label className={ROW} title={field.help}>
        {field.label}
        <Select
          aria-label={field.label}
          className="h-8 w-44"
          value={value == null ? "" : String(value)}
          disabled={disabled}
          onChange={(event) => onChange(event.target.value)}
        >
          {value == null && <SelectOption value="" label="Choose…" />}
          {field.options.map((option) => (
            <SelectOption key={option} value={option} label={optionLabel(option)} />
          ))}
        </Select>
      </label>
    )
  }
  if (field.type === "number" && field.ui.widget === "slider") {
    const number = Number(shown ?? value ?? field.default ?? 0)
    return (
      <label className="flex flex-col gap-1 text-white/60" title={field.help}>
        {field.label}
        <Slider
          aria-label={field.label}
          value={number}
          min={field.ui.min ?? 0}
          max={field.ui.max ?? 1}
          step={field.ui.step ?? 0.05}
          disabled={disabled}
          format={(v) => v.toFixed(2)}
          onChange={(v) => {
            setDraft({ from: value, value: String(v) })
            // Save once the slider settles.
            if (timer.current) clearTimeout(timer.current)
            timer.current = setTimeout(() => onChange(v), 400)
          }}
        />
      </label>
    )
  }
  if (field.type === "number") {
    const commit = () => {
      if (shown == null) return
      const number = Number(shown)
      setDraft(null)
      if (shown.trim() !== "" && Number.isFinite(number) && number !== value) onChange(number)
    }
    return (
      <label className={ROW} title={field.help}>
        {field.label}
        <Input
          aria-label={field.label}
          type="number"
          className="h-8 w-28"
          value={shown ?? String(value ?? field.default ?? "")}
          disabled={disabled}
          onChange={(event) => setDraft({ from: value, value: event.target.value })}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === "Enter") commit()
          }}
        />
      </label>
    )
  }
  return null
}

/** The cameras, one menu per place on the robot. */
function CamerasTab({
  spec,
  running,
  disabled,
  onSave,
}: {
  spec: CameraSpec | null
  /** Teleop holds the cameras while it runs, so they can't be listed. */
  running: boolean
  disabled: boolean
  onSave: (patch: SettingsPatch) => void
}) {
  const [found, setFound] = useState<{ devices: CameraDevice[]; error: string | null } | null>(null)
  const [looking, setLooking] = useState(false)
  const look = () => {
    if (running) return
    setLooking(true)
    detectCameras()
      .then((result) => setFound({ devices: result.devices, error: result.error }))
      .catch((reason: unknown) => setFound({ devices: [], error: String(reason) }))
      .finally(() => setLooking(false))
  }
  // Look when the tab opens, and again once Teleop lets go of the cameras.
  useEffect(look, [running])

  const serials = cameraSerials(spec ?? { serials: { overhead: "", left_arm: "", right_arm: "" } })
  const assign = (slot: CameraSlot, serial: string) =>
    onSave({
      cameras: {
        ...(spec ?? {}),
        serials: { ...serials, [slot]: serial },
      },
    })
  const devices = running ? [] : (found?.devices ?? [])
  return (
    <div className="flex flex-col gap-3">
      {CAMERA_SLOT_KEYS.map((slot) => {
        const current = serials[slot].trim()
        const known = devices.some((d) => String(d.serial) === current)
        return (
          <label key={slot} className={ROW}>
            {CAMERA_LABEL[slot]}
            <Select
              aria-label={CAMERA_LABEL[slot]}
              className="h-8 w-48"
              value={current}
              disabled={disabled}
              onChange={(event) => assign(slot, event.target.value)}
            >
              <SelectOption value="" label="None" />
              {current && !known && (
                <SelectOption
                  value={current}
                  label={running || !found || found.error ? current : `${current} (not found)`}
                />
              )}
              {devices.map((d) => (
                <SelectOption
                  key={d.serial}
                  value={String(d.serial)}
                  label={`${d.serial} · ${d.model}`}
                />
              ))}
            </Select>
          </label>
        )
      })}
      <div className="flex items-center gap-2 text-white/45">
        <span className="min-w-0 flex-1">
          {running
            ? "Teleop is using the cameras. Stop Teleop in the status menu to choose a different camera."
            : looking || !found
              ? "Looking for cameras…"
              : found.error
                ? "Couldn't look for cameras. Check their cables, then look again."
                : `${devices.length} ${devices.length === 1 ? "camera" : "cameras"} found.`}
        </span>
        {!running && (
          <Button variant="outline" size="sm" disabled={looking} onClick={look}>
            {looking ? <Loader2 className="animate-spin" /> : <RefreshCw />} Look again
          </Button>
        )}
      </div>
    </div>
  )
}

/** A button that asks once more before it acts. */
function ConfirmButton({
  label,
  confirmLabel,
  icon,
  disabled,
  onConfirm,
}: {
  label: string
  confirmLabel: string
  icon: ReactNode
  disabled: boolean
  onConfirm: () => void
}) {
  const [armed, setArmed] = useState(false)
  useEffect(() => {
    if (!armed) return
    const timer = setTimeout(() => setArmed(false), 4000)
    return () => clearTimeout(timer)
  }, [armed])
  return (
    <Button
      variant={armed ? "destructive" : "outline"}
      size="sm"
      className="flex-1"
      disabled={disabled}
      onClick={() => {
        if (!armed) return setArmed(true)
        setArmed(false)
        onConfirm()
      }}
    >
      {icon} {armed ? confirmLabel : label}
    </Button>
  )
}

/**
 * The System tab's update line: what is available or installing, and the
 * **Update** button. Red, with each fix and what to do until then, when the
 * installed version lacks a safety fix. A main or branch install that is
 * current with its branch but lacks a released fix gets **Switch to release**
 * instead, since only the release is known to carry it.
 */
function UpdateNotice({
  update,
  updating,
  busy,
  onUpdate,
  onSwitchToRelease,
}: {
  update: UpdateStatus
  updating: boolean
  busy: boolean
  onUpdate: () => void
  onSwitchToRelease: () => void
}) {
  // Nothing newer on the installed channel, but a released safety fix is
  // missing: offer the release instead.
  const safetyOnly = !updating && !update.updateAvailable
  // On the release already, or unable to update itself: no button to offer.
  const offerRelease = safetyOnly && update.enabled && installedTarget(update).channel !== "release"
  // While a switch or a bundle installs, the notice follows what is being
  // installed, not the installed channel.
  const to: UpdateTarget =
    updating && update.target
      ? { channel: update.target, branch: update.targetBranch ?? null }
      : safetyOnly
        ? { channel: "release" }
        : installedTarget(update)
  const fileVersion = updating && update.source === "bundle" ? (update.targetVersion ?? null) : null
  const safety = safetyNotice(update, to, fileVersion)
  const text = updating
    ? installingText(update)
    : offerRelease
      ? `${releaseTag(update.remoteVersion)} is the latest release. Switching stops Teleop and restarts the robot computer's software.`
      : safetyOnly
        ? `${releaseTag(update.remoteVersion)} is the latest release. This robot computer can't install updates itself. Run the install command on it.`
        : `${availableText(update)} Updating stops Teleop and restarts the robot computer's software.`
  return (
    <div
      role={safety ? "alert" : undefined}
      className={cn(
        "flex flex-col gap-2 rounded-lg border px-3 py-2",
        safety
          ? "border-red-400/30 bg-red-400/[0.07] text-red-200"
          : "border-amber-400/25 bg-amber-400/[0.06] text-amber-200"
      )}
    >
      <div className="flex items-center gap-2">
        <span className="min-w-0 flex-1">{text}</span>
        {!updating && (!safetyOnly || offerRelease) && (
          <Button
            variant="outline"
            size="sm"
            disabled={busy}
            onClick={safetyOnly ? onSwitchToRelease : onUpdate}
          >
            {busy ? <Loader2 className="animate-spin" /> : <Download />}{" "}
            {safetyOnly ? "Switch to release" : "Update"}
          </Button>
        )}
      </div>
      {safety && (
        <div className="flex flex-col gap-1">
          <span className="flex items-center gap-1.5 font-medium">
            <ShieldAlert className="size-3.5 shrink-0" aria-hidden />
            {safety.heading}
          </span>
          <ul className="list-disc pl-5 text-red-200/85">
            {safety.lines.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

export function TeleopSettings({
  session,
  snapshot,
  running,
  needsRestart,
  busy,
  info,
  update,
  calibration = null,
  onSave,
  onRestart,
  onUpdate,
  onSwitchChannel,
  onPower,
}: {
  /** The running Teleop's live settings, or null while none are offered. */
  session: ReactNode | null
  snapshot: SettingsSnapshot | null
  /** Teleop is running. */
  running: boolean
  /** A saved setting changed since Teleop started. */
  needsRestart: boolean
  /** The page is saving, restarting or powering down. */
  busy: boolean
  info: ServerInfo | null
  update: UpdateStatus | null
  /** The Calibration tab's list, where the page offers calibration. */
  calibration?: ReactNode | null
  onSave: (patch: SettingsPatch) => void
  onRestart: () => void
  onUpdate: () => void
  /** Move the software to another channel or branch. */
  onSwitchChannel: (target: UpdateTarget) => void
  onPower: (action: "restart" | "shutdown") => void
}) {
  const [tab, setTab] = useState<Tab>(loadTab)
  const tabs: Tab[] = [
    ...(session ? (["session"] as const) : []),
    "robot",
    "cameras",
    ...(calibration ? (["calibration"] as const) : []),
    "system",
  ]
  const shown = tabs.includes(tab) ? tab : tabs[0]
  const choose = (next: Tab) => {
    setTab(next)
    try {
      localStorage.setItem(TAB_KEY, next)
    } catch {
      // A remembered tab is a convenience.
    }
  }
  const fields = robotSettingFields(snapshot, snapshot?.robotModel ?? null)
  const updating = update?.state === "updating"
  // Only a robot computer that can update itself follows a channel.
  const channel = update?.enabled && update.channel ? update : null
  const mismatch = versionMismatch(info)
  return (
    <>
      <div role="tablist" aria-label="Settings" className="flex rounded-lg bg-white/[0.04] p-0.5">
        {tabs.map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            aria-selected={shown === t}
            onClick={() => choose(t)}
            className={cn(
              "flex-1 rounded-md px-1.5 py-1.5 text-xs transition-colors",
              shown === t
                ? "bg-[#eff483]/10 text-[#eff483]"
                : "text-white/55 hover:bg-white/[0.05] hover:text-white/85"
            )}
          >
            {TAB_LABEL[t]}
          </button>
        ))}
      </div>

      {needsRestart && running && shown !== "session" && (
        <div
          role="status"
          className="flex items-center gap-2 rounded-lg border border-amber-400/25 bg-amber-400/[0.06] px-3 py-2 text-amber-200"
        >
          <span className="min-w-0 flex-1">Restart Teleop to use the new settings.</span>
          <Button variant="outline" size="sm" disabled={busy} onClick={onRestart}>
            {busy ? <Loader2 className="animate-spin" /> : <RotateCw />} Restart Teleop
          </Button>
        </div>
      )}

      {shown === "session" && (
        <div role="tabpanel" aria-label="Session" className="flex flex-col gap-3">
          {session}
        </div>
      )}

      {shown === "robot" && (
        <div role="tabpanel" aria-label="Robot" className="flex flex-col gap-3">
          {!snapshot ? (
            <p className="flex items-center gap-2 text-white/50">
              <Loader2 className="size-3.5 animate-spin" /> Loading the settings…
            </p>
          ) : (
            fields.map((field) => (
              <SettingRow
                key={field.key}
                field={field}
                value={snapshot.values[field.key] ?? field.default}
                disabled={busy}
                onChange={(value) => onSave({ values: { [field.key]: value } })}
              />
            ))
          )}
        </div>
      )}

      {shown === "calibration" && (
        <div role="tabpanel" aria-label="Calibration">
          {calibration}
        </div>
      )}

      {shown === "cameras" && (
        <div role="tabpanel" aria-label="Cameras">
          <CamerasTab
            spec={snapshot?.cameras ?? null}
            running={running}
            disabled={busy || !snapshot}
            onSave={onSave}
          />
        </div>
      )}

      {shown === "system" && (
        <div role="tabpanel" aria-label="System" className="flex flex-col gap-3">
          <div className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5">
            <span className="text-white/55">Software</span>
            <span className="text-right font-mono text-white/75">
              {info?.version ? releaseTag(info.version) : "–"}
            </span>
            {channel && (
              <>
                <span className="text-white/55">Channel</span>
                <span
                  data-testid="software-channel"
                  title={installedChannel(channel)}
                  className="truncate text-right font-mono text-white/75"
                >
                  {installedChannel(channel)}
                </span>
              </>
            )}
            <span className="text-white/55">Robot computer</span>
            <span className="truncate text-right font-mono text-white/75">
              {info ? `${info.hostname} · ${info.lanIp}` : "–"}
            </span>
          </div>
          {update &&
            (updating || update.updateAvailable || (update.safetyFixes?.length ?? 0) > 0) && (
              <UpdateNotice
                update={update}
                updating={updating}
                busy={busy}
                onUpdate={onUpdate}
                onSwitchToRelease={() => onSwitchChannel({ channel: "release" })}
              />
            )}
          {mismatch && !updating && !update?.updateAvailable && (
            <p role="status" className="text-amber-200">
              {mismatch.local
                ? "This page is older than the robot's software. Run `npm run build` in web/, then reload."
                : mismatch.serverDev
                  ? "The robot runs a development build that doesn't match this page. Open the page from the robot's address."
                  : mismatch.serverOlder
                    ? "The robot's software is older than this page, so some features may not work. Update the robot's software."
                    : "This page doesn't match the robot's software. Reload the page."}
            </p>
          )}
          {update?.state === "error" && update.error && (
            <p role="alert" className="text-red-300">
              The update failed: {update.error}
            </p>
          )}
          {channel && (
            <SoftwareChannel
              update={channel}
              disabled={busy || updating}
              onSwitch={onSwitchChannel}
            />
          )}
          <div className="flex gap-2 border-t border-white/10 pt-3">
            <ConfirmButton
              label="Restart computer"
              confirmLabel="Press again to restart"
              icon={<RotateCw />}
              disabled={busy || updating}
              onConfirm={() => onPower("restart")}
            />
            <ConfirmButton
              label="Shut down"
              confirmLabel="Press again to shut down"
              icon={<Power />}
              disabled={busy || updating}
              onConfirm={() => onPower("shutdown")}
            />
          </div>
          <p className="text-[11px] text-white/40">
            Both move the arms to rest and stop Teleop first.
          </p>
        </div>
      )}
    </>
  )
}
