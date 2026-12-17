import { useEffect, useMemo, useRef, useState } from "react"
import {
  ChevronDown,
  Download,
  Eye,
  EyeOff,
  Loader2,
  Plug,
  RotateCcw,
  Search,
  Upload,
} from "lucide-react"
import {
  HARDWARE_PROFILE_SETTING,
  cameraSerials,
  flattenFields,
  setQuestProximityDisabled,
  settingShown,
  parseAxolMount,
  parseGripper,
  parseJellyDesign,
  parseWristCamera,
  visibleAdvancedSections,
  type AdvancedSection,
  type AxolModel,
  type CameraDevice,
  type CameraSlot,
  type CameraSpec,
  type FormValue,
  type HardwareProfile,
  type SettingsCategory,
  type SettingsField,
  type SettingsPatch,
  type SettingsSnapshot,
  type SessionInfo,
  type SettingValue,
  type UsbStatus,
} from "@/lib/supervisor"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectOption } from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { Switch } from "@/components/ui/switch"
import { useToast } from "@/components/ui/toast"
import { Card } from "@/components/ui/card"
import { FieldRow, FlatSchemaForm } from "@/components/config-form"
import { materializeCameraSpec, type CameraProfileBySlot } from "@/lib/camera-spec"
import { buildSettingsFile, parseSettingsFile } from "@/lib/settings-file"
import { applySavedSettingValues, diffSettingValues } from "@/lib/settings-patch"
import {
  AXOL_CATEGORY_KEYS,
  JELLY_ADVANCED_SECTION,
  JELLY_CATEGORY_KEYS,
  JELLY_PARAMETERS_TAB,
  SETTINGS_SCOPES,
  defaultSettingsTab,
  settingsScopeForTab,
  type SettingsScope,
  type SettingsTab,
} from "@/lib/settings-scope"
import { CamerasPanel } from "./cameras-panel"
import { PosePanel } from "./pose-panel"
import { MountPicker } from "./mount-picker"
import { rebaseValues } from "@/lib/settings-rebase"
import { TrackerBindingPanel } from "./tracker-binding-panel"
import { cn } from "@/lib/utils"

// Mantis-specific keys declared under the Teleop & VR schema category; they
// render on the Mantis tabs instead.
const MANTIS_SOURCE_KEYS = ["mantis.source", "mantis.quest_tracker_key"]
const MANTIS_CHANNEL_KEYS = ["mantis.left_channel", "mantis.right_channel"]
const MANTIS_TRIGGER_KEYS = ["mantis.left_trigger_full_scale", "mantis.right_trigger_full_scale"]
// Keys the card never edits: the device selection has its own switch above.
const EXTERNALLY_MANAGED_KEYS = new Set([HARDWARE_PROFILE_SETTING])

interface Draft {
  /** Every staged value by canonical key — curated tabs and Advanced alike. */
  values: Record<string, SettingValue>
  /** Values that were stored when this draft began. */
  baseValues: Record<string, SettingValue>
  cameras: CameraSpec
  baseCameras: CameraSpec
  /** Layout whose controls most recently changed each shared logical slot. */
  cameraProfiles: CameraProfileBySlot
}

const CAMERA_SLOTS: CameraSlot[] = ["overhead", "left_arm", "right_arm"]

function assignedSerial(spec: CameraSpec, profile: HardwareProfile, slot: CameraSlot): string {
  return cameraSerials(spec, profile === "mantis")[slot]
}

/** Attribute only the logical slots an edit actually touched to its layout. */
function cameraProfilesAfterEdit(
  before: CameraSpec,
  after: CameraSpec,
  current: CameraProfileBySlot,
  profile: HardwareProfile
): CameraProfileBySlot {
  const next = { ...current }
  for (const slot of CAMERA_SLOTS) {
    const assignmentChanged =
      assignedSerial(before, profile, slot) !== assignedSerial(after, profile, slot)
    const streamChanged = before.stream?.[slot] !== after.stream?.[slot]
    const recordChanged = before.record?.[slot] !== after.record?.[slot]
    if (assignmentChanged || streamChanged || recordChanged) next[slot] = profile
  }
  return next
}

/**
 * The shared settings on the control panel's Settings page, split by device:
 * **Axol** (cameras, arm behaviour, teleop & VR, rest pose, kinematics),
 * **Mantis** (tracking source and setup, trigger calibration, head and wrist cameras, CAN), and
 * **General** (Quest, recording, inference, system, Advanced). Each
 * connection tile opens its own scope. Values persist on the serve host
 * (~/.almond/settings.json) and are folded into every operation start, so
 * they're shared across operations and operator devices. Edits stage locally
 * until **Save**.
 */
export function SettingsSection({
  open,
  onOpenChange,
  tab,
  onTabChange,
  snapshot,
  supportError,
  cameras,
  onSave,
  devices,
  detecting,
  onRefresh,
  usb,
  usbBusy,
  onUsbConnect,
  actionBlocker,
  activeCommandSession,
  onCommandSessionChange,
  axolConnected = false,
  embedded = false,
  onDirtyChange,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  /** Rendered as the body of the Settings page: no collapsible header or
   *  scope switcher (the page owns those), and nothing while closed. */
  embedded?: boolean
  /** Reports whether staged edits are waiting for Save. */
  onDirtyChange?: (dirty: boolean) => void
  tab: SettingsTab
  onTabChange: (tab: SettingsTab) => void
  /** Server-stored settings + schema; null while loading or on an old host. */
  snapshot: SettingsSnapshot | null
  /** Why the settings API is unavailable (old serve host), else null. */
  supportError: string | null
  /** Current camera spec (server-stored, with localStorage fallback). */
  cameras: CameraSpec
  onSave: (patch: SettingsPatch) => Promise<void>
  devices: CameraDevice[] | null
  detecting: boolean
  onRefresh: () => void
  usb: UsbStatus | null
  usbBusy: boolean
  onUsbConnect: () => void
  /** Current host owner that prevents launching another setup action. */
  actionBlocker: string | null
  /** Active generic setup/diagnostic session, if any. */
  activeCommandSession: SessionInfo | null
  onCommandSessionChange: (session: SessionInfo | null) => void
  /** An Axol is connected: its robot model can be picked. */
  axolConnected?: boolean
}) {
  const toast = useToast()
  const [draft, setDraft] = useState<Draft | null>(null)
  const [saving, setSaving] = useState(false)
  const [seedKey, setSeedKey] = useState("")
  // The stored values the draft was seeded from: what "untouched" means when
  // the host's values change under a staged draft.
  const [seedValues, setSeedValues] = useState<Record<string, SettingValue>>({})
  const fileRef = useRef<HTMLInputElement>(null)

  const patch = useMemo(
    () => (draft ? computePatch(cameras, draft, devices) : null),
    [draft, cameras, devices]
  )
  const dirty = patch != null && Object.keys(patch).length > 0
  useEffect(() => {
    onDirtyChange?.(dirty)
  }, [dirty, onDirtyChange])

  // Seed / reseed the draft from the stored state ("adjust state when props
  // change" — set during render, not in an effect). Do not seed while the
  // settings request is still in flight: an empty early draft compared with a
  // populated response looks like the operator deleted every stored value,
  // which makes `dirty` true and prevents the response from ever reaching the
  // form. On an old host, `supportError` resolves the request and enables the
  // camera-only fallback draft.
  const seedDraft = (): Draft => {
    const values = { ...(snapshot?.values ?? {}) }
    return { values, baseValues: { ...values }, cameras, baseCameras: cameras, cameraProfiles: {} }
  }
  const settingsResolved = snapshot !== null || supportError !== null
  const nextSeedKey = settingsResolved ? JSON.stringify([snapshot?.values, cameras]) : null
  if (nextSeedKey !== null && nextSeedKey !== seedKey) {
    if (draft == null || !dirty) {
      setSeedKey(nextSeedKey)
      setSeedValues(snapshot?.values ?? {})
      setDraft(seedDraft())
    } else if (snapshot) {
      // Saved elsewhere while edits are staged (the main page's robot-model
      // pick, another client): keys the operator has not touched follow the
      // host; staged edits stay.
      setSeedKey(nextSeedKey)
      setSeedValues(snapshot.values)
      setDraft({
        ...draft,
        values: rebaseValues(draft.values, seedValues, snapshot.values),
      })
    }
  }

  const schema = useMemo(() => snapshot?.schema ?? [], [snapshot])

  async function save() {
    if (!patch || !draft) return
    const submitted = patch
    const submittedCameras = draft.cameras
    setSaving(true)
    try {
      await onSave(submitted)
      setDraft((d) =>
        d
          ? {
              ...d,
              baseValues: applySavedSettingValues(d.baseValues, submitted.values ?? {}),
              baseCameras: submitted.camerasSet ? submittedCameras : d.baseCameras,
            }
          : d
      )
    } catch (e) {
      toast.error(String(e).replace(/^Error:\s*/, ""))
    } finally {
      setSaving(false)
    }
  }

  function discard() {
    if (nextSeedKey === null) return
    setSeedKey(nextSeedKey)
    setSeedValues(snapshot?.values ?? {})
    setDraft(seedDraft())
  }

  function setValue(key: string, value: SettingValue | null) {
    setDraft((d) => {
      if (!d) return d
      const values = { ...d.values }
      if (value === null) delete values[key]
      else values[key] = value
      return { ...d, values }
    })
  }

  // The pose-source dropdown commits on selection instead of staging: the
  // tracker setup actions on the Tracking tab run host-side against the
  // *persisted* settings, so a staged-only source would let Identify/Pair act
  // on the wrong backend. Only this key is written — other staged edits keep
  // waiting for the explicit Save. A failed write reverts the dropdown so the
  // stored source stays authoritative.
  async function saveMantisSource(key: string, value: SettingValue | null) {
    const prior = draft?.values[key]
    setValue(key, value)
    try {
      await onSave({ values: { [key]: value } })
      setDraft((d) =>
        d
          ? {
              ...d,
              baseValues: applySavedSettingValues(d.baseValues, { [key]: value }),
            }
          : d
      )
    } catch (e) {
      setValue(key, prior === undefined ? null : prior)
      toast.error(String(e).replace(/^Error:\s*/, ""))
    }
  }

  // Export writes the same nested document the host keeps in
  // ~/.almond/settings.json, so a file from one robot can be dropped onto
  // another (or read by the CLI / SDK) unchanged.
  function exportFile() {
    if (!draft) return
    const blob = new Blob(
      [JSON.stringify(buildSettingsFile(draft.values, draft.cameras), null, 2)],
      { type: "application/json" }
    )
    const url = URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = "axol-settings.json"
    a.click()
    URL.revokeObjectURL(url)
  }

  function importFile(text: string) {
    try {
      const parsed = parseSettingsFile(JSON.parse(text))
      setDraft((d) => {
        if (!d) return d
        const importedCameras = (parsed.cameras as CameraSpec | null | undefined) ?? d.cameras
        const profile = scope === "mantis" ? "mantis" : "axol"
        // The device selection is not part of the card; keep the stored one.
        const values: Record<string, SettingValue> = { ...parsed.values }
        for (const key of EXTERNALLY_MANAGED_KEYS) {
          delete values[key]
          if (d.values[key] !== undefined) values[key] = d.values[key]
        }
        return {
          ...d,
          values,
          cameras: importedCameras,
          cameraProfiles: cameraProfilesAfterEdit(
            d.cameras,
            importedCameras,
            d.cameraProfiles,
            profile
          ),
        }
      })
    } catch (e) {
      toast.error(`Couldn't import settings: ${String(e).replace(/^Error:\s*/, "")}`)
    }
  }

  // The scope is implied by the tab, so one piece of parent state ("which tab")
  // is enough for a connection tile to open the right device's settings.
  const scope = settingsScopeForTab(tab)
  const scopeMeta = SETTINGS_SCOPES.find((s) => s.key === scope) ?? SETTINGS_SCOPES[0]

  // Tabs within the active scope. Axol: hardware first (cameras), then arm
  // behaviour categories with the pose editor after Teleop & VR. Mantis: the
  // tracking flow, trigger calibration, cameras, CAN. Jelly: its type and the wheels / lift
  // switches, and the drive parameters. General: Quest, the remaining categories, and
  // Advanced.
  const tabs: { key: SettingsTab; label: string }[] = []
  if (scope === "axol") {
    tabs.push({ key: "cameras", label: "Cameras" })
    for (const cat of schema) {
      if (!AXOL_CATEGORY_KEYS.has(cat.key)) continue
      tabs.push({ key: cat.key, label: cat.label })
      if (cat.key === "teleop") tabs.push({ key: "pose", label: "Rest pose" })
    }
  } else if (scope === "mantis") {
    tabs.push(
      { key: "mantis-tracking", label: "Tracking" },
      { key: "mantis-triggers", label: "Triggers" },
      { key: "mantis-cameras", label: "Cameras" },
      { key: "mantis-can", label: "CAN" }
    )
  } else if (scope === "jelly") {
    tabs.push({ key: "jelly", label: "Setup" }, { key: JELLY_PARAMETERS_TAB, label: "Parameters" })
  } else {
    tabs.push({ key: "usb", label: "Quest" })
    for (const cat of schema) {
      if (!AXOL_CATEGORY_KEYS.has(cat.key) && !JELLY_CATEGORY_KEYS.has(cat.key))
        tabs.push({ key: cat.key, label: cat.label })
    }
    tabs.push({ key: "advanced", label: "Advanced" })
  }
  // The Jelly config tree has its own tab; everything else stays in Advanced.
  const advancedSections = snapshot?.advancedSchema ?? []
  const jellyParameters = advancedSections.find((s) => s.key === JELLY_ADVANCED_SECTION) ?? null
  const generalAdvancedSections = visibleAdvancedSections(
    advancedSections.filter((s) => s.key !== JELLY_ADVANCED_SECTION),
    draft?.values ?? {},
    schema
  )

  function selectScope(next: SettingsScope) {
    onOpenChange(true)
    if (next !== scope) onTabChange(defaultSettingsTab(next))
  }

  const activeCategory = schema.find((c) => c.key === tab)
  const poseFields =
    schema.find((c) => c.key === "teleop")?.settings.filter((s) => s.ui.widget === "pose") ?? []
  const teleopCategory = schema.find((c) => c.key === "teleop")
  const mantisSourceField = teleopCategory?.settings.find((s) => s.key === "mantis.source")
  const questTrackerKeyField = teleopCategory?.settings.find(
    (s) => s.key === "mantis.quest_tracker_key"
  )
  const mantisChannelFields =
    teleopCategory?.settings.filter((s) => MANTIS_CHANNEL_KEYS.includes(s.key)) ?? []
  const mantisTriggerFields =
    teleopCategory?.settings.filter((s) => MANTIS_TRIGGER_KEYS.includes(s.key)) ?? []
  const defaultMantisSource = String(mantisSourceField?.default ?? "lighthouse")
  const draftMantisSource = String(draft?.values["mantis.source"] ?? defaultMantisSource)
  const storedMantisSource = String(snapshot?.values["mantis.source"] ?? defaultMantisSource)
  const mantisSourceSaved = draftMantisSource === storedMantisSource
  const draftQuestTrackerKey = String(draft?.values["mantis.quest_tracker_key"] ?? "")
  const storedQuestTrackerKey = String(snapshot?.values["mantis.quest_tracker_key"] ?? "")
  const mantisCalibrationContextSaved =
    mantisSourceSaved &&
    (draftMantisSource !== "quest" || draftQuestTrackerKey === storedQuestTrackerKey)

  if (embedded && !open) return null

  return (
    <Card
      // Embedded, the page's scope tabs draw the top edge and sit on it.
      className={cn("gap-0 p-0", embedded && "rounded-t-none border-t-0")}
    >
      <div
        className={cn(
          "flex w-full items-center gap-3 px-5 py-3.5",
          open && "border-b border-white/10",
          embedded && "hidden"
        )}
      >
        <button
          type="button"
          aria-expanded={open}
          onClick={() => onOpenChange(!open)}
          className="flex min-w-0 flex-1 items-center gap-3 text-left"
        >
          <span className="font-mono text-xs tracking-widest text-white/40 uppercase">
            {scopeMeta.title}
          </span>
          <span className="hidden truncate text-xs text-white/35 md:block">
            Shared by all operations on this robot
          </span>
        </button>
        <div
          role="tablist"
          aria-label="Settings scope"
          className="flex shrink-0 rounded-lg border border-white/10 bg-white/[0.02] p-0.5"
        >
          {SETTINGS_SCOPES.map((s) => (
            <button
              key={s.key}
              type="button"
              role="tab"
              aria-selected={open && s.key === scope}
              onClick={() => selectScope(s.key)}
              className={cn(
                "rounded-md px-2.5 py-1 text-xs whitespace-nowrap transition-colors",
                open && s.key === scope
                  ? "bg-[#eff483]/10 text-[#eff483]"
                  : "text-white/55 hover:bg-white/[0.05] hover:text-white/85"
              )}
            >
              {s.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          aria-label={open ? "Collapse settings" : "Expand settings"}
          onClick={() => onOpenChange(!open)}
          className="shrink-0 text-white/45 hover:text-white/80"
        >
          <ChevronDown className={cn("size-4 transition-transform", open && "rotate-180")} />
        </button>
      </div>

      {open && (
        <>
          {/* Horizontal tab bar within the active scope */}
          <nav className="flex gap-1 overflow-x-auto border-b border-white/10 px-3 py-2">
            {tabs.map((t) => (
              <button
                key={t.key}
                type="button"
                onClick={() => onTabChange(t.key)}
                className={cn(
                  "rounded-lg px-3 py-1.5 text-sm whitespace-nowrap transition-colors",
                  t.key === tab
                    ? "bg-[#eff483]/10 text-[#eff483]"
                    : "text-white/60 hover:bg-white/[0.05] hover:text-white/85"
                )}
              >
                {t.label}
              </button>
            ))}
          </nav>

          <div className="p-5">
            {!draft ? (
              <p className="text-sm text-white/40">Loading settings…</p>
            ) : supportError && tab !== "cameras" && tab !== "mantis-cameras" && tab !== "usb" ? (
              <UpdateRequired error={supportError} />
            ) : tab === "cameras" || tab === "mantis-cameras" ? (
              <CamerasPanel
                spec={draft.cameras}
                mantisMode={tab === "mantis-cameras"}
                onChange={(spec) =>
                  setDraft((d) =>
                    d
                      ? {
                          ...d,
                          cameras: spec,
                          cameraProfiles: cameraProfilesAfterEdit(
                            d.cameras,
                            spec,
                            d.cameraProfiles,
                            tab === "mantis-cameras" ? "mantis" : "axol"
                          ),
                        }
                      : d
                  )
                }
                devices={devices}
                detecting={detecting}
                onRefresh={onRefresh}
              />
            ) : tab === "mantis-tracking" ? (
              <div className="flex flex-col gap-6">
                {mantisSourceField && (
                  <SettingRow
                    field={mantisSourceField}
                    value={draft.values[mantisSourceField.key]}
                    onChange={(key, value) => void saveMantisSource(key, value)}
                  />
                )}
                {draftMantisSource === "quest" && questTrackerKeyField && (
                  <SettingRow
                    field={questTrackerKeyField}
                    value={draft.values[questTrackerKeyField.key]}
                    onChange={setValue}
                  />
                )}
                <TrackerBindingPanel
                  source={draftMantisSource}
                  sourceSaved={mantisSourceSaved}
                  calibrationContextSaved={mantisCalibrationContextSaved}
                  onQuestKeySelect={(key) => setValue("mantis.quest_tracker_key", key)}
                  onSaveSettings={dirty ? save : undefined}
                  savingSettings={saving}
                  blockedReason={actionBlocker}
                  hostSession={activeCommandSession}
                  onHostSessionChange={onCommandSessionChange}
                />
              </div>
            ) : tab === "mantis-triggers" ? (
              <div className="flex flex-col gap-4">
                <div className="flex flex-col gap-1.5">
                  <Label>Full squeeze calibration</Label>
                  <p className="max-w-prose text-xs leading-relaxed text-white/40">
                    A fully pressed trigger should close the gripper. If a trigger&apos;s reading
                    peaks below 1.00, enter its peak here (for example, 0.90). These values apply to
                    Mantis teleop and to Lighthouse data collection.
                  </p>
                </div>
                {mantisTriggerFields.length > 0 ? (
                  <div className="grid gap-x-8 gap-y-5 sm:grid-cols-2">
                    {mantisTriggerFields.map((field) => (
                      <SettingRow
                        key={field.key}
                        field={field}
                        value={draft.values[field.key]}
                        onChange={setValue}
                      />
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-white/40">
                    Update Axol on the Host Computer to edit trigger calibration.
                  </p>
                )}
              </div>
            ) : tab === "mantis-can" ? (
              <div className="flex flex-col gap-4">
                <div className="flex flex-col gap-1.5">
                  <Label>Left and right CAN channels</Label>
                  <p className="max-w-prose text-xs leading-relaxed text-white/40">
                    The defaults are <span className="font-mono">can_mantis_l</span> and{" "}
                    <span className="font-mono">can_mantis_r</span>. To swap left and right without
                    moving cables, swap the two values. The triggers swap with them.
                  </p>
                </div>
                {mantisChannelFields.length > 0 ? (
                  <div className="grid gap-x-8 gap-y-5 sm:grid-cols-2">
                    {mantisChannelFields.map((field) => (
                      <SettingRow
                        key={field.key}
                        field={field}
                        value={draft.values[field.key]}
                        onChange={setValue}
                      />
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-white/40">
                    Update Axol on the Host Computer to edit the CAN channels.
                  </p>
                )}
              </div>
            ) : tab === "usb" ? (
              <UsbPanel usb={usb} usbBusy={usbBusy} onUsbConnect={onUsbConnect} />
            ) : tab === "pose" ? (
              <PosePanel
                fields={poseFields}
                values={draft.values}
                onChange={setValue}
                robotModel={snapshot?.robotModel ?? "classic"}
                gripper={parseGripper(snapshot?.values["axol.gripper"])}
                jelly={parseJellyDesign(snapshot?.values["jelly.design"])}
                camera={parseWristCamera(snapshot?.values["axol.wrist_camera"])}
              />
            ) : tab === "advanced" ? (
              <AdvancedPanel
                sections={generalAdvancedSections}
                overrides={draft.values}
                onChange={setValue}
                onReset={(key) => setValue(key, null)}
              />
            ) : tab === JELLY_PARAMETERS_TAB ? (
              jellyParameters ? (
                <div className="flex flex-col gap-4">
                  <p className="text-xs text-white/45">
                    How the wheels and lift respond to the sticks. These values apply to{" "}
                    <span className="text-white/65">every operation</span> that drives Jelly.
                  </p>
                  <FlatSchemaForm
                    nodes={jellyParameters.nodes}
                    overrides={draft.values}
                    disabled={false}
                    onChange={setValue}
                    onReset={(key) => setValue(key, null)}
                  />
                </div>
              ) : (
                <p className="text-sm text-white/40">
                  Update Axol on the Host Computer to edit Jelly&apos;s parameters.
                </p>
              )
            ) : tab === "jelly" && !activeCategory ? (
              <p className="text-sm text-white/40">
                Update Axol on the Host Computer to edit the wheel and lift switches.
              </p>
            ) : activeCategory ? (
              <CategoryPanel
                category={activeCategory}
                schema={schema}
                values={draft.values}
                onChange={setValue}
                robotModel={snapshot?.robotModel ?? "classic"}
                axolConnected={axolConnected}
                excludeKeys={
                  activeCategory.key === "teleop"
                    ? [...MANTIS_SOURCE_KEYS, ...MANTIS_CHANNEL_KEYS, ...MANTIS_TRIGGER_KEYS]
                    : [...EXTERNALLY_MANAGED_KEYS]
                }
              />
            ) : (
              <p className="text-sm text-white/40">Loading settings…</p>
            )}
          </div>

          <div className="flex items-center justify-between gap-2 border-t border-white/10 px-5 py-3">
            <div className="flex items-center gap-1">
              <Button variant="ghost" size="sm" onClick={exportFile}>
                <Download />
                Export
              </Button>
              <Button variant="ghost" size="sm" onClick={() => fileRef.current?.click()}>
                <Upload />
                Import
              </Button>
              <input
                ref={fileRef}
                type="file"
                accept="application/json"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  if (file) file.text().then(importFile)
                  e.target.value = ""
                }}
              />
            </div>
            <div className="flex items-center gap-2">
              {dirty && (
                <>
                  <span className="text-xs text-white/40">Unsaved changes</span>
                  <Button variant="outline" size="sm" onClick={discard}>
                    Discard
                  </Button>
                </>
              )}
              <Button size="sm" onClick={save} disabled={!dirty || saving}>
                {saving && <Loader2 className="animate-spin" />}
                Save
              </Button>
            </div>
          </div>
        </>
      )}
    </Card>
  )
}

/** Diff the draft against what's stored, producing the minimal PUT payload. */
function computePatch(
  storedCameras: CameraSpec,
  draft: Draft,
  devices: CameraDevice[] | null
): SettingsPatch {
  const patch: SettingsPatch = {}

  // The device selection saves through its own switch, possibly while this
  // draft is dirty; it must never be written (or reset) from here.
  const valuesPatch = diffSettingValues(draft.baseValues, draft.values, EXTERNALLY_MANAGED_KEYS)
  if (Object.keys(valuesPatch).length > 0) patch.values = valuesPatch

  // Only materialize after an actual camera edit, and use the layout whose
  // controls produced each slot edit. The operation selected elsewhere is
  // unrelated, and untouched explicit values may encode stereo eyes for the
  // other hardware profile, so they must never be normalized opportunistically.
  if (JSON.stringify(draft.cameras) !== JSON.stringify(draft.baseCameras)) {
    const camerasOut = materializeCameraSpec(draft.cameras, devices, draft.cameraProfiles)
    if (JSON.stringify(camerasOut) !== JSON.stringify(storedCameras)) {
      patch.cameras = camerasOut
      patch.camerasSet = true
    }
  }

  return patch
}

function UpdateRequired({ error }: { error: string }) {
  return (
    <div className="flex flex-col gap-2 rounded-lg border border-amber-400/25 bg-amber-400/[0.05] p-4 text-sm">
      <span className="font-medium text-amber-300/90">Update required</span>
      <p className="text-white/55">
        Update Axol on the Host Computer to edit these settings. Use the update banner on the
        control panel or run <span className="font-mono">axol update</span>, then reconnect. Camera
        settings work without the update.
      </p>
      <code className="rounded bg-black/30 p-2 text-xs break-words text-white/45">{error}</code>
    </div>
  )
}

/** The Quest-over-USB pose link: live status + connect, from the old tile —
 * plus the headless "keep awake" proximity-sensor override over the same
 * cable, so nobody has to type adb commands. */
function UsbPanel({
  usb,
  usbBusy,
  onUsbConnect,
}: {
  usb: UsbStatus | null
  usbBusy: boolean
  onUsbConnect: () => void
}) {
  const toast = useToast()
  // Which proximity action is in flight ("off" = disabling the sensor).
  const [proxBusy, setProxBusy] = useState<"off" | "on" | null>(null)
  const setProximity = async (disabled: boolean) => {
    setProxBusy(disabled ? "off" : "on")
    try {
      await setQuestProximityDisabled(disabled)
      toast.success(
        disabled
          ? "Proximity sensor off. The headset stays awake until it restarts."
          : "Proximity sensor on."
      )
    } catch (e) {
      toast.error(String(e))
    } finally {
      setProxBusy(null)
    }
  }
  // The broadcast needs an attached, authorized headset — same bar as the
  // pose tunnel's Connect.
  const proxReady = usb?.state === "device"
  const dotClass = !usb
    ? "bg-white/30"
    : !usb.installed
      ? "bg-amber-400"
      : usb.ready
        ? "bg-emerald-400"
        : usb.state === "none"
          ? "bg-white/30"
          : "bg-amber-400"
  const label = !usb
    ? "Checking…"
    : !usb.installed
      ? "adb not installed"
      : usb.ready
        ? "Controller over USB"
        : usb.state === "device"
          ? "Headset ready"
          : usb.state === "none"
            ? "No headset"
            : usb.state === "unauthorized"
              ? "Authorize on headset"
              : usb.state
  // Per-state hint, mirroring the help line every other settings field has.
  const hint = !usb
    ? "Checking for a headset on USB."
    : !usb.installed
      ? "Install adb on the Host Computer, then reconnect the headset."
      : usb.ready
        ? "Controller poses stream over the cable. If the cable drops, they switch to Wi-Fi."
        : usb.state === "device"
          ? "Headset found and connecting. Press Connect to retry."
          : usb.state === "none"
            ? "Plug the Quest into the Host Computer with a USB-C cable."
            : usb.state === "unauthorized"
              ? "Put the headset on and accept the “Allow USB debugging?” prompt."
              : "Reconnect the headset's USB cable."
  return (
    <div className="flex flex-col gap-4">
      <p className="text-xs text-white/45">
        Stream controller poses over USB instead of Wi-Fi for lower latency. The link starts when
        you plug an authorized headset into the Host Computer. Camera video still uses the network.
      </p>
      <div className="flex max-w-xl flex-col gap-1.5">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <span className={cn("size-2 shrink-0 rounded-full", dotClass)} />
            <Label>{label}</Label>
          </div>
          <Button
            variant="outline"
            size="sm"
            onClick={onUsbConnect}
            disabled={usbBusy || usb?.installed === false}
          >
            {usbBusy ? <Loader2 className="animate-spin" /> : <Plug />}
            {usb?.ready ? "Reconnect" : "Connect"}
          </Button>
        </div>
        <p className="max-w-prose text-xs text-white/35">{hint}</p>
      </div>
      <div className="flex max-w-xl flex-col gap-1.5">
        <div className="flex items-center justify-between gap-4">
          <Label>Keep headset awake</Label>
          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => setProximity(true)}
              disabled={!proxReady || proxBusy != null}
            >
              {proxBusy === "off" ? <Loader2 className="animate-spin" /> : <EyeOff />}
              Keep awake
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => setProximity(false)}
              disabled={!proxReady || proxBusy != null}
            >
              {proxBusy === "on" ? <Loader2 className="animate-spin" /> : <Eye />}
              Allow sleep
            </Button>
          </div>
        </div>
        <p className="max-w-prose text-xs text-white/35">
          Turns off the headset&apos;s proximity sensor so it stays awake when nobody is wearing it.
          The headset must be plugged in and authorized. The setting resets when the headset
          restarts. The battery drains fast, so keep it charging.
        </p>
      </div>
    </div>
  )
}

/** One settings category rendered as proper controls (not bare text boxes). */
function CategoryPanel({
  category,
  schema,
  values,
  onChange,
  excludeKeys = [],
  robotModel = "classic",
  axolConnected = false,
}: {
  category: SettingsCategory
  /** Every category, to resolve the defaults `showWhen` gates read. */
  schema: SettingsCategory[]
  values: Record<string, SettingValue>
  onChange: (key: string, value: SettingValue | null) => void
  excludeKeys?: string[]
  /** What the host runs now, for the robot-model picker. */
  robotModel?: AxolModel
  /** An Axol is connected: the robot-model picker is unlocked. */
  axolConnected?: boolean
}) {
  const shown = category.settings.filter(
    (s) =>
      s.ui.widget !== "pose" &&
      !excludeKeys.includes(s.key) &&
      settingShown(s.ui.showWhen, values, schema)
  )
  // The robot-model picker gets the full width, above the other controls.
  const mountFields = shown.filter((s) => s.ui.widget === "mount")
  const fields = shown.filter((s) => s.ui.widget !== "mount")
  return (
    <div className="flex flex-col gap-4">
      <p className="text-xs text-white/45">{category.description}</p>
      {mountFields.map((f) => (
        <MountPicker
          key={f.key}
          mount={parseAxolMount(values[f.key] ?? f.default)}
          robotModel={robotModel}
          locked={!axolConnected}
          onSelect={(mount) => onChange(f.key, mount)}
        />
      ))}
      <div className="grid gap-x-8 gap-y-5 sm:grid-cols-2">
        {fields.map((f) => (
          <SettingRow key={f.key} field={f} value={values[f.key]} onChange={onChange} />
        ))}
      </div>
    </div>
  )
}

function SettingRow({
  field,
  value,
  onChange,
}: {
  field: SettingsField
  value: SettingValue | undefined
  onChange: (key: string, value: SettingValue | null) => void
}) {
  const set = value !== undefined
  const id = `setting-${field.key}`

  const labelNode = (
    <div className="flex min-w-0 items-center gap-2">
      <Label htmlFor={id}>{field.label}</Label>
      {set && (
        <>
          <span className="size-1.5 rounded-full bg-[#eff483]" title="Changed from default" />
          <button
            type="button"
            onClick={() => onChange(field.key, null)}
            title="Reset to default"
            className="text-white/30 hover:text-white/70"
          >
            <RotateCcw className="size-3" />
          </button>
        </>
      )}
    </div>
  )

  if (field.type === "boolean") {
    const checked = set ? Boolean(value) : Boolean(field.default)
    return (
      <div className="flex flex-col gap-1">
        <div className="flex items-center justify-between gap-4">
          {labelNode}
          <Switch
            checked={checked}
            onChange={(v) => onChange(field.key, v)}
            aria-label={field.label}
          />
        </div>
        <p className="max-w-prose text-xs text-white/35">{field.help}</p>
      </div>
    )
  }

  if (field.ui.widget === "toggle-number") {
    // One combined control: the switch arms the feature and its numeric
    // value (e.g. a contact-stop torque threshold) edits inline next to
    // it; off stores the default (0 = disabled). Mid-edit text is kept as
    // a string (same round-trip rule as the plain number field below), so
    // typing "0." or clearing doesn't collapse the row; blur cleans up
    // anything that isn't a positive number by switching off.
    const raw = set ? value : field.default
    const enabled = typeof raw === "string" || (typeof raw === "number" && raw > 0)
    const onValue = field.ui.onValue ?? 16
    const text = set ? String(value) : enabled ? String(raw) : ""
    return (
      <div className="flex flex-col gap-1">
        <div className="flex items-center justify-between gap-4">
          {labelNode}
          <div className="flex shrink-0 items-center gap-3">
            {enabled && (
              <Input
                id={id}
                inputMode="decimal"
                className="h-7 w-20 text-right"
                value={text}
                placeholder={String(onValue)}
                onBlur={() => {
                  const n = Number(text)
                  if (text.trim() === "" || !Number.isFinite(n) || n <= 0) {
                    onChange(field.key, null)
                  }
                }}
                onChange={(e) => {
                  const s = e.target.value
                  const n = Number(s)
                  const clean = Number.isFinite(n) && String(n) === s.trim() && n > 0
                  onChange(field.key, clean ? n : s)
                }}
              />
            )}
            <Switch
              checked={enabled}
              onChange={(v) => onChange(field.key, v ? onValue : null)}
              aria-label={field.label}
            />
          </div>
        </div>
        <p className="max-w-prose text-xs text-white/35">{field.help}</p>
      </div>
    )
  }

  if (field.ui.widget === "slider") {
    const current = set ? Number(value) : Number(field.default ?? field.ui.min ?? 0)
    return (
      <div className="flex flex-col gap-1.5">
        {labelNode}
        <Slider
          value={current}
          min={field.ui.min ?? 0}
          max={field.ui.max ?? 1}
          step={field.ui.step ?? 0.05}
          onChange={(v) => onChange(field.key, v)}
          format={(v) => v.toFixed(2)}
          aria-label={field.label}
        />
        <p className="max-w-prose text-xs text-white/35">{field.help}</p>
      </div>
    )
  }

  if (field.type === "select") {
    return (
      <div className="flex flex-col gap-1.5">
        {labelNode}
        <Select
          id={id}
          value={set ? String(value) : String(field.default ?? "")}
          onChange={(e) => onChange(field.key, e.target.value)}
        >
          {(field.options ?? []).map((opt) => (
            <SelectOption key={opt} value={opt} />
          ))}
        </Select>
        <p className="max-w-prose text-xs text-white/35">{field.help}</p>
      </div>
    )
  }

  const text = set ? String(value) : ""
  const placeholder =
    field.default != null ? String(field.default) : (field.defaultText ?? "Not set")
  return (
    <div className="flex flex-col gap-1.5">
      {labelNode}
      <Input
        id={id}
        inputMode={field.type === "number" ? "decimal" : undefined}
        value={text}
        placeholder={placeholder}
        onChange={(e) => {
          const raw = e.target.value
          if (raw === "") return onChange(field.key, null)
          if (field.type === "number") {
            // Store a number only when the text round-trips exactly, so
            // mid-edit states like "0." aren't rewritten to "0" under the
            // cursor (see parseComponent in config-form.tsx).
            const n = Number(raw)
            return onChange(field.key, Number.isFinite(n) && String(n) === raw.trim() ? n : raw)
          }
          onChange(field.key, raw)
        }}
      />
      <p className="max-w-prose text-xs text-white/35">{field.help}</p>
    </div>
  )
}

/**
 * The unified Advanced tree: every remaining config field, organized by
 * subsystem (Axol, Teleop, Kinematics, VR server, LeRobot robot; the Jelly
 * tree has its own Parameters tab under the Jelly scope). It
 * edits the same canonical value map as the curated tabs — one value here is
 * the source of truth for **all** operations; the server translates each key
 * to the right config path per op at start. Curated settings, cameras and
 * per-run fields are pruned server-side so every knob has exactly one home.
 */
function AdvancedPanel({
  sections,
  overrides,
  onChange,
  onReset,
}: {
  sections: AdvancedSection[]
  overrides: Record<string, FormValue>
  onChange: (key: string, value: FormValue) => void
  onReset: (key: string) => void
}) {
  const [sectionKey, setSectionKey] = useState<string | null>(null)
  const section = sections.find((s) => s.key === sectionKey) ?? sections[0]

  const [query, setQuery] = useState("")
  const q = query.trim().toLowerCase()
  const matches = useMemo(
    () =>
      q
        ? sections
            .flatMap((s) => flattenFields(s.nodes))
            .filter((f) => f.key.toLowerCase().includes(q) || f.label.toLowerCase().includes(q))
        : null,
    [q, sections]
  )

  const common = { overrides, disabled: false, onChange, onReset }
  const editedCount = Object.keys(overrides).length

  if (sections.length === 0) {
    return <p className="text-sm text-white/40">No advanced settings available.</p>
  }
  return (
    <div className="flex flex-col gap-4">
      <p className="text-xs text-white/45">
        Settings not covered by the other tabs. Each value applies to{" "}
        <span className="text-white/65">every operation</span> that uses it.
      </p>
      <div className="flex flex-wrap items-center gap-3">
        <div className="relative min-w-48 flex-1">
          <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-white/30" />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search advanced settings…"
            className="pl-9"
          />
        </div>
        {editedCount > 0 && (
          <span className="rounded-full bg-[#eff483]/15 px-2 py-0.5 font-mono text-[0.65rem] text-[#eff483]">
            {editedCount} edited
          </span>
        )}
      </div>
      {matches ? (
        <div className="flex max-w-xl flex-col gap-4">
          {matches.length === 0 ? (
            <p className="text-sm text-white/35">No matching settings.</p>
          ) : (
            matches.map((f) => <FieldRow key={f.key} field={f} showPath {...common} />)
          )}
        </div>
      ) : (
        <>
          <div className="flex flex-wrap gap-1">
            {sections.map((s) => (
              <button
                key={s.key}
                type="button"
                onClick={() => setSectionKey(s.key)}
                className={cn(
                  "rounded-md px-2.5 py-1 text-xs whitespace-nowrap transition-colors",
                  s.key === section?.key
                    ? "bg-white/[0.08] text-white"
                    : "text-white/55 hover:bg-white/[0.04] hover:text-white/80"
                )}
              >
                {s.label}
              </button>
            ))}
          </div>
          {section && <FlatSchemaForm nodes={section.nodes} {...common} />}
        </>
      )}
    </div>
  )
}
