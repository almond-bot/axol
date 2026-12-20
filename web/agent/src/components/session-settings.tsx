import { useMemo, useState } from "react"
import { ChevronDown, Minus, Plus, SlidersHorizontal } from "lucide-react"
import {
  formatSettingValue,
  nextSettingValue,
  useAxolSettings,
  type AxolSettingDef,
  type AxolSettingValue,
} from "@/lib/axol-link"
import { Button } from "@/components/ui/button"
import { Switch } from "@/components/ui/switch"
import { groupSettings, loadOpen, loadTab, saveOpen, saveTab } from "@/lib/session-settings"
import { cn } from "@/lib/utils"

/**
 * Live session settings for the running operation, on the control panel.
 *
 * The same knobs the in-headset HUD exposes (box mode, re-engage behaviour,
 * grip force, reach scale, arm speed, …), rendered generically from the
 * schema the teleop server publishes over its WebSocket (`settings`
 * messages) and changed with `set` messages on the same socket — so an
 * operator at the desk and one in the headset see one shared state. Renders
 * nothing until the server announces its settings (an older operation has
 * none).
 *
 * To keep it small, the card starts folded to its header (the viewer's
 * choice is remembered), shows one group at a time behind tabs, puts each
 * setting's help in its tooltip, and hides a setting while the toggle it
 * `requires` is off (the box settings while Box mode is off).
 *
 * `embedded` drops the fold and its header, for a popover that already
 * says what it is (Teleop's **Session settings** button). It then says
 * when the settings haven't arrived yet.
 *
 * `socket` is the open VR-server connection — the camera-feed card's (see
 * its `onSocket`), or the panel's own when no feeds are shown (sim,
 * arms-off; see `useVrSocket`) — null while disconnected.
 */
export function SessionSettings({
  socket,
  embedded = false,
  show,
}: {
  socket: WebSocket | null
  embedded?: boolean
  /** Which announced settings to offer; all of them when left out. */
  show?: (def: AxolSettingDef) => boolean
}) {
  // useAxolSettings wants a ref; a fresh object per socket re-runs its
  // subscription effect on every (re)connect.
  const socketRef = useMemo(() => ({ current: socket }), [socket])
  const { settings, setSetting } = useAxolSettings(socketRef, socket !== null)
  const [open, setOpen] = useState(loadOpen)
  const [tab, setTab] = useState(loadTab)

  const groups = useMemo(
    () =>
      settings
        ? groupSettings(show ? settings.schema.filter(show) : settings.schema, settings.values)
        : [],
    [settings, show]
  )
  if (!settings || groups.length === 0)
    return embedded ? (
      <p className="px-1 py-2 text-xs text-white/50">
        {socket ? "Waiting for the session settings…" : "Connecting to the robot…"}
      </p>
    ) : null
  const current = groups.find((g) => g.name === tab) ?? groups[0]

  const toggle = () => {
    setOpen(!open)
    saveOpen(!open)
  }

  const body = (
    <div
      className={cn("flex flex-col gap-1", !embedded && "border-t border-white/5 px-3 pt-2 pb-1")}
    >
      {groups.length > 1 && (
        <div role="tablist" className="flex flex-wrap gap-1">
          {groups.map((g) => (
            <button
              key={g.name}
              type="button"
              role="tab"
              aria-selected={g === current}
              onClick={() => {
                setTab(g.name)
                saveTab(g.name)
              }}
              className={cn(
                "rounded-md px-2.5 py-1 text-xs transition-colors",
                g === current
                  ? "bg-white/10 text-white/90"
                  : "text-white/50 hover:bg-white/[0.06] hover:text-white/80"
              )}
            >
              {g.name}
            </button>
          ))}
        </div>
      )}
      <div className={cn("grid grid-cols-1 gap-x-6", !embedded && "xl:grid-cols-2")}>
        {current.defs.map((def) => (
          <SettingRow
            key={def.key}
            def={def}
            value={settings.values[def.key]}
            onChange={(v) => setSetting(def.key, v)}
          />
        ))}
      </div>
    </div>
  )
  if (embedded) return body

  return (
    <div className="flex flex-col rounded-lg border border-white/10 bg-white/[0.02]">
      <button
        type="button"
        onClick={toggle}
        aria-expanded={open}
        className="flex items-center justify-between gap-2 px-3 py-2 text-left"
      >
        <span className="flex items-center gap-2">
          <SlidersHorizontal className="size-3.5 text-white/40" />
          <span className="font-mono text-xs tracking-widest text-white/60 uppercase">
            Session settings
          </span>
        </span>
        <span className="flex items-center gap-2 text-xs text-white/40">
          {!open && (
            <span className="hidden sm:inline">{groups.map((g) => g.name).join(" · ")}</span>
          )}
          <ChevronDown className={cn("size-4 transition-transform", open && "rotate-180")} />
        </span>
      </button>
      {open && body}
    </div>
  )
}

function SettingRow({
  def,
  value,
  onChange,
}: {
  def: AxolSettingDef
  value: AxolSettingValue | undefined
  onChange: (v: AxolSettingValue) => void
}) {
  return (
    <div
      className="flex items-center justify-between gap-4 border-b border-white/5 py-1.5 last:border-b-0"
      title={def.help}
    >
      <div className="min-w-0 truncate text-sm text-white/85">{def.label}</div>
      {def.type === "boolean" ? (
        <Switch checked={value === true} onChange={(v) => onChange(v)} aria-label={def.label} />
      ) : def.type === "select" ? (
        <div className="flex shrink-0 overflow-hidden rounded-md border border-white/10">
          {def.options.map((opt) => (
            <button
              key={opt}
              type="button"
              onClick={() => onChange(opt)}
              className={cn(
                "px-2.5 py-1 font-mono text-xs transition-colors",
                value === opt
                  ? "bg-[#eff483]/80 text-[#121212]"
                  : "text-white/60 hover:bg-white/[0.06] hover:text-white/90"
              )}
            >
              {opt}
            </button>
          ))}
        </div>
      ) : (
        <div className="flex shrink-0 items-center gap-1">
          <Button
            variant="outline"
            size="icon"
            className="size-7"
            aria-label={`${def.label} down`}
            disabled={nextSettingValue(def, value, -1) === undefined}
            onClick={() => {
              const next = nextSettingValue(def, value, -1)
              if (next !== undefined) onChange(next)
            }}
          >
            <Minus />
          </Button>
          <span className="w-20 text-center font-mono text-xs text-white/80 tabular-nums">
            {formatSettingValue(def, value)}
          </span>
          <Button
            variant="outline"
            size="icon"
            className="size-7"
            aria-label={`${def.label} up`}
            disabled={nextSettingValue(def, value, 1) === undefined}
            onClick={() => {
              const next = nextSettingValue(def, value, 1)
              if (next !== undefined) onChange(next)
            }}
          >
            <Plus />
          </Button>
        </div>
      )}
    </div>
  )
}
