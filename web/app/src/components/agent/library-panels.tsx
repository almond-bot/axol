import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import {
  Brain,
  ChevronDown,
  ChevronRight,
  Globe,
  Loader2,
  Map as MapIcon,
  MessageSquarePlus,
  Pencil,
  Play,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectOption } from "@/components/ui/select"
import { useToast } from "@/components/ui/toast"
import { agentApi, toolLabel, TOOL_GROUPS, type SkillInfo, type ToolInfo } from "@/lib/agent-api"
import { cn } from "@/lib/utils"
import { CodeBlock } from "./markdown"

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** Loads a list once the panel opens, with a reload for after changes. */
function useList<T>(load: () => Promise<T[]>) {
  const [items, setItems] = useState<T[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const reload = useCallback(() => {
    load()
      .then((v) => {
        setItems(v)
        setError(null)
      })
      .catch((e) => setError(errText(e)))
  }, [load])
  useEffect(() => {
    reload()
  }, [reload])
  return { items, error, reload }
}

function PanelIntro({ children }: { children: ReactNode }) {
  return <p className="text-xs leading-relaxed text-white/45">{children}</p>
}

function Empty({ icon, children }: { icon: ReactNode; children: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-2 rounded-xl border border-dashed border-white/10 px-4 py-8 text-center text-sm text-white/45">
      <span className="text-white/25">{icon}</span>
      {children}
    </div>
  )
}

function Loading({ error }: { error: string | null }) {
  if (error) return <p className="text-sm text-red-300/85">{error}</p>
  return (
    <div className="flex justify-center py-8">
      <Loader2 className="size-5 animate-spin text-white/30" />
    </div>
  )
}

function ago(seconds: number): string {
  const d = Date.now() / 1000 - seconds
  if (d < 60) return "just now"
  if (d < 3600) return `${Math.round(d / 60)} min ago`
  if (d < 86400) return `${Math.round(d / 3600)} h ago`
  return new Date(seconds * 1000).toLocaleDateString()
}

// -- skills -----------------------------------------------------------------------

function skillRecord(s: SkillInfo): string | null {
  const parts: string[] = []
  for (const mode of ["sim", "robot"] as const) {
    const runs = s.runs?.[mode] ?? 0
    if (!runs) continue
    const worked = s.worked?.[mode] ?? 0
    parts.push(`${worked} of ${runs} worked ${mode === "sim" ? "in sim" : "on the robot"}`)
  }
  return parts.length ? parts.join(", ") : null
}

export function SkillsPanel({ onAsk }: { onAsk: (text: string) => void }) {
  const toast = useToast()
  const { items, error, reload } = useList(agentApi.skills)
  const [open, setOpen] = useState<string | null>(null)
  const [code, setCode] = useState<string | null>(null)
  const [draft, setDraft] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const toggle = (name: string) => {
    if (open === name) {
      setOpen(null)
      return
    }
    setOpen(name)
    setCode(null)
    setDraft(null)
    agentApi
      .skill(name)
      .then((s) => setCode(s.code))
      .catch((e) => toast.error(errText(e)))
  }

  const save = async (name: string) => {
    if (draft === null) return
    setBusy(true)
    try {
      await agentApi.saveSkill(name, draft)
      setCode(draft)
      setDraft(null)
      reload()
      toast.success(`Saved ${name}.`)
    } catch (e) {
      toast.error(errText(e))
    } finally {
      setBusy(false)
    }
  }

  const remove = async (name: string) => {
    if (!window.confirm(`Delete the skill ${name}? The agent can't use it after this.`)) return
    try {
      await agentApi.deleteSkill(name)
      setOpen(null)
      reload()
    } catch (e) {
      toast.error(errText(e))
    }
  }

  return (
    <div className="flex flex-col gap-3">
      <PanelIntro>
        Skills are Python functions the agent writes and reuses, like &quot;pick up an item&quot; or
        &quot;tidy the table&quot;. Each one records how often it worked in sim and on the robot.
      </PanelIntro>
      {items === null ? (
        <Loading error={error} />
      ) : items.length === 0 ? (
        <Empty icon={<Sparkles className="size-6" />}>
          <p>No skills yet.</p>
          <p className="text-xs text-white/35">
            After the agent finishes a task, ask it to save what it did as a skill.
          </p>
        </Empty>
      ) : (
        <ul className="flex flex-col gap-2">
          {items.map((s) => {
            const record = skillRecord(s)
            const isOpen = open === s.name
            return (
              <li
                key={s.name}
                className="overflow-hidden rounded-xl border border-white/10 bg-white/[0.02]"
              >
                <button
                  type="button"
                  onClick={() => toggle(s.name)}
                  className="flex w-full items-start gap-2.5 px-3 py-2.5 text-left hover:bg-white/[0.02]"
                  aria-expanded={isOpen}
                >
                  {isOpen ? (
                    <ChevronDown className="mt-0.5 size-4 shrink-0 text-white/35" />
                  ) : (
                    <ChevronRight className="mt-0.5 size-4 shrink-0 text-white/35" />
                  )}
                  <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                    <span className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-[0.8rem] text-white/90">{s.name}</span>
                      {s.builtin && <Badge variant="neutral">Starter</Badge>}
                    </span>
                    <span className="text-xs text-white/50">{s.summary}</span>
                    {(record || s.lastRun) && (
                      <span className="text-[0.7rem] text-white/35">
                        {record}
                        {record && s.lastRun ? ". " : ""}
                        {s.lastRun &&
                          `Last run ${ago(s.lastRun.at)}${s.lastRun.ok ? "" : ", failed"}`}
                      </span>
                    )}
                  </div>
                </button>
                {isOpen && (
                  <div className="flex flex-col gap-2 border-t border-white/5 p-3">
                    {code === null ? (
                      <Loading error={null} />
                    ) : draft !== null ? (
                      <textarea
                        value={draft}
                        onChange={(e) => setDraft(e.target.value)}
                        spellCheck={false}
                        className="min-h-64 w-full rounded-lg border border-white/10 bg-black/40 p-3 font-mono text-[0.78rem] leading-relaxed text-white/85 outline-none focus:border-white/25"
                        aria-label={`Code of ${s.name}`}
                      />
                    ) : (
                      <CodeBlock text={code} className="max-h-80" />
                    )}
                    <div className="flex flex-wrap gap-2">
                      {draft !== null ? (
                        <>
                          <Button size="sm" onClick={() => void save(s.name)} disabled={busy}>
                            {busy && <Loader2 className="animate-spin" />}
                            Save skill
                          </Button>
                          <Button size="sm" variant="ghost" onClick={() => setDraft(null)}>
                            Cancel
                          </Button>
                        </>
                      ) : (
                        <>
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => onAsk(`Run the ${s.name} skill.`)}
                          >
                            <Play />
                            Ask to run
                          </Button>
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() => setDraft(code ?? "")}
                            disabled={code === null}
                          >
                            <Pencil />
                            Edit
                          </Button>
                          {!s.builtin && (
                            <Button
                              size="sm"
                              variant="ghost"
                              className="ml-auto text-red-300"
                              onClick={() => void remove(s.name)}
                            >
                              <Trash2 />
                              Delete
                            </Button>
                          )}
                        </>
                      )}
                    </div>
                  </div>
                )}
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

// -- worlds -----------------------------------------------------------------------

const SOURCE_LABEL = (source: string) =>
  source === "builtin" ? "Built in" : source.startsWith("map:") ? "From a map" : "Saved"

export function WorldsPanel({
  current,
  onLoaded,
  onAsk,
}: {
  current: string | null
  onLoaded: () => void
  onAsk: (text: string) => void
}) {
  const toast = useToast()
  const { items, error, reload } = useList(agentApi.worlds)
  const [maps, setMaps] = useState<string[] | null>(null)
  const [map, setMap] = useState("")
  const [busy, setBusy] = useState<string | null>(null)

  useEffect(() => {
    agentApi
      .maps()
      .then((m) => {
        setMaps(m.maps)
        setMap((v) => v || m.maps[0] || "")
      })
      .catch(() => setMaps([]))
  }, [])

  const run = async (label: string, fn: () => Promise<unknown>, done?: string) => {
    setBusy(label)
    try {
      await fn()
      reload()
      if (done) toast.success(done)
    } catch (e) {
      toast.error(errText(e))
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <PanelIntro>
        A world is the room the simulator puts Axol in: walls, furniture and items. Load one here,
        or ask the agent to build or change one.
      </PanelIntro>
      {items === null ? (
        <Loading error={error} />
      ) : (
        <ul className="flex flex-col gap-2">
          {items.map((w) => (
            <li
              key={w.name}
              className={cn(
                "flex items-start gap-3 rounded-xl border bg-white/[0.02] px-3 py-2.5",
                current === w.name ? "border-[#eff483]/35" : "border-white/10"
              )}
            >
              <Globe className="mt-0.5 size-4 shrink-0 text-white/35" />
              <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-[0.8rem] text-white/90">{w.name}</span>
                  <Badge variant="neutral">{SOURCE_LABEL(w.source)}</Badge>
                  {current === w.name && <Badge variant="success">Loaded</Badge>}
                </div>
                {w.description && <span className="text-xs text-white/50">{w.description}</span>}
              </div>
              <div className="flex shrink-0 gap-1">
                <Button
                  size="sm"
                  variant="outline"
                  disabled={busy !== null || current === w.name}
                  onClick={() =>
                    void run(`load:${w.name}`, async () => {
                      await agentApi.loadWorld(w.name)
                      onLoaded()
                    })
                  }
                >
                  {busy === `load:${w.name}` ? <Loader2 className="animate-spin" /> : null}
                  Load
                </Button>
                {w.source !== "builtin" && (
                  <Button
                    size="icon"
                    variant="ghost"
                    className="size-8 text-white/40 hover:text-red-300"
                    aria-label={`Delete ${w.name}`}
                    title="Delete this world"
                    disabled={busy !== null}
                    onClick={() => {
                      if (window.confirm(`Delete the world ${w.name}?`))
                        void run("delete", () => agentApi.deleteWorld(w.name))
                    }}
                  >
                    <Trash2 />
                  </Button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}

      <div className="flex flex-col gap-3 rounded-xl border border-white/10 bg-white/[0.02] p-3">
        <div className="flex items-center gap-2">
          <MapIcon className="size-4 text-white/45" />
          <span className="text-sm font-medium text-white/85">Build from a map</span>
        </div>
        <p className="text-xs text-white/45">
          Turn a lidar map of a real space into a world, so the agent can practice there first. Make
          a map with <span className="font-medium text-white/70">Save map</span> on the Sensors
          page.
        </p>
        {maps === null ? (
          <Loading error={null} />
        ) : maps.length === 0 ? (
          <p className="text-xs text-white/35">This robot has no saved maps.</p>
        ) : (
          <div className="flex flex-wrap gap-2">
            <Select
              value={map}
              onChange={(e) => setMap(e.target.value)}
              className="w-48"
              aria-label="Map"
            >
              {maps.map((m) => (
                <SelectOption key={m} value={m} />
              ))}
            </Select>
            <Button
              size="sm"
              className="h-9"
              disabled={!map || busy !== null}
              onClick={() =>
                void run("map", async () => {
                  const r = await agentApi.worldFromMap(map)
                  toast.success(`Built ${r.world} with ${r.blocks} blocks.`)
                })
              }
            >
              {busy === "map" && <Loader2 className="animate-spin" />}
              Build world
            </Button>
            <Button
              size="sm"
              variant="ghost"
              className="h-9"
              onClick={() =>
                onAsk(
                  `Build a world from the map ${map}, load it and add a table with a few items to pick up.`
                )
              }
              disabled={!map}
            >
              <MessageSquarePlus />
              Ask the agent
            </Button>
          </div>
        )}
      </div>
    </div>
  )
}

// -- memory -----------------------------------------------------------------------

export function MemoryPanel() {
  const toast = useToast()
  const { items, error, reload } = useList(agentApi.memory)
  const [open, setOpen] = useState<string | null>(null)
  const [text, setText] = useState<string | null>(null)

  const toggle = (path: string) => {
    if (open === path) {
      setOpen(null)
      return
    }
    setOpen(path)
    setText(null)
    agentApi
      .memoryFile(path)
      .then((f) => setText(f.text))
      .catch((e) => toast.error(errText(e)))
  }

  return (
    <div className="flex flex-col gap-3">
      <PanelIntro>
        The agent keeps notes here between chats: what works on this robot, where things are, what
        you prefer. Delete a note to make it forget.
      </PanelIntro>
      {items === null ? (
        <Loading error={error} />
      ) : items.length === 0 ? (
        <Empty icon={<Brain className="size-6" />}>
          <p>No notes yet.</p>
          <p className="text-xs text-white/35">
            The agent writes notes as it learns about your robot.
          </p>
        </Empty>
      ) : (
        <ul className="flex flex-col gap-2">
          {items.map((f) => (
            <li
              key={f.path}
              className="overflow-hidden rounded-xl border border-white/10 bg-white/[0.02]"
            >
              <div className="flex items-center gap-2 pr-2">
                <button
                  type="button"
                  onClick={() => toggle(f.path)}
                  className="flex min-w-0 flex-1 items-center gap-2 px-3 py-2 text-left hover:bg-white/[0.02]"
                  aria-expanded={open === f.path}
                >
                  {open === f.path ? (
                    <ChevronDown className="size-4 shrink-0 text-white/35" />
                  ) : (
                    <ChevronRight className="size-4 shrink-0 text-white/35" />
                  )}
                  <span className="truncate font-mono text-[0.78rem] text-white/85">
                    {f.path.replace(/^\/memories\//, "")}
                  </span>
                  <span className="ml-auto shrink-0 text-[0.7rem] text-white/35">
                    {ago(f.modified)}
                  </span>
                </button>
                <Button
                  size="icon"
                  variant="ghost"
                  className="size-7 text-white/35 hover:text-red-300"
                  aria-label={`Delete ${f.path}`}
                  title="Delete this note"
                  onClick={() => {
                    if (!window.confirm("Delete this note?")) return
                    agentApi
                      .deleteMemory(f.path)
                      .then(() => {
                        setOpen(null)
                        reload()
                      })
                      .catch((e) => toast.error(errText(e)))
                  }}
                >
                  <Trash2 />
                </Button>
              </div>
              {open === f.path && (
                <div className="border-t border-white/5 p-3">
                  {text === null ? (
                    <Loading error={null} />
                  ) : (
                    <pre className="max-h-80 overflow-auto font-mono text-[0.75rem] leading-relaxed whitespace-pre-wrap text-white/70">
                      {text}
                    </pre>
                  )}
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

// -- tools ------------------------------------------------------------------------

const EFFECT_LABEL: Record<string, { text: string; variant: "neutral" | "warning" | "default" }> = {
  read: { text: "Reads", variant: "neutral" },
  sim: { text: "Sim only", variant: "neutral" },
  data: { text: "Saves notes", variant: "neutral" },
  act: { text: "Moves", variant: "warning" },
  config: { text: "Changes setup", variant: "warning" },
  code: { text: "Runs code", variant: "warning" },
}

export function ToolsPanel({
  tools,
  pluginErrors,
}: {
  tools: ToolInfo[] | null
  pluginErrors: { source: string; error: string }[]
}) {
  const [query, setQuery] = useState("")
  const groups = useMemo(() => {
    if (!tools) return []
    const q = query.trim().toLowerCase()
    const match = (t: ToolInfo) =>
      !q ||
      t.name.includes(q) ||
      t.description.toLowerCase().includes(q) ||
      toolLabel(t.name).toLowerCase().includes(q)
    const byGroup = new Map<string, ToolInfo[]>()
    for (const t of tools.filter(match)) {
      const list = byGroup.get(t.group) ?? []
      list.push(t)
      byGroup.set(t.group, list)
    }
    const order = Object.keys(TOOL_GROUPS)
    return [...byGroup.entries()].sort(
      ([a], [b]) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99)
    )
  }, [tools, query])

  return (
    <div className="flex flex-col gap-3">
      <PanelIntro>
        These are the tools the agent can use. On the robot, it asks before it uses one marked{" "}
        <span className="text-amber-200/80">Moves</span>,{" "}
        <span className="text-amber-200/80">Changes setup</span> or{" "}
        <span className="text-amber-200/80">Runs code</span>. Add your own tools with a plugin.
      </PanelIntro>
      {pluginErrors.map((p) => (
        <p
          key={p.source}
          className="rounded-lg border border-red-400/25 bg-red-400/[0.06] px-3 py-2 text-xs text-red-200"
        >
          {p.source} didn&apos;t load: {p.error}
        </p>
      ))}
      <div className="relative">
        <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-white/30" />
        <Input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search tools"
          className="pl-9"
          aria-label="Search tools"
        />
      </div>
      {tools === null ? (
        <Loading error={null} />
      ) : (
        groups.map(([group, list]) => (
          <section key={group} className="flex flex-col gap-1.5">
            <h3 className="px-1 font-mono text-[0.65rem] tracking-widest text-white/35 uppercase">
              {TOOL_GROUPS[group] ?? group}
            </h3>
            <ul className="flex flex-col divide-y divide-white/5 overflow-hidden rounded-xl border border-white/10 bg-white/[0.02]">
              {list.map((t) => {
                const effect = EFFECT_LABEL[t.effect] ?? {
                  text: t.effect,
                  variant: "neutral" as const,
                }
                return (
                  <li key={t.name} className="flex flex-col gap-1 px-3 py-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[0.8rem] font-medium text-white/85">
                        {toolLabel(t.name)}
                      </span>
                      <span className="font-mono text-[0.7rem] text-white/35">{t.name}</span>
                      <span className="ml-auto flex gap-1">
                        {t.modes.length === 1 && t.modes[0] === "sim" && t.effect !== "sim" && (
                          <Badge variant="neutral">Sim only</Badge>
                        )}
                        {t.external && <Badge variant="neutral">Other service</Badge>}
                        <Badge variant={effect.variant}>{effect.text}</Badge>
                      </span>
                    </div>
                    <p className="line-clamp-2 text-xs text-white/45" title={t.description}>
                      {t.description}
                    </p>
                  </li>
                )
              })}
            </ul>
          </section>
        ))
      )}
    </div>
  )
}
