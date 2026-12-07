import { useCallback, useEffect, useState, type ReactNode } from "react"
import {
  CheckCircle2,
  ExternalLink,
  Globe,
  Loader2,
  Package,
  Plug,
  Printer,
  Plus,
  Trash2,
  XCircle,
} from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Switch } from "@/components/ui/switch"
import { useToast } from "@/components/ui/toast"
import { agentApi, type ConnectorInfo, type Parcel } from "@/lib/agent-api"
import { cn } from "@/lib/utils"

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e))

type Kind = ConnectorInfo["kind"]

const KINDS: Record<Kind, { label: string; add: string; icon: typeof Printer; hint: string }> = {
  bambu: {
    label: "Bambu Lab printer",
    add: "Add a Bambu Lab printer",
    icon: Printer,
    hint: "The agent can check a print and pause, resume or stop it. Turn on LAN mode on the printer first.",
  },
  http: {
    label: "Web service",
    add: "Add a web service",
    icon: Globe,
    hint: "Any HTTP API: a smart home hub, a warehouse system, a parcel locker. The agent reads it, and asks before it sends anything.",
  },
  mcp: {
    label: "MCP server",
    add: "Add an MCP server",
    icon: Plug,
    hint: "A Model Context Protocol server. Its tools show up for the agent next to the robot's tools.",
  },
}

/** Key/value pairs as `Name: value` lines, for headers and environment variables. */
const pairsToText = (v: unknown) =>
  Object.entries((v as Record<string, string>) ?? {})
    .map(([k, val]) => `${k}: ${val}`)
    .join("\n")

const textToPairs = (text: string): Record<string, string> => {
  const out: Record<string, string> = {}
  for (const line of text.split("\n")) {
    const i = line.indexOf(":")
    if (i <= 0) continue
    out[line.slice(0, i).trim()] = line.slice(i + 1).trim()
  }
  return out
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <Label className="text-xs text-white/70">{label}</Label>
      {children}
      {hint && <p className="text-[0.7rem] text-white/35">{hint}</p>}
    </div>
  )
}

const textareaClass =
  "min-h-16 w-full rounded-md border border-input bg-white/[0.02] px-3 py-2 font-mono text-xs text-foreground outline-none focus-visible:border-ring/70 focus-visible:ring-2 focus-visible:ring-ring/30"

interface Draft {
  id: string
  kind: Kind
  name: string
  enabled: boolean
  s: Record<string, string>
  isNew: boolean
}

function toDraft(c: ConnectorInfo): Draft {
  const s = c.settings
  return {
    id: c.id,
    kind: c.kind,
    name: c.name,
    enabled: c.enabled,
    isNew: false,
    s: {
      host: String(s.host ?? ""),
      serial: String(s.serial ?? ""),
      accessCode: String(s.accessCode ?? ""),
      baseUrl: String(s.baseUrl ?? ""),
      description: String(s.description ?? ""),
      headers: pairsToText(s.headers),
      command: String(s.command ?? ""),
      args: Array.isArray(s.args) ? (s.args as string[]).join("\n") : "",
      env: pairsToText(s.env),
      url: String(s.url ?? ""),
    },
  }
}

function fromDraft(d: Draft): Omit<ConnectorInfo, "status"> {
  const s = d.s
  let settings: Record<string, unknown>
  if (d.kind === "bambu")
    settings = { host: s.host.trim(), serial: s.serial.trim(), accessCode: s.accessCode.trim() }
  else if (d.kind === "http")
    settings = {
      baseUrl: s.baseUrl.trim(),
      description: s.description.trim(),
      headers: textToPairs(s.headers),
    }
  else
    settings = s.url.trim()
      ? { url: s.url.trim(), headers: textToPairs(s.headers) }
      : {
          command: s.command.trim(),
          args: s.args
            .split("\n")
            .map((a) => a.trim())
            .filter(Boolean),
          env: textToPairs(s.env),
        }
  return { id: d.id.trim(), kind: d.kind, name: d.name.trim(), enabled: d.enabled, settings }
}

function ConnectorForm({
  draft,
  onChange,
  onSave,
  onCancel,
  busy,
}: {
  draft: Draft
  onChange: (d: Draft) => void
  onSave: () => void
  onCancel: () => void
  busy: boolean
}) {
  const set = (key: string, value: string) =>
    onChange({ ...draft, s: { ...draft.s, [key]: value } })
  const input = (key: string, placeholder: string, type = "text") => (
    <Input
      value={draft.s[key] ?? ""}
      onChange={(e) => set(key, e.target.value)}
      placeholder={placeholder}
      type={type}
      autoComplete="off"
      spellCheck={false}
    />
  )
  return (
    <div className="flex flex-col gap-3 border-t border-white/5 p-3">
      <div className="grid gap-3 sm:grid-cols-2">
        <Field label="Name">
          <Input
            value={draft.name}
            onChange={(e) => onChange({ ...draft, name: e.target.value })}
            placeholder="Workshop printer"
          />
        </Field>
        <Field label="ID" hint="Used in tool names. Lowercase letters, digits and _.">
          <Input
            value={draft.id}
            disabled={!draft.isNew}
            onChange={(e) =>
              onChange({ ...draft, id: e.target.value.toLowerCase().replace(/[^a-z0-9_]/g, "_") })
            }
            placeholder="printer"
            className="font-mono"
          />
        </Field>
      </div>
      {draft.kind === "bambu" && (
        <div className="grid gap-3 sm:grid-cols-3">
          <Field label="IP address">{input("host", "192.168.1.50")}</Field>
          <Field label="Serial number">{input("serial", "01S00A000000000")}</Field>
          <Field label="Access code" hint="On the printer: Settings, then LAN only.">
            {input("accessCode", "12345678", "password")}
          </Field>
        </div>
      )}
      {draft.kind === "http" && (
        <>
          <Field label="Base URL" hint="The agent can only reach paths under this address.">
            {input("baseUrl", "https://hub.local/api")}
          </Field>
          <Field label="What it is" hint="One line that tells the agent what this service does.">
            {input("description", "Home Assistant: lights and the garage door")}
          </Field>
          <Field label="Headers" hint="One per line, like Authorization: Bearer abc123.">
            <textarea
              className={textareaClass}
              value={draft.s.headers}
              onChange={(e) => set("headers", e.target.value)}
              spellCheck={false}
            />
          </Field>
        </>
      )}
      {draft.kind === "mcp" && (
        <>
          <Field
            label="Command"
            hint="Starts the server on the robot's computer. Leave empty to use a URL."
          >
            {input("command", "npx")}
          </Field>
          {!draft.s.url.trim() && (
            <div className="grid gap-3 sm:grid-cols-2">
              <Field label="Arguments" hint="One per line.">
                <textarea
                  className={textareaClass}
                  value={draft.s.args}
                  onChange={(e) => set("args", e.target.value)}
                  placeholder={"-y\n@modelcontextprotocol/server-filesystem\n/home/axol/shared"}
                  spellCheck={false}
                />
              </Field>
              <Field label="Environment" hint="One per line, like API_KEY: abc123.">
                <textarea
                  className={textareaClass}
                  value={draft.s.env}
                  onChange={(e) => set("env", e.target.value)}
                  spellCheck={false}
                />
              </Field>
            </div>
          )}
          {!draft.s.command.trim() && (
            <>
              <Field label="URL" hint="A server that speaks MCP over HTTP.">
                {input("url", "https://example.com/mcp")}
              </Field>
              <Field label="Headers" hint="One per line, like Authorization: Bearer abc123.">
                <textarea
                  className={textareaClass}
                  value={draft.s.headers}
                  onChange={(e) => set("headers", e.target.value)}
                  spellCheck={false}
                />
              </Field>
            </>
          )}
        </>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <Button size="sm" onClick={onSave} disabled={busy || !draft.id.trim()}>
          {busy && <Loader2 className="animate-spin" />}
          {draft.isNew ? "Add service" : "Save changes"}
        </Button>
        <Button size="sm" variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
      </div>
    </div>
  )
}

function StatusLine({ status }: { status: ConnectorInfo["status"] }) {
  if (!status) return null
  return (
    <span
      className={cn(
        "flex items-center gap-1 text-[0.7rem]",
        status.ok ? "text-emerald-300/80" : "text-red-300/85"
      )}
    >
      {status.ok ? <CheckCircle2 className="size-3" /> : <XCircle className="size-3" />}
      <span className="line-clamp-1">{status.message}</span>
    </span>
  )
}

export function ServicesPanel({ onChanged }: { onChanged: () => void }) {
  const toast = useToast()
  const [connectors, setConnectors] = useState<ConnectorInfo[] | null>(null)
  const [tracking, setTracking] = useState({ url: "", headers: "" })
  const [parcels, setParcels] = useState<Parcel[]>([])
  const [draft, setDraft] = useState<Draft | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const reload = useCallback(() => {
    agentApi
      .connectors()
      .then((r) => {
        setConnectors(r.connectors)
        setTracking({ url: r.parcels.providerUrl, headers: pairsToText(r.parcels.providerHeaders) })
        setError(null)
      })
      .catch((e) => setError(errText(e)))
    agentApi
      .parcels()
      .then(setParcels)
      .catch(() => setParcels([]))
  }, [])
  useEffect(() => {
    reload()
  }, [reload])

  const run = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(label)
    try {
      await fn()
      reload()
      onChanged()
      return true
    } catch (e) {
      toast.error(errText(e))
      return false
    } finally {
      setBusy(null)
    }
  }

  const add = (kind: Kind) => {
    const taken = new Set(connectors?.map((c) => c.id))
    const stem = kind === "bambu" ? "printer" : kind === "http" ? "service" : "mcp"
    let id = stem
    for (let i = 2; taken.has(id); i++) id = `${stem}${i}`
    setDraft({
      id,
      kind,
      name: "",
      enabled: true,
      isNew: true,
      s: {
        host: "",
        serial: "",
        accessCode: "",
        baseUrl: "",
        description: "",
        headers: "",
        command: "",
        args: "",
        env: "",
        url: "",
      },
    })
  }

  const test = async (id: string) => {
    setBusy(`test:${id}`)
    try {
      const r = await agentApi.testConnector(id)
      if (r.ok) toast.success(r.message)
      else toast.error(r.message)
      reload()
    } catch (e) {
      toast.error(errText(e))
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <p className="text-xs leading-relaxed text-white/45">
        Connect the services around your robot so the agent can work with them: printers, web APIs
        and MCP servers. Keys and access codes stay on the robot&apos;s computer.
      </p>

      {error && <p className="text-sm text-red-300/85">{error}</p>}
      {connectors === null && !error && (
        <div className="flex justify-center py-6">
          <Loader2 className="size-5 animate-spin text-white/30" />
        </div>
      )}

      {connectors && (
        <ul className="flex flex-col gap-2">
          {connectors.map((c) => {
            const meta = KINDS[c.kind]
            const Icon = meta.icon
            const editing = draft && !draft.isNew && draft.id === c.id
            return (
              <li
                key={c.id}
                className="overflow-hidden rounded-xl border border-white/10 bg-white/[0.02]"
              >
                <div className="flex items-center gap-3 px-3 py-2.5">
                  <Icon className="size-4 shrink-0 text-white/45" />
                  <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm text-white/90">{c.name || c.id}</span>
                      <span className="font-mono text-[0.7rem] text-white/35">{c.id}</span>
                      {!c.enabled && <Badge variant="neutral">Off</Badge>}
                    </div>
                    <span className="text-[0.7rem] text-white/40">{meta.label}</span>
                    <StatusLine status={c.status} />
                  </div>
                  <Switch
                    checked={c.enabled}
                    aria-label={c.enabled ? "Turn off" : "Turn on"}
                    onChange={(v) =>
                      void run(`toggle:${c.id}`, () => agentApi.saveConnector({ ...c, enabled: v }))
                    }
                  />
                </div>
                {editing ? (
                  <ConnectorForm
                    draft={draft}
                    onChange={setDraft}
                    busy={busy === "save"}
                    onCancel={() => setDraft(null)}
                    onSave={() =>
                      void run("save", () => agentApi.saveConnector(fromDraft(draft))).then(
                        (ok) => ok && setDraft(null)
                      )
                    }
                  />
                ) : (
                  <div className="flex flex-wrap gap-1 border-t border-white/5 px-2 py-1.5">
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => void test(c.id)}
                      disabled={busy !== null}
                    >
                      {busy === `test:${c.id}` && <Loader2 className="animate-spin" />}
                      Test connection
                    </Button>
                    <Button size="sm" variant="ghost" onClick={() => setDraft(toDraft(c))}>
                      Edit
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      className="ml-auto text-white/45 hover:text-red-300"
                      onClick={() => {
                        if (window.confirm(`Remove ${c.name || c.id}? The agent loses its tools.`))
                          void run("remove", () => agentApi.deleteConnector(c.id))
                      }}
                    >
                      <Trash2 />
                      Remove
                    </Button>
                  </div>
                )}
              </li>
            )
          })}
        </ul>
      )}

      {draft?.isNew ? (
        <div className="overflow-hidden rounded-xl border border-[#eff483]/25 bg-white/[0.02]">
          <div className="flex items-start gap-3 px-3 pt-3">
            {(() => {
              const Icon = KINDS[draft.kind].icon
              return <Icon className="mt-0.5 size-4 shrink-0 text-[#eff483]" />
            })()}
            <div className="flex flex-col gap-0.5">
              <span className="text-sm font-medium text-white/90">{KINDS[draft.kind].add}</span>
              <span className="text-xs text-white/45">{KINDS[draft.kind].hint}</span>
            </div>
          </div>
          <ConnectorForm
            draft={draft}
            onChange={setDraft}
            busy={busy === "save"}
            onCancel={() => setDraft(null)}
            onSave={() =>
              void run("save", () => agentApi.saveConnector(fromDraft(draft))).then(
                (ok) => ok && setDraft(null)
              )
            }
          />
        </div>
      ) : (
        <div className="flex flex-wrap gap-2">
          {(Object.keys(KINDS) as Kind[]).map((k) => {
            const Icon = KINDS[k].icon
            return (
              <Button
                key={k}
                size="sm"
                variant="outline"
                onClick={() => add(k)}
                title={KINDS[k].hint}
              >
                <Plus />
                <Icon />
                {KINDS[k].label}
              </Button>
            )
          })}
        </div>
      )}

      <section className="flex flex-col gap-3 rounded-xl border border-white/10 bg-white/[0.02] p-3">
        <div className="flex items-center gap-2">
          <Package className="size-4 text-white/45" />
          <span className="text-sm font-medium text-white/85">Parcels</span>
        </div>
        <p className="text-xs text-white/45">
          The agent keeps a log of parcels: what came in, where it put them, and their tracking
          links. Tell it a tracking number, or ask it what arrived today.
        </p>
        {parcels.length > 0 ? (
          <ul className="flex flex-col divide-y divide-white/5 overflow-hidden rounded-lg border border-white/10">
            {parcels.map((p) => (
              <li key={p.id} className="flex items-start gap-2 px-3 py-2">
                <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-[0.75rem] text-white/85">{p.tracking}</span>
                    {p.carrier && <Badge variant="neutral">{p.carrier}</Badge>}
                    {p.status && (
                      <Badge
                        variant={
                          p.status === "stored" || p.status === "picked_up" ? "success" : "neutral"
                        }
                      >
                        {p.status.replace("_", " ")}
                      </Badge>
                    )}
                  </div>
                  {(p.description || p.location) && (
                    <span className="text-xs text-white/50">
                      {p.description}
                      {p.description && p.location ? ". " : ""}
                      {p.location && `At ${p.location}`}
                    </span>
                  )}
                </div>
                {p.trackingUrl && (
                  <a
                    href={p.trackingUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="flex size-7 items-center justify-center rounded-md text-white/40 hover:bg-white/[0.06] hover:text-white"
                    aria-label="Open tracking page"
                    title="Open the carrier's tracking page"
                  >
                    <ExternalLink className="size-3.5" />
                  </a>
                )}
                <button
                  type="button"
                  className="flex size-7 items-center justify-center rounded-md text-white/30 hover:bg-white/[0.06] hover:text-red-300"
                  aria-label={`Remove ${p.tracking}`}
                  title="Remove from the log"
                  onClick={() => void run(`parcel:${p.id}`, () => agentApi.deleteParcel(p.id))}
                >
                  <Trash2 className="size-3.5" />
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-xs text-white/35">No parcels logged.</p>
        )}
        <details className="group">
          <summary className="cursor-pointer text-xs text-white/55 select-none hover:text-white/80">
            Tracking service
          </summary>
          <div className="mt-3 flex flex-col gap-3">
            <Field
              label="Status URL"
              hint="Optional. A tracking API the agent calls for live status. Write {tracking} and {carrier} where they go."
            >
              <Input
                value={tracking.url}
                onChange={(e) => setTracking((t) => ({ ...t, url: e.target.value }))}
                placeholder="https://api.example.com/track?number={tracking}&carrier={carrier}"
                spellCheck={false}
              />
            </Field>
            <Field label="Headers" hint="One per line, like Authorization: Bearer abc123.">
              <textarea
                className={textareaClass}
                value={tracking.headers}
                onChange={(e) => setTracking((t) => ({ ...t, headers: e.target.value }))}
                spellCheck={false}
              />
            </Field>
            <div>
              <Button
                size="sm"
                variant="outline"
                disabled={busy !== null}
                onClick={() =>
                  void run("tracking", () =>
                    agentApi.saveParcelSettings({
                      providerUrl: tracking.url.trim(),
                      providerHeaders: textToPairs(tracking.headers),
                    })
                  ).then((ok) => ok && toast.success("Saved the tracking service."))
                }
              >
                {busy === "tracking" && <Loader2 className="animate-spin" />}
                Save tracking service
              </Button>
            </div>
          </div>
        </details>
      </section>
    </div>
  )
}
