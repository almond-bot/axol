import { useState, type ReactNode } from "react"
import { CheckCircle2, KeyRound, Loader2, XCircle } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectOption } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { useToast } from "@/components/ui/toast"
import {
  agentApi,
  MODEL_LABELS,
  type AgentStatus,
  type ChatState,
  type SimConfig,
} from "@/lib/agent-api"
import { cn } from "@/lib/utils"

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e))

const EFFORT_LABELS: Record<string, string> = {
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra high",
  max: "Max",
}

const ROBOT_LABELS: Record<SimConfig["model"], string> = {
  mobile: "Axol on Jelly Mobile",
  ox_cart: "Axol on Ox Cart",
  owl: "Axol on Owl Mount",
  standalone: "Axol (standalone)",
  classic: "Axol (classic)",
}

function Row({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <Label className="text-xs text-white/70">{label}</Label>
      {children}
      {hint && <p className="text-[0.7rem] leading-relaxed text-white/35">{hint}</p>}
    </div>
  )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-3 rounded-xl border border-white/10 bg-white/[0.02] p-3">
      <h3 className="text-sm font-medium text-white/85">{title}</h3>
      {children}
    </section>
  )
}

/** Where the agent gets its Claude access. Shown in Settings, and on an
 *  empty chat until a key works. */
export function ClaudeKeyForm({
  status,
  onChanged,
  compact = false,
}: {
  status: AgentStatus["key"]
  onChanged: () => void
  compact?: boolean
}) {
  const toast = useToast()
  const [key, setKey] = useState("")
  const [busy, setBusy] = useState<string | null>(null)
  const [result, setResult] = useState<{ ok: boolean; message: string } | null>(null)

  const save = async () => {
    setBusy("save")
    try {
      await agentApi.setKey(key.trim())
      setKey("")
      onChanged()
      const r = await agentApi.testKey()
      setResult(r)
    } catch (e) {
      toast.error(errText(e))
    } finally {
      setBusy(null)
    }
  }

  const test = async () => {
    setBusy("test")
    try {
      setResult(await agentApi.testKey())
    } catch (e) {
      setResult({ ok: false, message: errText(e) })
    } finally {
      setBusy(null)
    }
  }

  const remove = async () => {
    setBusy("remove")
    try {
      await agentApi.setKey(null)
      setResult(null)
      onChanged()
    } catch (e) {
      toast.error(errText(e))
    } finally {
      setBusy(null)
    }
  }

  const source =
    status.source === "saved"
      ? `Using the saved key that ends in ${status.hint?.replace(/^\.+/, "") ?? "…"}.`
      : status.source === "environment"
        ? "Using the key from the robot's environment (ANTHROPIC_API_KEY)."
        : "No key saved. The agent uses the robot's Claude sign-in if it has one."

  return (
    <div className="flex flex-col gap-3">
      {!compact && <p className="text-xs text-white/55">{source}</p>}
      <form
        className="flex flex-wrap gap-2"
        onSubmit={(e) => {
          e.preventDefault()
          if (key.trim()) void save()
        }}
      >
        <Input
          value={key}
          onChange={(e) => setKey(e.target.value)}
          type="password"
          placeholder="sk-ant-..."
          autoComplete="off"
          aria-label="Claude API key"
          className="min-w-48 flex-1 font-mono"
        />
        <Button type="submit" size="sm" className="h-9" disabled={!key.trim() || busy !== null}>
          {busy === "save" ? <Loader2 className="animate-spin" /> : <KeyRound />}
          Save key
        </Button>
        <Button
          type="button"
          size="sm"
          variant="outline"
          className="h-9"
          onClick={() => void test()}
          disabled={busy !== null}
        >
          {busy === "test" && <Loader2 className="animate-spin" />}
          Test connection
        </Button>
        {status.saved && !compact && (
          <Button
            type="button"
            size="sm"
            variant="ghost"
            className="h-9 text-white/50"
            onClick={() => void remove()}
            disabled={busy !== null}
          >
            Remove key
          </Button>
        )}
      </form>
      {result && (
        <p
          className={cn(
            "flex items-start gap-1.5 text-xs",
            result.ok ? "text-emerald-300/90" : "text-red-300/90"
          )}
        >
          {result.ok ? (
            <CheckCircle2 className="mt-px size-3.5 shrink-0" />
          ) : (
            <XCircle className="mt-px size-3.5 shrink-0" />
          )}
          {result.message}
        </p>
      )}
      <p className="text-[0.7rem] leading-relaxed text-white/35">
        Create a key at{" "}
        <a
          href="https://platform.claude.com"
          target="_blank"
          rel="noreferrer"
          className="text-white/60 underline-offset-2 hover:underline"
        >
          platform.claude.com
        </a>
        , or sign in on the robot&apos;s computer with{" "}
        <code className="font-mono text-white/55">ant auth login</code>. The key stays on the
        robot&apos;s computer.
      </p>
    </div>
  )
}

export function SettingsPanel({
  status,
  chat,
  onStatus,
  onChat,
}: {
  status: AgentStatus | null
  chat: ChatState | null
  onStatus: () => void
  onChat: (values: Partial<Pick<ChatState, "model" | "effort" | "approvals">>) => void
}) {
  const toast = useToast()
  const [busy, setBusy] = useState(false)
  if (!status) {
    return (
      <div className="flex justify-center py-8">
        <Loader2 className="size-5 animate-spin text-white/30" />
      </div>
    )
  }
  const model = chat?.model ?? status.config.model
  const effort = chat?.effort ?? status.config.effort
  const sim = status.config.sim

  const setConfig = async (values: Parameters<typeof agentApi.setConfig>[0]) => {
    setBusy(true)
    try {
      await agentApi.setConfig(values)
      onStatus()
    } catch (e) {
      toast.error(errText(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <Section title="Claude">
        <ClaudeKeyForm status={status.key} onChanged={onStatus} />
      </Section>

      <Section title="Model">
        <div className="grid gap-3 sm:grid-cols-2">
          <Row label="Model" hint="Opus is the most capable. Haiku is the fastest.">
            <Select
              value={model}
              onChange={(e) => {
                onChat({ model: e.target.value })
                void setConfig({ model: e.target.value })
              }}
            >
              {status.models.map((m) => (
                <SelectOption key={m} value={m} label={MODEL_LABELS[m] ?? m} />
              ))}
            </Select>
          </Row>
          <Row label="Effort" hint="Higher effort thinks longer before each step.">
            <Select
              value={effort}
              onChange={(e) => {
                onChat({ effort: e.target.value })
                void setConfig({ effort: e.target.value })
              }}
            >
              {status.efforts.map((v) => (
                <SelectOption key={v} value={v} label={EFFORT_LABELS[v] ?? v} />
              ))}
            </Select>
          </Row>
        </div>
      </Section>

      <Section title="Simulated robot">
        <div className="grid gap-3 sm:grid-cols-2">
          <Row label="Robot">
            <Select
              value={sim.model}
              disabled={busy}
              onChange={(e) =>
                void setConfig({ sim: { model: e.target.value as SimConfig["model"] } })
              }
            >
              {(Object.keys(ROBOT_LABELS) as SimConfig["model"][]).map((m) => (
                <SelectOption key={m} value={m} label={ROBOT_LABELS[m]} />
              ))}
            </Select>
          </Row>
          <Row label="Gripper">
            <Select
              value={sim.gripper}
              disabled={busy}
              onChange={(e) =>
                void setConfig({ sim: { gripper: e.target.value as SimConfig["gripper"] } })
              }
            >
              <SelectOption value="parallel" label="Parallel gripper" />
              <SelectOption value="parcel" label="Parcel gripper" />
            </Select>
          </Row>
          {sim.model === "mobile" && (
            <Row label="Jelly design">
              <Select
                value={sim.jelly}
                disabled={busy}
                onChange={(e) =>
                  void setConfig({ sim: { jelly: e.target.value as SimConfig["jelly"] } })
                }
              >
                <SelectOption value="standard" label="Standard" />
                <SelectOption value="parcel" label="Parcel (with lidar)" />
              </Select>
            </Row>
          )}
        </div>
        <p className="text-[0.7rem] text-white/35">Changing the robot restarts the simulator.</p>
      </Section>

      {chat && (
        <Section title="This chat">
          <div className="flex items-center justify-between gap-4">
            <div className="flex flex-col gap-0.5">
              <span className="text-xs text-white/70">Ask before it moves the robot</span>
              <span className="text-[0.7rem] text-white/35">
                {chat.mode === "robot"
                  ? "On the robot, the agent asks before it moves, changes settings or runs code."
                  : "In sim, the agent asks before it changes the robot's settings or controls another service."}
              </span>
            </div>
            <Switch
              checked={chat.approvals === "ask"}
              disabled={chat.mode !== "robot"}
              aria-label="Ask before it moves the robot"
              onChange={(v) => {
                if (
                  !v &&
                  !window.confirm(
                    "The agent will move the robot without asking. Stay near the robot and keep a hand on the stop. Continue?"
                  )
                )
                  return
                onChat({ approvals: v ? "ask" : "auto" })
              }}
            />
          </div>
          {chat.allowedTools.length > 0 && (
            <p className="text-[0.7rem] text-white/35">
              Always allowed in this chat: {chat.allowedTools.join(", ")}
            </p>
          )}
        </Section>
      )}
    </div>
  )
}
