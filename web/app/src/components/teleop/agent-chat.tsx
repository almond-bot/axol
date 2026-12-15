/**
 * The agent's chat window in full screen Teleop: the operator types a task
 * ("pick up the glasses from the table"), and Claude does it with the robot,
 * step by step (see lib/agent.ts). Each step shows as a line, with the camera
 * image it used and the point it picked. Stop ends the task and stops the
 * robot.
 *
 * `AgentBubble` is how full screen Teleop shows it: a round button at the
 * bottom right opens the chat above it. The button keeps the robot's socket
 * while the chat is closed, so it can show that the agent is working. The
 * operator drags the chat by its header; a double click puts it back.
 */
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react"
import {
  BookOpen,
  Bot,
  Check,
  CircleAlert,
  KeyRound,
  Loader2,
  OctagonX,
  RotateCcw,
  Send,
  Settings2,
  Square,
  X,
} from "lucide-react"
import { MemoryView } from "@/components/teleop/agent-memory"
import { AgentText } from "@/components/teleop/agent-text"
import { keepInside, type ChatPlace } from "@/lib/chat-place"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Select, SelectOption } from "@/components/ui/select"
import {
  AgentSocket,
  EFFORT_LABELS,
  PROVIDERS,
  IDLE_AGENT,
  forgetAgentKey,
  saveAgentKey,
  saveAgentSettings,
  type AgentEffort,
  type AgentProvider,
  type AgentSettings,
  type AgentState,
  type AgentItem,
} from "@/lib/agent"
import { cn } from "@/lib/utils"

type AgentConnection = [AgentState, { current: AgentSocket | null }]

/** The robot's chat: one socket while the caller is mounted. */
function useAgent(): AgentConnection {
  const [state, setState] = useState<AgentState>(IDLE_AGENT)
  const socket = useRef<AgentSocket | null>(null)
  useEffect(() => {
    const s = new AgentSocket(setState)
    socket.current = s
    return () => {
      s.close()
      socket.current = null
    }
  }, [])
  return [state, socket]
}

function KeyForm({ provider, onSaved }: { provider: AgentProvider; onSaved: () => void }) {
  const info = PROVIDERS[provider]
  const other = PROVIDERS[provider === "openai" ? "anthropic" : "openai"]
  const [key, setKey] = useState("")
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const submit = async (event: FormEvent) => {
    event.preventDefault()
    setSaving(true)
    setError(null)
    try {
      await saveAgentKey(key)
      setKey("")
      onSaved()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason))
    } finally {
      setSaving(false)
    }
  }
  return (
    <form onSubmit={submit} className="flex flex-col gap-2 p-3 text-xs text-white/65">
      <p>
        Tell Axol what to do in plain words, and {info.name} does it with the robot. Add an{" "}
        {info.company} API key to start. You can create one at {info.console}.
      </p>
      <Input
        type="password"
        autoComplete="off"
        aria-label={`${info.company} API key`}
        placeholder={`${info.prefix}…`}
        value={key}
        onChange={(event) => setKey(event.target.value)}
      />
      <p>
        To use {other.name} models, paste an {other.company} key here.
      </p>
      {error && <p className="text-amber-300">{error}</p>}
      <Button type="submit" size="sm" disabled={!key.trim() || saving}>
        {saving ? <Loader2 className="animate-spin" /> : <KeyRound />} Save key
      </Button>
      <p className="text-white/40">The key stays on the robot. The page never shows it again.</p>
    </form>
  )
}

/** The model and effort, in a popover under a button in the header. */
function SettingsMenu({ state }: { state: AgentState }) {
  const [open, setOpen] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const box = useRef<HTMLDivElement>(null)
  // A press anywhere else closes it.
  useEffect(() => {
    if (!open) return
    const onDown = (event: PointerEvent) => {
      if (box.current && !box.current.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener("pointerdown", onDown)
    return () => document.removeEventListener("pointerdown", onDown)
  }, [open])
  const { settings, choices } = state
  if (!settings || !choices) return null
  const change = async (patch: Partial<AgentSettings>) => {
    setError(null)
    try {
      await saveAgentSettings(patch)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason))
    }
  }
  return (
    <div ref={box} className="relative">
      <Button
        variant="ghost"
        size="sm"
        aria-label="Model and effort"
        aria-expanded={open}
        title="Choose the model and effort"
        onClick={() => setOpen((on) => !on)}
        className={cn("px-1.5 text-white/50", open && "text-[#eff483]")}
      >
        <Settings2 />
      </Button>
      {open && (
        <div className="absolute top-full right-0 z-30 mt-1.5 flex w-56 flex-col gap-2 rounded-lg border border-white/15 bg-[#141416]/95 p-3 text-xs text-white/70 shadow-xl shadow-black/50 backdrop-blur">
          <label className="flex flex-col gap-1">
            Model
            <Select
              aria-label="Model"
              value={settings.model}
              onChange={(event) => void change({ model: event.target.value })}
              className="h-8"
            >
              {choices.models.map((m) => (
                <SelectOption key={m.id} value={m.id} label={m.label} />
              ))}
            </Select>
          </label>
          <label className="flex flex-col gap-1">
            Effort
            <Select
              aria-label="Effort"
              value={settings.effort}
              onChange={(event) => void change({ effort: event.target.value as AgentEffort })}
              className="h-8"
            >
              {choices.efforts.map((e) => (
                <SelectOption key={e} value={e} label={EFFORT_LABELS[e] ?? e} />
              ))}
            </Select>
          </label>
          <p className="text-white/40">
            Applies from your next message. Higher effort is slower and uses more of the key&apos;s
            credit.
          </p>
          {error && <p className="text-amber-300">{error}</p>}
        </div>
      )}
    </div>
  )
}

function ToolLine({ item }: { item: Extract<AgentItem, { kind: "tool" }> }) {
  const [large, setLarge] = useState(false)
  const icon =
    item.status === "running" ? (
      <Loader2 className="size-3.5 animate-spin text-[#eff483]" />
    ) : item.status === "done" ? (
      <Check className="size-3.5 text-emerald-300" />
    ) : item.status === "failed" ? (
      <CircleAlert className="size-3.5 text-amber-300" />
    ) : (
      <Square className="size-3 text-white/40" />
    )
  return (
    <div className="flex flex-col gap-1.5" data-testid="agent-tool">
      <div className="flex items-center gap-2 text-xs text-white/70">
        {icon}
        <span>{item.label}</span>
      </div>
      {item.status === "failed" && item.result && (
        <p className="pl-5.5 text-xs text-amber-200/90">{item.result}</p>
      )}
      {item.image && (
        <button
          type="button"
          onClick={() => setLarge((on) => !on)}
          title={large ? "Show smaller" : "Show larger"}
          className="ml-5.5 self-start overflow-hidden rounded-md border border-white/10"
        >
          <img
            src={item.image}
            alt={item.label}
            className={cn("block h-auto", large ? "w-[min(30rem,80vw)]" : "w-40")}
          />
        </button>
      )}
    </div>
  )
}

function ChatLine({ item }: { item: AgentItem }) {
  if (item.kind === "tool") return <ToolLine item={item} />
  if (item.kind === "user")
    return (
      <p className="max-w-[85%] self-end rounded-lg rounded-br-sm bg-[#eff483]/15 px-3 py-2 text-sm whitespace-pre-wrap text-white/90">
        {item.text}
      </p>
    )
  if (item.kind === "assistant") return <AgentText text={item.text} />
  if (item.kind === "error")
    return (
      <p className="flex items-start gap-1.5 text-xs text-amber-300">
        <CircleAlert className="mt-px size-3.5 shrink-0" />
        {item.text}
      </p>
    )
  return <p className="text-xs text-white/45">{item.text}</p>
}

/** The chat window on its own, with its own socket. */
export function AgentPanel({ onClose, className }: { onClose: () => void; className?: string }) {
  const agent = useAgent()
  return <ChatWindow agent={agent} onClose={onClose} className={className} />
}

/**
 * The round button at the bottom right of full screen Teleop, and the chat
 * it opens above it. `panelClassName` places the chat (the caller keeps it
 * clear of its own controls).
 */
/** The controls a header press starts no drag on. */
const NOT_A_HANDLE = "button, a, input, select, textarea, [role='menu'], [role='dialog']"

export function AgentBubble({
  open,
  onOpenChange,
  panelClassName,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  panelClassName?: string
}) {
  const agent = useAgent()
  const working = agent[0].busy && !open
  // The wrapper; the chat window itself is its only child.
  const wrapperRef = useRef<HTMLDivElement>(null)
  // Null until the operator drags it: then it stays where they left it,
  // also after closing and opening it again.
  const [place, setPlace] = useState<ChatPlace | null>(null)

  const container = useCallback((): HTMLElement | null => {
    const wrapper = wrapperRef.current
    return (wrapper?.offsetParent as HTMLElement | null) ?? wrapper?.parentElement ?? null
  }, [])

  const startDrag = (event: ReactPointerEvent<HTMLElement>) => {
    if (event.button !== 0) return
    if ((event.target as HTMLElement).closest(NOT_A_HANDLE)) return
    const el = wrapperRef.current?.firstElementChild
    const box = container()?.getBoundingClientRect()
    if (!el || !box) return
    event.preventDefault()
    const card = el.getBoundingClientRect()
    const grab = { x: event.clientX - card.left, y: event.clientY - card.top }
    const size = { w: card.width, h: card.height }
    const move = (e: PointerEvent) =>
      setPlace(
        keepInside(
          { x: e.clientX - box.left - grab.x, y: e.clientY - box.top - grab.y, ...size },
          box.width,
          box.height
        )
      )
    const end = () => {
      window.removeEventListener("pointermove", move)
      window.removeEventListener("pointerup", end)
      window.removeEventListener("pointercancel", end)
    }
    window.addEventListener("pointermove", move)
    window.addEventListener("pointerup", end)
    window.addEventListener("pointercancel", end)
  }

  // A smaller window keeps a dragged chat in view.
  useEffect(() => {
    if (!place) return
    const fit = () => {
      const box = container()?.getBoundingClientRect()
      if (box && box.width > 0 && box.height > 0) {
        setPlace((p) => (p ? keepInside(p, box.width, box.height) : p))
      }
    }
    window.addEventListener("resize", fit)
    return () => window.removeEventListener("resize", fit)
  }, [place, container])

  return (
    <>
      {open && (
        <div
          ref={wrapperRef}
          data-testid="agent-window"
          className={cn(
            "pointer-events-none absolute z-30 flex flex-col",
            place
              ? null
              : cn(
                  "top-14 right-3 bottom-[4.5rem] w-[min(380px,calc(100%-1.5rem))] justify-end",
                  panelClassName
                )
          )}
          style={
            place ? { left: place.x, top: place.y, width: place.w, height: place.h } : undefined
          }
        >
          <ChatWindow
            agent={agent}
            onClose={() => onOpenChange(false)}
            className={place ? "h-full" : "h-[min(560px,100%)]"}
            onHeaderPointerDown={startDrag}
            onHeaderDoubleClick={(event) => {
              if (!(event.target as HTMLElement).closest(NOT_A_HANDLE)) setPlace(null)
            }}
          />
        </div>
      )}
      <button
        type="button"
        aria-label="Agent"
        aria-pressed={open}
        title={
          open
            ? "Hide the agent"
            : working
              ? "The agent is working. Open it to see the steps."
              : "Tell Axol what to do in plain words"
        }
        onClick={() => onOpenChange(!open)}
        className={cn(
          "pointer-events-auto absolute right-3 bottom-3 z-30 flex size-12 items-center justify-center rounded-full border shadow-lg shadow-black/40 backdrop-blur transition-colors",
          open
            ? "border-[#eff483] bg-[#eff483] text-black hover:bg-[#f4f7a8]"
            : "border-[#eff483]/50 bg-black/75 text-[#eff483] hover:border-[#eff483] hover:bg-black/90"
        )}
      >
        {open ? <X className="size-5" /> : <Bot className="size-6" />}
        {working && (
          <span
            data-testid="agent-working"
            className="absolute -top-1 -right-1 flex size-5 items-center justify-center rounded-full border border-black/60 bg-[#eff483] text-black"
          >
            <Loader2 className="size-3 animate-spin" />
          </span>
        )}
      </button>
    </>
  )
}

function ChatWindow({
  agent,
  onClose,
  className,
  onHeaderPointerDown,
  onHeaderDoubleClick,
}: {
  agent: AgentConnection
  onClose: () => void
  className?: string
  onHeaderPointerDown?: (event: ReactPointerEvent<HTMLElement>) => void
  onHeaderDoubleClick?: (event: ReactMouseEvent<HTMLElement>) => void
}) {
  const [state, socket] = agent
  const [text, setText] = useState("")
  // The agent's notes and skills, in place of the messages.
  const [memory, setMemory] = useState(false)
  const list = useRef<HTMLDivElement>(null)
  const count = state.items.length
  const last = state.items[count - 1]
  // Keep the newest line in view as the agent works.
  useEffect(() => {
    const el = list.current
    if (el) el.scrollTop = el.scrollHeight
  }, [count, last])

  const send = () => {
    const message = text.trim()
    if (!message || state.busy) return
    if (socket.current?.send({ type: "send", text: message })) setText("")
  }
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault()
      send()
    }
  }
  const needsKey = state.key !== null && !state.key.configured
  const provider: AgentProvider = state.key?.provider ?? "anthropic"
  const brand = PROVIDERS[provider].name

  return (
    <Card
      aria-label="Agent"
      className={cn(
        "pointer-events-auto flex max-h-full min-h-0 flex-col gap-0 overflow-hidden border-white/15 bg-[#121214]/90 p-0 shadow-xl shadow-black/40 backdrop-blur",
        className
      )}
    >
      <div
        data-testid="agent-header"
        title={onHeaderPointerDown ? "Drag to move, double-click to put back" : undefined}
        onPointerDown={onHeaderPointerDown}
        onDoubleClick={onHeaderDoubleClick}
        className={cn(
          "flex items-center gap-2 border-b border-white/10 px-3 py-2",
          onHeaderPointerDown && "cursor-grab touch-none select-none active:cursor-grabbing"
        )}
      >
        <Bot className="size-4 text-[#eff483]" />
        <div className="min-w-0 flex-1">
          <p className="text-sm font-medium text-white/90">Agent</p>
          <p className="text-[11px] text-white/40">
            {state.connected ? `Powered by ${brand}` : "Connecting to the robot…"}
          </p>
        </div>
        <SettingsMenu state={state} />
        {!needsKey && (
          <Button
            variant="ghost"
            size="sm"
            aria-label="Memory"
            aria-pressed={memory}
            title="Notes and skills the agent keeps"
            onClick={() => setMemory((on) => !on)}
            className={cn("px-1.5 text-white/50", memory && "text-[#eff483]")}
          >
            <BookOpen />
          </Button>
        )}
        {state.key?.source === "saved" && (
          <Button
            variant="ghost"
            size="sm"
            title={`Remove the saved API key (${state.key.hint ?? ""})`}
            onClick={() => void forgetAgentKey()}
            className="px-1.5 text-white/50"
          >
            <KeyRound />
          </Button>
        )}
        <Button
          variant="ghost"
          size="sm"
          title="Start a new chat"
          aria-label="New chat"
          disabled={count === 0}
          onClick={() => socket.current?.send({ type: "reset" })}
          className="px-1.5 text-white/50"
        >
          <RotateCcw />
        </Button>
        <Button
          variant="ghost"
          size="sm"
          aria-label="Close agent"
          title="Close"
          onClick={onClose}
          className="px-1.5 text-white/50"
        >
          <X />
        </Button>
      </div>

      {needsKey ? (
        <KeyForm key={provider} provider={provider} onSaved={() => undefined} />
      ) : memory ? (
        <MemoryView onBack={() => setMemory(false)} />
      ) : (
        <>
          <div
            ref={list}
            data-testid="agent-messages"
            className="flex min-h-24 flex-1 flex-col gap-3 overflow-y-auto px-3 py-3"
          >
            {count === 0 && (
              <p className="text-xs text-white/45">
                Tell Axol what to do, for example &ldquo;Go to the table and pick up the
                glasses.&rdquo; {brand} moves the robot on its own. Press Stop at any time.
              </p>
            )}
            {state.items.map((item) => (
              <ChatLine key={item.id} item={item} />
            ))}
            {state.busy && last?.kind !== "tool" && (
              <span className="flex items-center gap-2 text-xs text-white/45">
                <Loader2 className="size-3.5 animate-spin" /> Working…
              </span>
            )}
          </div>
          <form
            className="flex items-end gap-2 border-t border-white/10 p-2"
            onSubmit={(event) => {
              event.preventDefault()
              send()
            }}
          >
            <textarea
              aria-label="Message"
              rows={2}
              value={text}
              placeholder="Tell Axol what to do"
              onChange={(event) => setText(event.target.value)}
              onKeyDown={onKeyDown}
              className="min-h-9 flex-1 resize-none rounded-md border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-sm text-white outline-none placeholder:text-white/35 focus:border-[#eff483]/40"
            />
            {state.busy ? (
              <Button
                type="button"
                size="sm"
                onClick={() => socket.current?.send({ type: "stop" })}
                className="bg-red-600/90 text-white hover:bg-red-600"
              >
                <OctagonX /> Stop
              </Button>
            ) : (
              <Button
                type="submit"
                size="sm"
                aria-label="Send"
                disabled={!text.trim() || !state.connected}
              >
                <Send />
              </Button>
            )}
          </form>
        </>
      )}
    </Card>
  )
}
