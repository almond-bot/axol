import { useCallback, useEffect, useReducer, useRef, useState, type ComponentType } from "react"
import { useNavigate, useSearchParams } from "react-router-dom"
import {
  AlertTriangle,
  Bot,
  Box,
  Brain,
  Check,
  ChevronDown,
  Cpu,
  Globe,
  Loader2,
  MessageSquare,
  OctagonX,
  Plug,
  Plus,
  Settings2,
  Sparkles,
  Trash2,
  Wrench,
} from "lucide-react"
import { AppShell } from "@/components/app-shell"
import { SafetyControl } from "@/components/safety-control"
import { Button } from "@/components/ui/button"
import { useToast } from "@/components/ui/toast"
import { ChatTranscript, ImageViewer } from "@/components/agent/chat-view"
import { useStickToBottom } from "@/components/agent/use-stick-to-bottom"
import { Composer, type ComposerHandle } from "@/components/agent/composer"
import {
  MemoryPanel,
  SkillsPanel,
  ToolsPanel,
  WorldsPanel,
} from "@/components/agent/library-panels"
import { ServicesPanel } from "@/components/agent/services-panel"
import { ClaudeKeyForm, SettingsPanel } from "@/components/agent/settings-panel"
import { SimPanel } from "@/components/agent/sim-panel"
import { useSimStream } from "@/components/agent/sim-stream"
import {
  agentApi,
  chatReducer,
  MODEL_LABELS,
  chatSocketUrl,
  type AgentMode,
  type AgentStatus,
  type ChatEvent,
  type ChatState,
  type ChatSummary,
  type ChatView,
  type ToolInfo,
} from "@/lib/agent-api"
import { ApiRequestError, setServerBase } from "@/lib/supervisor"
import { cn } from "@/lib/utils"

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e))

type Tab = "sim" | "skills" | "worlds" | "services" | "memory" | "tools" | "settings"

const TABS: { key: Tab; label: string; icon: ComponentType<{ className?: string }> }[] = [
  { key: "sim", label: "Sim", icon: Box },
  { key: "skills", label: "Skills", icon: Sparkles },
  { key: "worlds", label: "Worlds", icon: Globe },
  { key: "services", label: "Services", icon: Plug },
  { key: "memory", label: "Memory", icon: Brain },
  { key: "tools", label: "Tools", icon: Wrench },
  { key: "settings", label: "Settings", icon: Settings2 },
]

const SUGGESTIONS: Record<AgentMode, { title: string; text: string }[]> = {
  sim: [
    { title: "Pick and place", text: "Pick up the red block and put it in the yellow tray." },
    {
      title: "Look around",
      text: "Look at the table with the head camera and tell me what you see.",
    },
    {
      title: "Write a skill",
      text: "Write a skill that puts every small item on the table into the tray, then test it.",
    },
    {
      title: "Build a world",
      text: "Build a world with a shelf and two boxes on the floor, then put the boxes on the shelf.",
    },
  ],
  robot: [
    {
      title: "Check the robot",
      text: "Check that the arms, grippers and cameras are working, and tell me what you find.",
    },
    {
      title: "Look around",
      text: "Take a picture with the head camera and tell me what is on the table.",
    },
    {
      title: "Run a skill",
      text: "List the skills that worked in sim, and suggest one to try on the robot.",
    },
    {
      title: "Parcels",
      text: "A parcel arrived with tracking number 1Z999AA10123456784. Log it as stored on the shelf.",
    },
  ],
}

type Action = ChatEvent | { op: "reset" }

function viewReducer(view: ChatView, action: Action): ChatView {
  if (action.op === "reset") return { state: null, items: [] }
  return chatReducer(view, action)
}

function useMediaQuery(query: string): boolean {
  const [match, setMatch] = useState(() => window.matchMedia(query).matches)
  useEffect(() => {
    const mq = window.matchMedia(query)
    const on = () => setMatch(mq.matches)
    mq.addEventListener("change", on)
    return () => mq.removeEventListener("change", on)
  }, [query])
  return match
}

function readTab(): Tab {
  try {
    const t = localStorage.getItem("axolAgentTab") as Tab | null
    return t && TABS.some((x) => x.key === t) ? t : "sim"
  } catch {
    return "sim"
  }
}

function ago(seconds: number): string {
  const d = Date.now() / 1000 - seconds
  if (d < 60) return "just now"
  if (d < 3600) return `${Math.round(d / 60)} min ago`
  if (d < 86400) return `${Math.round(d / 3600)} h ago`
  return new Date(seconds * 1000).toLocaleDateString()
}

// -- pieces of the chat column -------------------------------------------------------------

function ModeToggle({
  mode,
  robot,
  disabled,
  onChange,
}: {
  mode: AgentMode
  robot: AgentStatus["robot"] | null
  disabled: boolean
  onChange: (mode: AgentMode) => void
}) {
  const item = (value: AgentMode, label: string, Icon: ComponentType<{ className?: string }>) => (
    <button
      type="button"
      role="radio"
      aria-checked={mode === value}
      disabled={disabled}
      onClick={() => mode !== value && onChange(value)}
      className={cn(
        "flex h-7 items-center gap-1.5 rounded-md px-2.5 text-xs font-medium transition-colors disabled:opacity-50",
        mode === value ? "bg-white/[0.1] text-white" : "text-white/50 hover:text-white/80"
      )}
    >
      <Icon className="size-3.5" />
      {label}
      {value === "robot" && (
        <span
          className={cn(
            "size-1.5 rounded-full",
            robot?.on
              ? "bg-emerald-400"
              : robot?.state === "starting" || robot?.state === "stopping"
                ? "animate-pulse bg-amber-300"
                : "bg-white/25"
          )}
          title={
            robot?.on
              ? "The robot is on"
              : robot?.state === "starting"
                ? "Turning on the robot"
                : robot?.state === "stopping"
                  ? "Turning off the robot"
                  : "The robot is off"
          }
        />
      )}
    </button>
  )
  return (
    <div
      role="radiogroup"
      aria-label="Where the agent works"
      className="flex shrink-0 items-center gap-0.5 rounded-lg border border-white/10 bg-white/[0.03] p-0.5"
      title={disabled ? "Stop the agent before you switch." : undefined}
    >
      {item("sim", "Sim", Box)}
      {item("robot", "Robot", Cpu)}
    </div>
  )
}

function ChatsMenu({
  chats,
  current,
  title,
  onPick,
  onNew,
  onDelete,
}: {
  chats: ChatSummary[]
  current: string | null
  title: string
  onPick: (id: string) => void
  onNew: () => void
  onDelete: (chat: ChatSummary) => void
}) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false)
    window.addEventListener("mousedown", onDown)
    window.addEventListener("keydown", onKey)
    return () => {
      window.removeEventListener("mousedown", onDown)
      window.removeEventListener("keydown", onKey)
    }
  }, [open])
  return (
    <div ref={ref} className="relative min-w-0 flex-1">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-haspopup="menu"
        className="flex max-w-full items-center gap-1.5 rounded-lg px-2 py-1.5 text-left text-sm font-medium text-white/90 hover:bg-white/[0.05]"
      >
        <span className="truncate">{title}</span>
        <ChevronDown className="size-4 shrink-0 text-white/40" />
      </button>
      {open && (
        <div
          role="menu"
          className="absolute top-full left-0 z-30 mt-1 flex max-h-96 w-80 max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-xl border border-white/10 bg-[#18181a] shadow-2xl"
        >
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setOpen(false)
              onNew()
            }}
            className="flex items-center gap-2 border-b border-white/5 px-3 py-2.5 text-left text-sm text-white/85 hover:bg-white/[0.05]"
          >
            <Plus className="size-4 text-[#eff483]" />
            New chat
          </button>
          <div className="overflow-y-auto py-1">
            {chats.length === 0 && <p className="px-3 py-3 text-xs text-white/35">No chats yet.</p>}
            {chats.map((c) => (
              <div
                key={c.id}
                className={cn(
                  "group flex items-center gap-1 pr-1.5",
                  c.id === current && "bg-white/[0.04]"
                )}
              >
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setOpen(false)
                    onPick(c.id)
                  }}
                  className="flex min-w-0 flex-1 flex-col gap-0.5 px-3 py-2 text-left hover:bg-white/[0.03]"
                >
                  <span className="flex items-center gap-1.5 text-sm text-white/85">
                    {c.id === current && <Check className="size-3.5 shrink-0 text-[#eff483]" />}
                    <span className="truncate">{c.title}</span>
                  </span>
                  <span className="flex items-center gap-1.5 text-[0.7rem] text-white/35">
                    {c.mode === "robot" ? "Robot" : "Sim"}
                    <span>·</span>
                    {ago(c.updated)}
                    {c.status !== "idle" && (
                      <>
                        <span>·</span>
                        <span className="text-[#eff483]/80">Working</span>
                      </>
                    )}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => onDelete(c)}
                  aria-label={`Delete ${c.title}`}
                  title="Delete this chat"
                  className="flex size-7 shrink-0 items-center justify-center rounded-md text-white/25 opacity-0 group-hover:opacity-100 hover:bg-white/[0.06] hover:text-red-300 focus:opacity-100"
                >
                  <Trash2 className="size-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function Welcome({
  mode,
  status,
  showKey,
  onPick,
  onStatus,
}: {
  mode: AgentMode
  status: AgentStatus | null
  showKey: boolean
  onPick: (text: string) => void
  onStatus: () => void
}) {
  return (
    <div className="mx-auto flex w-full max-w-2xl flex-col gap-6 py-6 sm:py-10">
      <div className="flex flex-col items-center gap-3 text-center">
        <div className="flex size-12 items-center justify-center rounded-2xl border border-[#eff483]/25 bg-[#eff483]/10">
          <Bot className="size-6 text-[#eff483]" />
        </div>
        <h2 className="font-heading text-xl font-semibold tracking-tight">What should Axol do?</h2>
        <p className="max-w-md text-sm text-white/50">
          {mode === "sim"
            ? "The agent sees through Axol's cameras, moves the arms and base, and writes code and skills. Try a task in sim first."
            : "The agent drives the real robot. It asks before each motion, and Stop halts it at any time."}
        </p>
      </div>
      {showKey && status && (
        <div className="flex flex-col gap-3 rounded-xl border border-[#eff483]/20 bg-[#eff483]/[0.03] p-4">
          <div className="flex flex-col gap-1">
            <span className="text-sm font-medium text-white/90">Connect Claude</span>
            <span className="text-xs text-white/50">
              The agent runs on Claude. Add an API key to start.
            </span>
          </div>
          <ClaudeKeyForm status={status.key} onChanged={onStatus} compact />
        </div>
      )}
      <div className="grid gap-2 sm:grid-cols-2">
        {SUGGESTIONS[mode].map((s) => (
          <button
            key={s.title}
            type="button"
            onClick={() => onPick(s.text)}
            className="flex flex-col gap-1 rounded-xl border border-white/10 bg-white/[0.02] px-4 py-3 text-left transition-colors hover:border-white/20 hover:bg-white/[0.04]"
          >
            <span className="text-sm font-medium text-white/85">{s.title}</span>
            <span className="text-xs leading-relaxed text-white/45">{s.text}</span>
          </button>
        ))}
      </div>
    </div>
  )
}

function Working({ waiting }: { waiting: boolean }) {
  return (
    <div className="ml-10 flex items-center gap-2 text-xs text-white/40">
      {waiting ? (
        <>
          <AlertTriangle className="size-3.5 text-amber-300" />
          <span className="text-amber-100/80">Waiting for your answer</span>
        </>
      ) : (
        <>
          <span className="flex gap-1">
            {[0, 1, 2].map((i) => (
              <span
                key={i}
                className="size-1.5 animate-pulse rounded-full bg-[#eff483]/70"
                style={{ animationDelay: `${i * 0.2}s` }}
              />
            ))}
          </span>
          Working
        </>
      )}
    </div>
  )
}

function RobotNotice({
  robot,
  approvals,
  onOpen,
  onTurnOff,
}: {
  robot: AgentStatus["robot"] | null
  approvals: ChatState["approvals"]
  onOpen: () => void
  onTurnOff: () => Promise<void>
}) {
  const [turningOff, setTurningOff] = useState(false)
  if (!robot) return null
  const changing = robot.state === "starting" || robot.state === "stopping" || turningOff
  if (robot.state === "off" && (robot.busy || robot.error)) {
    return (
      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-amber-400/25 bg-amber-400/[0.05] px-3 py-2">
        <AlertTriangle className="size-4 shrink-0 text-amber-300" />
        <p className="min-w-0 flex-1 text-xs text-amber-100/85">{robot.message}</p>
        <Button size="sm" variant="outline" onClick={onOpen}>
          Open operations
        </Button>
      </div>
    )
  }
  if (!robot.on || changing) {
    return (
      <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-xs text-white/65">
        {changing ? (
          <Loader2 className="size-4 shrink-0 animate-spin" />
        ) : (
          <Cpu className="size-4 shrink-0" />
        )}
        {robot.state === "starting"
          ? "Turning on the robot. The arms hold where they are."
          : changing
            ? "Turning off the robot. The arms move to rest first."
            : approvals === "auto"
              ? "The robot is off. The agent turns it on when a task needs it."
              : "The robot is off. The agent asks before it turns it on."}
      </div>
    )
  }
  const turnOff = async () => {
    setTurningOff(true)
    try {
      await onTurnOff()
    } finally {
      setTurningOff(false)
    }
  }
  return (
    <div
      className={cn(
        "flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border px-3 py-2 text-xs",
        approvals === "auto"
          ? "border-red-400/25 bg-red-400/[0.05] text-red-100/85"
          : "border-emerald-400/20 bg-emerald-400/[0.04] text-emerald-100/80"
      )}
    >
      <Cpu className="size-4 shrink-0" />
      <div className="min-w-0 flex-1">
        <p>
          {approvals === "auto"
            ? "The robot is on. The agent moves it without asking. Stay near it and keep the stop in reach."
            : "The robot is on. The agent asks before each motion."}
        </p>
        {robot.cameras && !robot.cameras.depth && (
          <p className="mt-0.5 text-amber-200/80">
            The head camera gives no depth, so arm moves avoid only the robot itself.
          </p>
        )}
      </div>
      <Button size="sm" variant="outline" onClick={() => void turnOff()}>
        Turn off robot
      </Button>
    </div>
  )
}

// -- the page ------------------------------------------------------------------------------

export default function Agent() {
  // Talk to the robot the control panel last connected to (same origin when
  // the robot serves this page).
  useState(() => setServerBase(localStorage.getItem("axolServerHost") ?? ""))
  const navigate = useNavigate()
  const toast = useToast()
  const [params, setParams] = useSearchParams()
  const chatId = params.get("chat")
  const wide = useMediaQuery("(min-width: 1024px)")

  const [status, setStatus] = useState<AgentStatus | null>(null)
  const [server, setServer] = useState<"checking" | "ok" | "down" | "old">("checking")
  const [chats, setChats] = useState<ChatSummary[]>([])
  const [view, dispatch] = useReducer(viewReducer, { state: null, items: [] })
  const [newMode, setNewMode] = useState<AgentMode>("sim")
  const [tab, setTab] = useState<Tab>(readTab)
  const [mobileView, setMobileView] = useState<"chat" | "workspace">("chat")
  const [tools, setTools] = useState<ToolInfo[] | null>(null)
  const [image, setImage] = useState<string | null>(null)
  const [stopping, setStopping] = useState(false)
  const composer = useRef<ComposerHandle>(null)

  const chat = view.state
  const mode: AgentMode = chat?.mode ?? newMode
  const running = chat ? chat.status !== "idle" : false

  // -- server state ------------------------------------------------------------------

  const refreshStatus = useCallback(() => {
    agentApi
      .status()
      .then((s) => {
        setStatus(s)
        setServer("ok")
      })
      .catch((e) => setServer(e instanceof ApiRequestError && e.status === 404 ? "old" : "down"))
  }, [])

  const refreshChats = useCallback(() => {
    agentApi
      .chats()
      .then(setChats)
      .catch(() => {})
  }, [])

  useEffect(() => {
    refreshStatus()
    refreshChats()
    const t = setInterval(refreshStatus, 3000)
    return () => clearInterval(t)
  }, [refreshStatus, refreshChats])

  // The open chat, live over its WebSocket.
  useEffect(() => {
    dispatch({ op: "reset" })
    if (!chatId || server !== "ok") return
    let ws: WebSocket | null = null
    let retry: ReturnType<typeof setTimeout> | undefined
    let closed = false
    const connect = () => {
      ws = new WebSocket(chatSocketUrl(chatId))
      ws.onmessage = (ev) => {
        let event: ChatEvent
        try {
          event = JSON.parse(ev.data as string)
        } catch {
          return
        }
        if (event.op === "error") {
          closed = true
          toast.error(event.error)
          setParams({}, { replace: true })
          return
        }
        dispatch(event)
      }
      ws.onclose = () => {
        if (!closed) retry = setTimeout(connect, 1500)
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(retry)
      ws?.close()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- reconnect only for a new chat or server
  }, [chatId, server === "ok"])

  // Keep the chat list's titles and states current as chats finish.
  const chatStatus = chat?.status
  const chatTitle = chat?.title
  useEffect(() => {
    refreshChats()
  }, [chatStatus, chatTitle, refreshChats])

  useEffect(() => {
    try {
      localStorage.setItem("axolAgentTab", tab)
    } catch {
      /* private window */
    }
    if (tab === "tools" && tools === null) {
      agentApi
        .tools()
        .then((r) => setTools(r.tools))
        .catch(() => setTools([]))
    }
  }, [tab, tools])

  const workspaceVisible = wide || mobileView === "workspace"
  const sim = useSimStream(server === "ok" && workspaceVisible && tab === "sim")

  // -- actions -------------------------------------------------------------------------

  const send = async (text: string): Promise<boolean> => {
    try {
      let id = chatId
      if (!id) {
        const created = await agentApi.newChat(newMode)
        id = created.id
        setParams({ chat: id })
      }
      await agentApi.sendMessage(id, text)
      setMobileView("chat")
      refreshChats()
      return true
    } catch (e) {
      toast.error(errText(e))
      return false
    }
  }

  const stopChat = async () => {
    if (!chatId) return
    setStopping(true)
    try {
      await agentApi.stopChat(chatId)
    } catch (e) {
      toast.error(errText(e))
    } finally {
      setStopping(false)
    }
  }

  const turnOffRobot = async () => {
    try {
      await agentApi.turnOffRobot()
      toast.info("Turned off the robot.")
    } catch (e) {
      toast.error(errText(e))
    } finally {
      refreshStatus()
    }
  }

  const stopAll = async () => {
    try {
      await agentApi.stopAll()
      toast.info("Stopped the agent and its motion.")
    } catch (e) {
      toast.error(errText(e))
    }
  }

  const changeMode = async (next: AgentMode) => {
    if (next === "robot") {
      const ok = window.confirm(
        "The agent will start and drive the real robot. It asks before each motion. Stay near the robot and keep the stop in reach."
      )
      if (!ok) return
    }
    if (!chatId) {
      setNewMode(next)
      return
    }
    try {
      const state = await agentApi.patchChat(chatId, { mode: next })
      dispatch({ op: "state", state })
    } catch (e) {
      toast.error(errText(e))
    }
  }

  const patchChat = async (values: Partial<Pick<ChatState, "model" | "effort" | "approvals">>) => {
    if (!chatId) return
    try {
      const state = await agentApi.patchChat(chatId, values)
      dispatch({ op: "state", state })
    } catch (e) {
      toast.error(errText(e))
    }
  }

  const answer = (toolId: string, approved: boolean, note: string, always: boolean) => {
    if (!chatId) return
    agentApi.answer(chatId, toolId, approved, note, always).catch((e) => toast.error(errText(e)))
  }

  const deleteChat = async (c: ChatSummary) => {
    if (!window.confirm(`Delete the chat "${c.title}"?`)) return
    try {
      await agentApi.deleteChat(c.id)
      if (c.id === chatId) setParams({})
      refreshChats()
    } catch (e) {
      toast.error(errText(e))
    }
  }

  const ask = (text: string) => {
    setMobileView("chat")
    composer.current?.fill(text)
  }

  // -- layout ------------------------------------------------------------------------

  const items = view.items
  const last = items[items.length - 1]
  const showWorking =
    running &&
    (chat?.status === "waiting" ||
      !last ||
      last.kind === "user" ||
      (last.kind === "tool" && !["pending", "running", "approval"].includes(last.status)))
  const scroller = useStickToBottom(items, chatId)
  const busyElsewhere = status?.running && status.running !== chatId ? status.running : null
  const storedHost = localStorage.getItem("axolServerHost") ?? ""
  const showKey = Boolean(status && !status.key.source && chats.length === 0)

  const transcript = (
    <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-1 sm:px-2">
      {chatId && !chat ? (
        <div className="flex h-full items-center justify-center">
          <Loader2 className="size-5 animate-spin text-white/30" />
        </div>
      ) : items.length === 0 ? (
        <Welcome
          mode={mode}
          status={status}
          showKey={showKey}
          onPick={ask}
          onStatus={refreshStatus}
        />
      ) : (
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-3 py-4">
          <ChatTranscript
            items={items}
            waitingFor={chat?.waitingFor ?? null}
            onAnswer={answer}
            onOpenImage={setImage}
          />
          {showWorking && <Working waiting={chat?.status === "waiting"} />}
          {chat?.error && !running && (
            <p className="ml-10 rounded-lg border border-red-400/25 bg-red-400/[0.06] px-3 py-2 text-xs text-red-200">
              {chat.error}
            </p>
          )}
        </div>
      )}
    </div>
  )

  const chatColumn = (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-2">
      <div className="flex items-center gap-2">
        <ChatsMenu
          chats={chats}
          current={chatId}
          title={chat?.title ?? "New chat"}
          onPick={(id) => setParams({ chat: id })}
          onNew={() => setParams({})}
          onDelete={(c) => void deleteChat(c)}
        />
        <ModeToggle
          mode={mode}
          robot={status?.robot ?? null}
          disabled={running}
          onChange={(m) => void changeMode(m)}
        />
        {chatId && (
          <Button
            size="icon"
            variant="ghost"
            className="size-8 shrink-0"
            onClick={() => setParams({})}
            aria-label="New chat"
            title="New chat"
          >
            <Plus />
          </Button>
        )}
      </div>
      {transcript}
      <div className="mx-auto flex w-full max-w-3xl flex-col gap-2">
        {mode === "robot" && (
          <RobotNotice
            robot={status?.robot ?? null}
            approvals={chat?.approvals ?? "ask"}
            onOpen={() => navigate("/control/operations")}
            onTurnOff={turnOffRobot}
          />
        )}
        {busyElsewhere && (
          <div className="flex items-center gap-3 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-xs text-white/60">
            <span className="flex-1">
              Another chat is running. The agent works on one task at a time.
            </span>
            <Button size="sm" variant="outline" onClick={() => setParams({ chat: busyElsewhere })}>
              Open chat
            </Button>
          </div>
        )}
        <Composer
          ref={composer}
          running={running}
          stopping={stopping || chat?.status === "stopping"}
          disabled={server !== "ok" || Boolean(busyElsewhere)}
          placeholder={
            mode === "robot"
              ? "Tell the agent what Axol should do"
              : "Tell the agent what to try in sim"
          }
          onSend={send}
          onStop={() => void stopChat()}
          footer={
            <>
              <span>{MODEL_LABELS[chat?.model ?? status?.config.model ?? ""] ?? chat?.model}</span>
              <span className="hidden sm:inline">Enter to send. Shift+Enter for a new line.</span>
            </>
          }
        />
      </div>
    </div>
  )

  const panel = (() => {
    switch (tab) {
      case "sim":
        return <SimPanel stream={sim} status={status?.sim ?? null} onStatus={refreshStatus} />
      case "skills":
        return <SkillsPanel onAsk={ask} />
      case "worlds":
        return (
          <WorldsPanel
            current={sim.world?.name ?? status?.sim.info?.world ?? null}
            onLoaded={refreshStatus}
            onAsk={ask}
          />
        )
      case "services":
        return <ServicesPanel onChanged={() => setTools(null)} />
      case "memory":
        return <MemoryPanel />
      case "tools":
        return <ToolsPanel tools={tools} pluginErrors={status?.pluginErrors ?? []} />
      case "settings":
        return (
          <SettingsPanel
            status={status}
            chat={chat}
            onStatus={refreshStatus}
            onChat={(v) => void patchChat(v)}
          />
        )
    }
  })()

  const workspace = (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3 lg:max-w-[46%] lg:flex-none lg:basis-[46%] lg:border-l lg:border-white/10 lg:pl-4">
      <div
        role="tablist"
        aria-label="Workspace"
        className="flex shrink-0 gap-1 overflow-x-auto pb-0.5"
      >
        {TABS.map((t) => (
          <button
            key={t.key}
            type="button"
            role="tab"
            aria-selected={tab === t.key}
            onClick={() => setTab(t.key)}
            className={cn(
              "flex h-8 shrink-0 items-center gap-1.5 rounded-lg px-2.5 text-xs font-medium transition-colors",
              tab === t.key
                ? "bg-white/[0.08] text-white"
                : "text-white/50 hover:bg-white/[0.04] hover:text-white/80"
            )}
          >
            <t.icon className="hidden size-3.5 2xl:block" />
            {t.label}
          </button>
        ))}
      </div>
      <div
        className={cn(
          "min-h-0 flex-1",
          tab === "sim" ? "flex flex-col" : "overflow-y-auto overscroll-contain pr-1"
        )}
      >
        {panel}
      </div>
    </div>
  )

  // On axol.almond.bot with no robot address saved, the API calls reach the
  // website itself, which has no agent routes.
  const noHost = server === "old" && !storedHost
  let body
  if (server === "down" || server === "old") {
    body = (
      <div className="mx-auto flex max-w-md flex-col items-center gap-3 py-16 text-center">
        <AlertTriangle className="size-6 text-amber-300" />
        <p className="text-sm text-white/85">
          {noHost
            ? "Connect to the Host Computer"
            : server === "old"
              ? "This robot's software has no agent"
              : "Can't reach the robot's computer"}
        </p>
        <p className="text-xs text-white/50">
          {noHost
            ? "Press Connect on the Overview and enter the robot's address, then open this page again."
            : server === "old"
              ? "Update the software on the robot from the control panel, then open this page again."
              : `Check that the robot is on and that ${storedHost || "this computer"} is the right address, then try again.`}
        </p>
        <div className="flex gap-2">
          <Button
            size="sm"
            variant="outline"
            onClick={() => navigate(noHost ? "/control" : "/control/devices")}
          >
            {noHost ? "Open overview" : "Open devices"}
          </Button>
          <Button size="sm" onClick={refreshStatus}>
            Try again
          </Button>
        </div>
      </div>
    )
  } else if (server === "checking") {
    body = (
      <div className="flex flex-1 items-center justify-center">
        <Loader2 className="size-6 animate-spin text-white/30" />
      </div>
    )
  } else {
    body = (
      <>
        {!wide && (
          <div
            role="tablist"
            aria-label="View"
            className="grid shrink-0 grid-cols-2 gap-1 rounded-lg border border-white/10 bg-white/[0.03] p-0.5"
          >
            {(
              [
                ["chat", "Chat", MessageSquare],
                ["workspace", "Workspace", Box],
              ] as const
            ).map(([key, label, Icon]) => (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={mobileView === key}
                onClick={() => setMobileView(key)}
                className={cn(
                  "flex h-8 items-center justify-center gap-1.5 rounded-md text-xs font-medium",
                  mobileView === key ? "bg-white/[0.1] text-white" : "text-white/50"
                )}
              >
                <Icon className="size-3.5" />
                {label}
                {key === "chat" && chat?.status === "waiting" && mobileView !== "chat" && (
                  <span className="size-1.5 rounded-full bg-amber-400" />
                )}
              </button>
            ))}
          </div>
        )}
        <div className="flex min-h-0 flex-1 gap-4">
          {(wide || mobileView === "chat") && chatColumn}
          {workspaceVisible && workspace}
        </div>
      </>
    )
  }

  return (
    <AppShell
      title="Agent"
      full
      fill
      actions={
        <Button
          size="sm"
          variant="destructive"
          onClick={() => void stopAll()}
          disabled={server !== "ok"}
          title="Stop every chat and any motion the agent started"
        >
          <OctagonX />
          <span className="hidden sm:inline">Stop agent</span>
        </Button>
      }
      safety={<SafetyControl enabled={server === "ok"} />}
      host={{
        dot: server === "ok" ? "ok" : server === "checking" ? "idle" : "err",
        label:
          server === "ok"
            ? storedHost || "Connected"
            : server === "checking"
              ? "Connecting"
              : "Can't reach the robot",
        onClick: () => navigate("/control/devices"),
      }}
    >
      {body}
      <ImageViewer name={image} onClose={() => setImage(null)} />
    </AppShell>
  )
}
