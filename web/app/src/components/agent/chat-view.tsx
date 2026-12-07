import { useEffect, useState, type ComponentType } from "react"
import {
  AlertTriangle,
  Ban,
  Bot,
  Box,
  Brain,
  Camera,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Hand,
  Info,
  Loader2,
  Move,
  Package,
  Plug,
  Puzzle,
  Settings2,
  Sparkles,
  X,
  XCircle,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { cn } from "@/lib/utils"
import { imageUrl, toolLabel, toolSummary, type ChatItem, type ToolItem } from "@/lib/agent-api"
import { CodeBlock, Markdown } from "./markdown"

const GROUP_ICONS: Record<string, ComponentType<{ className?: string }>> = {
  system: Bot,
  arms: Hand,
  base: Move,
  perception: Camera,
  sim: Box,
  settings: Settings2,
  code: Code2,
  skills: Sparkles,
  parcels: Package,
  connectors: Plug,
  memory: Brain,
  plugins: Puzzle,
}

export function ChatTranscript({
  items,
  waitingFor,
  onAnswer,
  onOpenImage,
}: {
  items: ChatItem[]
  waitingFor: string | null
  onAnswer: (toolId: string, approved: boolean, note: string, always: boolean) => void
  onOpenImage: (name: string) => void
}) {
  return (
    <div className="flex flex-col gap-3">
      {items.map((item) => {
        switch (item.kind) {
          case "user":
            return <UserMessage key={item.id} text={item.text} />
          case "text":
            return item.text.trim() ? (
              <div key={item.id} className="flex gap-3">
                <AgentAvatar />
                <div className="min-w-0 flex-1 pt-0.5 text-white/85">
                  <Markdown text={item.text} />
                  {item.stopped && <p className="mt-1 text-xs text-white/35">Stopped</p>}
                </div>
              </div>
            ) : null
          case "thinking":
            return <Thinking key={item.id} text={item.text} />
          case "notice":
            return <Notice key={item.id} level={item.level} text={item.text} />
          case "tool":
            return (
              <ToolCard
                key={item.id}
                item={item}
                waiting={waitingFor === item.id}
                onAnswer={onAnswer}
                onOpenImage={onOpenImage}
              />
            )
          default:
            return null
        }
      })}
    </div>
  )
}

function AgentAvatar() {
  return (
    <div className="flex size-7 shrink-0 items-center justify-center rounded-full border border-[#eff483]/25 bg-[#eff483]/10">
      <Bot className="size-4 text-[#eff483]" />
    </div>
  )
}

function UserMessage({ text }: { text: string }) {
  return (
    <div className="flex justify-end pt-2">
      <div className="max-w-[85%] rounded-2xl rounded-br-md border border-white/10 bg-white/[0.07] px-4 py-2.5 text-sm whitespace-pre-wrap text-white">
        {text}
      </div>
    </div>
  )
}

function Thinking({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  if (!text.trim()) return null
  const first = text.trim().split("\n")[0]
  return (
    <div className="ml-10">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex max-w-full items-center gap-1.5 text-left text-xs text-white/40 hover:text-white/70"
      >
        {open ? (
          <ChevronDown className="size-3.5 shrink-0" />
        ) : (
          <ChevronRight className="size-3.5 shrink-0" />
        )}
        <Brain className="size-3.5 shrink-0" />
        <span className={cn("min-w-0", !open && "truncate")}>{open ? "Thinking" : first}</span>
      </button>
      {open && (
        <div className="mt-1.5 border-l border-white/10 pl-3 text-xs leading-relaxed whitespace-pre-wrap text-white/45">
          {text}
        </div>
      )}
    </div>
  )
}

function Notice({ level, text }: { level: "info" | "warn" | "error"; text: string }) {
  const Icon = level === "error" ? XCircle : level === "warn" ? AlertTriangle : Info
  return (
    <div
      className={cn(
        "flex items-start gap-2 rounded-lg border px-3 py-2 text-xs",
        level === "error"
          ? "border-red-400/25 bg-red-400/[0.06] text-red-200"
          : level === "warn"
            ? "border-amber-400/25 bg-amber-400/[0.05] text-amber-100"
            : "border-white/10 bg-white/[0.02] text-white/55"
      )}
    >
      <Icon className="mt-px size-3.5 shrink-0" />
      <span>{text}</span>
    </div>
  )
}

function StatusChip({ item }: { item: ToolItem }) {
  const base = "flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[0.7rem]"
  switch (item.status) {
    case "pending":
      return (
        <span className={cn(base, "text-white/45")}>
          <Loader2 className="size-3 animate-spin" />
          Preparing
        </span>
      )
    case "approval":
      return <span className={cn(base, "bg-amber-400/15 text-amber-200")}>Needs approval</span>
    case "running":
      return (
        <span className={cn(base, "text-[#eff483]")}>
          <Loader2 className="size-3 animate-spin" />
          Running
        </span>
      )
    case "done":
      return (
        <span className={cn(base, "text-emerald-300/90")}>
          <Check className="size-3" />
          {item.duration != null && item.duration >= 0.1 ? `${item.duration.toFixed(1)} s` : "Done"}
        </span>
      )
    case "error":
      return <span className={cn(base, "bg-red-400/10 text-red-300")}>Failed</span>
    case "declined":
      return <span className={cn(base, "bg-white/[0.06] text-white/55")}>Declined</span>
    default:
      return <span className={cn(base, "text-white/40")}>Not run</span>
  }
}

function ToolCard({
  item,
  waiting,
  onAnswer,
  onOpenImage,
}: {
  item: ToolItem
  waiting: boolean
  onAnswer: (toolId: string, approved: boolean, note: string, always: boolean) => void
  onOpenImage: (name: string) => void
}) {
  const [open, setOpen] = useState(false)
  const Icon = GROUP_ICONS[item.group] ?? Puzzle
  const summary = toolSummary(item.name, item.input)
  const images = item.images ?? []
  const code =
    item.input && typeof item.input.code === "string" ? (item.input.code as string) : null
  const failed = item.status === "error"
  return (
    <div className="ml-10">
      <div
        className={cn(
          "overflow-hidden rounded-xl border bg-white/[0.02]",
          item.status === "approval"
            ? "border-amber-400/40 bg-amber-400/[0.03]"
            : failed
              ? "border-red-400/20"
              : "border-white/10"
        )}
      >
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          className="flex w-full items-center gap-2.5 px-3 py-2 text-left hover:bg-white/[0.02]"
          aria-expanded={open}
        >
          <Icon className={cn("size-4 shrink-0", failed ? "text-red-300/80" : "text-white/45")} />
          <span className="shrink-0 text-[0.8rem] font-medium text-white/85">
            {toolLabel(item.name)}
          </span>
          <span className="min-w-0 flex-1 truncate text-[0.8rem] text-white/45">{summary}</span>
          <StatusChip item={item} />
          {open ? (
            <ChevronDown className="size-3.5 shrink-0 text-white/30" />
          ) : (
            <ChevronRight className="size-3.5 shrink-0 text-white/30" />
          )}
        </button>

        {item.status === "approval" && waiting && (
          <Approval item={item} summary={summary} onAnswer={onAnswer} />
        )}

        {!open && failed && item.output && (
          <p className="line-clamp-2 border-t border-white/5 px-3 py-2 text-xs text-red-200/80">
            {item.output}
          </p>
        )}

        {images.length > 0 && (
          <div className="flex gap-2 overflow-x-auto border-t border-white/5 p-2">
            {images.map((name) => (
              <button
                type="button"
                key={name}
                onClick={() => onOpenImage(name)}
                className="h-32 shrink-0 overflow-hidden rounded-lg border border-white/10 bg-black/40 transition-opacity hover:opacity-90 sm:h-40"
              >
                <img
                  src={imageUrl(name)}
                  alt="What the robot saw"
                  className="h-full w-auto"
                  loading="lazy"
                />
              </button>
            ))}
          </div>
        )}

        {open && (
          <div className="flex flex-col gap-2 border-t border-white/5 p-3">
            {code ? (
              <CodeBlock text={code} className="max-h-80" />
            ) : item.input && Object.keys(item.input).length > 0 ? (
              <CodeBlock text={JSON.stringify(item.input, null, 2)} className="max-h-60" />
            ) : item.inputText ? (
              <CodeBlock text={item.inputText} className="max-h-60" />
            ) : null}
            {item.progress && <CodeBlock text={item.progress} className="max-h-40" />}
            {item.output && (
              <pre
                className={cn(
                  "max-h-80 overflow-auto rounded-lg bg-black/30 p-3 font-mono text-[0.75rem] leading-relaxed whitespace-pre-wrap",
                  failed ? "text-red-200/85" : "text-white/65"
                )}
              >
                {item.output}
              </pre>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

function Approval({
  item,
  summary,
  onAnswer,
}: {
  item: ToolItem
  summary: string
  onAnswer: (toolId: string, approved: boolean, note: string, always: boolean) => void
}) {
  const [note, setNote] = useState("")
  const [always, setAlways] = useState(false)
  const [busy, setBusy] = useState(false)
  const label = toolLabel(item.name)
  const answer = (approved: boolean) => {
    setBusy(true)
    onAnswer(item.id, approved, note, always && approved)
  }
  return (
    <div className="flex flex-col gap-3 border-t border-amber-400/20 p-3">
      <p className="text-sm text-amber-50/90">
        Allow this step? <span className="font-medium">{label}</span>
        {summary ? `: ${summary}` : ""}
      </p>
      <Input
        value={note}
        onChange={(e) => setNote(e.target.value)}
        placeholder="Note for the agent (optional)"
        aria-label="Note for the agent"
      />
      <div className="flex flex-wrap items-center gap-2">
        <Button size="sm" onClick={() => answer(true)} disabled={busy}>
          <Check />
          Allow
        </Button>
        <Button size="sm" variant="outline" onClick={() => answer(false)} disabled={busy}>
          <Ban />
          Decline
        </Button>
        <label className="ml-auto flex cursor-pointer items-center gap-2 text-xs text-white/55 select-none">
          <input
            type="checkbox"
            checked={always}
            onChange={(e) => setAlways(e.target.checked)}
            className="accent-[#eff483]"
          />
          Always allow in this chat
        </label>
      </div>
    </div>
  )
}

/** A full-size view of one picture. */
export function ImageViewer({ name, onClose }: { name: string | null; onClose: () => void }) {
  useEffect(() => {
    if (!name) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [name, onClose])
  if (!name) return null
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <button
        type="button"
        onClick={onClose}
        aria-label="Close picture"
        className="absolute top-4 right-4 flex size-9 items-center justify-center rounded-full bg-white/10 text-white hover:bg-white/20"
      >
        <X className="size-5" />
      </button>
      <img
        src={imageUrl(name)}
        alt="What the robot saw"
        className="max-h-full max-w-full rounded-lg border border-white/10"
        onClick={(e) => e.stopPropagation()}
      />
    </div>
  )
}
