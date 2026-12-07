import { forwardRef, useEffect, useImperativeHandle, useRef, useState, type ReactNode } from "react"
import { ArrowUp, Loader2, Square } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

export interface ComposerHandle {
  /** Put text in the box (replacing what is there) and focus it. */
  fill: (text: string) => void
}

/** The message box: Enter sends, Shift+Enter adds a line. While the agent
 *  works, the send button becomes Stop. */
export const Composer = forwardRef<
  ComposerHandle,
  {
    running: boolean
    stopping: boolean
    disabled?: boolean
    placeholder: string
    footer?: ReactNode
    onSend: (text: string) => Promise<boolean>
    onStop: () => void
  }
>(function Composer({ running, stopping, disabled, placeholder, footer, onSend, onStop }, ref) {
  const [text, setText] = useState("")
  const [sending, setSending] = useState(false)
  const box = useRef<HTMLTextAreaElement>(null)

  useImperativeHandle(ref, () => ({
    fill: (value: string) => {
      setText(value)
      requestAnimationFrame(() => {
        const el = box.current
        if (!el) return
        el.focus()
        el.setSelectionRange(value.length, value.length)
      })
    },
  }))

  // Grow with the text, up to about ten lines.
  useEffect(() => {
    const el = box.current
    if (!el) return
    el.style.height = "auto"
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`
  }, [text])

  const send = async () => {
    const value = text.trim()
    if (!value || running || sending || disabled) return
    setSending(true)
    const ok = await onSend(value)
    setSending(false)
    if (ok) setText("")
  }

  return (
    <div className="flex flex-col gap-1.5">
      <div
        className={cn(
          "flex items-end gap-2 rounded-2xl border bg-white/[0.04] p-2 pl-4 transition-colors focus-within:border-white/25",
          disabled ? "border-white/5 opacity-60" : "border-white/12"
        )}
      >
        <textarea
          ref={box}
          value={text}
          rows={1}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              void send()
            }
          }}
          placeholder={placeholder}
          disabled={disabled}
          aria-label="Message the agent"
          className="max-h-60 min-h-9 flex-1 resize-none bg-transparent py-1.5 text-base leading-relaxed text-white outline-none placeholder:text-white/30 sm:text-sm"
        />
        {running ? (
          <Button
            size="icon"
            variant="secondary"
            onClick={onStop}
            disabled={stopping}
            aria-label="Stop the agent"
            title="Stop the agent and any motion it started"
            className="size-9 shrink-0 rounded-xl"
          >
            {stopping ? <Loader2 className="animate-spin" /> : <Square className="fill-current" />}
          </Button>
        ) : (
          <Button
            size="icon"
            onClick={() => void send()}
            disabled={!text.trim() || sending || disabled}
            aria-label="Send message"
            className="size-9 shrink-0 rounded-xl"
          >
            {sending ? <Loader2 className="animate-spin" /> : <ArrowUp />}
          </Button>
        )}
      </div>
      {footer && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 px-2 text-[0.7rem] text-white/35">
          {footer}
        </div>
      )}
    </div>
  )
})
