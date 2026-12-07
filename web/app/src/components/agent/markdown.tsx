import { Fragment, type ReactNode } from "react"
import { cn } from "@/lib/utils"
import { parseBlocks } from "./markdown-parse"

/**
 * A small Markdown renderer for the agent's replies: paragraphs, headings,
 * lists, code blocks, inline code, bold and links. It builds React nodes
 * (never HTML strings), so nothing the model writes can inject markup.
 */

const INLINE = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\(https?:\/\/[^)\s]+\))/g

export function Inline({ text }: { text: string }) {
  const parts = text.split(INLINE)
  return (
    <>
      {parts.map((part, i) => {
        if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
          return (
            <code
              key={i}
              className="rounded bg-white/[0.08] px-1 py-px font-mono text-[0.85em] text-white/90"
            >
              {part.slice(1, -1)}
            </code>
          )
        }
        if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
          return (
            <strong key={i} className="font-semibold text-white">
              {part.slice(2, -2)}
            </strong>
          )
        }
        const link = part.match(/^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/)
        if (link) {
          return (
            <a
              key={i}
              href={link[2]}
              target="_blank"
              rel="noreferrer"
              className="text-[#eff483] underline-offset-2 hover:underline"
            >
              {link[1]}
            </a>
          )
        }
        return <Fragment key={i}>{part}</Fragment>
      })}
    </>
  )
}

export function CodeBlock({ text, className }: { text: string; className?: string }) {
  return (
    <pre
      className={cn(
        "overflow-x-auto rounded-lg border border-white/10 bg-black/40 p-3 font-mono text-[0.78rem] leading-relaxed text-white/80",
        className
      )}
    >
      {text}
    </pre>
  )
}

export function Markdown({ text, className }: { text: string; className?: string }) {
  const blocks = parseBlocks(text)
  const nodes: ReactNode[] = blocks.map((b, i) => {
    switch (b.kind) {
      case "h":
        return (
          <p key={i} className="font-heading font-semibold text-white">
            <Inline text={b.text} />
          </p>
        )
      case "ul":
        return (
          <ul key={i} className="flex list-disc flex-col gap-1 pl-5 marker:text-white/30">
            {b.items.map((it, j) => (
              <li key={j}>
                <Inline text={it} />
              </li>
            ))}
          </ul>
        )
      case "ol":
        return (
          <ol key={i} className="flex list-decimal flex-col gap-1 pl-5 marker:text-white/40">
            {b.items.map((it, j) => (
              <li key={j}>
                <Inline text={it} />
              </li>
            ))}
          </ol>
        )
      case "code":
        return <CodeBlock key={i} text={b.text} />
      default:
        return (
          <p key={i} className="whitespace-pre-wrap">
            <Inline text={b.text} />
          </p>
        )
    }
  })
  return (
    <div className={cn("flex flex-col gap-2.5 text-sm leading-relaxed", className)}>{nodes}</div>
  )
}
