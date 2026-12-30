/**
 * The agent's replies with the bit of Markdown Claude writes: paragraphs,
 * bullet and numbered lists, headings (shown as a bold line), **bold**,
 * *italic* and `code`. Everything else shows as written. It builds React
 * elements, never HTML, so nothing in a reply can inject markup.
 */
import type { ReactNode } from "react"
import { blocks } from "@/lib/agent-markdown"
import { cn } from "@/lib/utils"

// Emphasis starts and ends at a word's edge, so names such as axol_desk
// keep their underscores.
const INLINE =
  /(\*\*[^*\n]+?\*\*|(?<!\w)__[^_\n]+?__(?!\w)|`[^`\n]+`|(?<![\w*])\*[^*\s][^*\n]*?\*(?![\w*])|(?<!\w)_[^_\s][^_\n]*?_(?!\w))/

/** ``text`` with **bold**, *italic* and `code` as elements. */
function inline(text: string): ReactNode[] {
  return text
    .split(INLINE)
    .filter((part) => part !== "")
    .map((part, i) => {
      if (
        (part.startsWith("**") && part.endsWith("**")) ||
        (part.startsWith("__") && part.endsWith("__"))
      )
        return (
          <strong key={i} className="font-semibold text-white/95">
            {part.slice(2, -2)}
          </strong>
        )
      if (part.startsWith("`") && part.endsWith("`") && part.length > 2)
        return (
          <code key={i} className="rounded bg-white/10 px-1 font-mono text-[0.85em]">
            {part.slice(1, -1)}
          </code>
        )
      if (
        part.length > 2 &&
        ((part.startsWith("*") && part.endsWith("*")) ||
          (part.startsWith("_") && part.endsWith("_")))
      )
        return <em key={i}>{part.slice(1, -1)}</em>
      return part
    })
}

export function AgentText({ text, className }: { text: string; className?: string }) {
  return (
    <div className={cn("flex flex-col gap-2 text-sm text-white/85", className)}>
      {blocks(text).map((block, i) => {
        if (block.kind === "h")
          return (
            <p key={i} className="font-semibold text-white/95">
              {inline(block.text)}
            </p>
          )
        if (block.kind === "p")
          return (
            <p key={i} className="whitespace-pre-wrap">
              {block.lines.map((line, j) => (
                <span key={j}>
                  {j > 0 && "\n"}
                  {inline(line)}
                </span>
              ))}
            </p>
          )
        const List = block.kind === "ul" ? "ul" : "ol"
        return (
          <List
            key={i}
            className={cn(
              "flex flex-col gap-1 pl-5",
              block.kind === "ul" ? "list-disc" : "list-decimal"
            )}
          >
            {block.items.map((item, j) => (
              <li key={j}>{inline(item)}</li>
            ))}
          </List>
        )
      })}
    </div>
  )
}
