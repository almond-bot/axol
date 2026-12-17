/** The blocks of an agent reply: paragraphs, headings and lists (see
 * components/teleop/agent-text.tsx, which draws them). */

export type Block =
  | { kind: "p"; lines: string[] }
  | { kind: "h"; text: string }
  | { kind: "ul" | "ol"; items: string[] }

const BULLET = /^\s*[-*•]\s+(.*)$/
const NUMBER = /^\s*\d+[.)]\s+(.*)$/
const HEADING = /^\s*#{1,6}\s+(.*)$/

/** A reply split into paragraphs, headings and lists. */
export function blocks(text: string): Block[] {
  const out: Block[] = []
  const last = () => out[out.length - 1]
  for (const line of text.replace(/\r\n?/g, "\n").split("\n")) {
    const bullet = BULLET.exec(line)
    const number = bullet ? null : NUMBER.exec(line)
    const heading = HEADING.exec(line)
    if (!line.trim()) {
      out.push({ kind: "p", lines: [] })
    } else if (heading) {
      out.push({ kind: "h", text: heading[1] })
    } else if (bullet || number) {
      const kind = bullet ? "ul" : "ol"
      const item = (bullet ?? number)![1]
      const prev = last()
      if (prev && prev.kind === kind) prev.items.push(item)
      else out.push({ kind, items: [item] })
    } else {
      const prev = last()
      if (prev && prev.kind === "p") prev.lines.push(line)
      else if (prev && (prev.kind === "ul" || prev.kind === "ol") && /^\s+\S/.test(line)) {
        // An indented line continues the list item above it.
        prev.items[prev.items.length - 1] += ` ${line.trim()}`
      } else out.push({ kind: "p", lines: [line] })
    }
  }
  return out.filter((b) => b.kind !== "p" || b.lines.length > 0)
}
