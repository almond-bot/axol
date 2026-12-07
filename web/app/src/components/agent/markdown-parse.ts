/** Splits the agent's Markdown into blocks: paragraphs, headings, lists and
 *  code. Rendering is in markdown.tsx. */

export type Block =
  | { kind: "p"; text: string }
  | { kind: "h"; level: number; text: string }
  | { kind: "ul" | "ol"; items: string[] }
  | { kind: "code"; lang: string; text: string }

export function parseBlocks(source: string): Block[] {
  const lines = source.replace(/\r\n/g, "\n").split("\n")
  const blocks: Block[] = []
  let para: string[] = []
  const flush = () => {
    if (para.length) blocks.push({ kind: "p", text: para.join("\n") })
    para = []
  }
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    const fence = line.match(/^\s*```(\S*)/)
    if (fence) {
      flush()
      const body: string[] = []
      i++
      while (i < lines.length && !/^\s*```/.test(lines[i])) body.push(lines[i++])
      blocks.push({ kind: "code", lang: fence[1], text: body.join("\n") })
      continue
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/)
    if (heading) {
      flush()
      blocks.push({ kind: "h", level: heading[1].length, text: heading[2] })
      continue
    }
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/)
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/)
    if (bullet || numbered) {
      flush()
      const kind = bullet ? "ul" : "ol"
      const last = blocks[blocks.length - 1]
      const text = (bullet ?? numbered)![1]
      if (last && last.kind === kind) last.items.push(text)
      else blocks.push({ kind, items: [text] })
      continue
    }
    if (!line.trim()) {
      flush()
      continue
    }
    // A continuation line of a list item.
    const last = blocks[blocks.length - 1]
    if (
      !para.length &&
      last &&
      (last.kind === "ul" || last.kind === "ol") &&
      /^\s{2,}/.test(line)
    ) {
      last.items[last.items.length - 1] += ` ${line.trim()}`
      continue
    }
    para.push(line)
  }
  flush()
  return blocks
}
