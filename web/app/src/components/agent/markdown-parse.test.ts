import { describe, expect, it } from "vitest"

import { parseBlocks } from "./markdown-parse"

describe("parseBlocks", () => {
  it("splits paragraphs on blank lines and keeps line breaks inside one", () => {
    expect(parseBlocks("One\ntwo\n\nThree")).toEqual([
      { kind: "p", text: "One\ntwo" },
      { kind: "p", text: "Three" },
    ])
  })

  it("reads headings", () => {
    expect(parseBlocks("## Result\nIt worked.")).toEqual([
      { kind: "h", level: 2, text: "Result" },
      { kind: "p", text: "It worked." },
    ])
  })

  it("groups list items, across blank lines, and joins indented continuations", () => {
    expect(parseBlocks("- red\n- blue\n  and green\n\n- yellow\n\n1. first\n2) second")).toEqual([
      { kind: "ul", items: ["red", "blue and green", "yellow"] },
      { kind: "ol", items: ["first", "second"] },
    ])
  })

  it("keeps fenced code as is, including blank lines and markup", () => {
    const src = "Run this:\n```python\n# not a heading\n\n- not a list\n```\nDone."
    expect(parseBlocks(src)).toEqual([
      { kind: "p", text: "Run this:" },
      { kind: "code", lang: "python", text: "# not a heading\n\n- not a list" },
      { kind: "p", text: "Done." },
    ])
  })

  it("closes an unterminated fence at the end", () => {
    expect(parseBlocks("```\nx = 1")).toEqual([{ kind: "code", lang: "", text: "x = 1" }])
  })

  it("handles Windows line endings", () => {
    expect(parseBlocks("a\r\n\r\nb")).toEqual([
      { kind: "p", text: "a" },
      { kind: "p", text: "b" },
    ])
  })
})
