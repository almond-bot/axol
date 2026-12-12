import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { blocks } from "@/lib/agent-markdown"
import { AgentText } from "./agent-text"

// eslint-disable-next-line @typescript-eslint/no-explicit-any
;(globalThis as any).IS_REACT_ACT_ENVIRONMENT = true

const REPLY = `I couldn't pick up the glasses.

- **Where they are:** folded on the white desk.
- **What I tried:** \`line_up\`, then
  \`pick\`.

1. Slide them closer.
2. Try *again*.`

describe("AgentText", () => {
  let container: HTMLDivElement
  let root: Root
  beforeEach(() => {
    container = document.createElement("div")
    document.body.appendChild(container)
    root = createRoot(container)
  })
  afterEach(() => {
    act(() => root.unmount())
    container.remove()
  })

  it("splits a reply into paragraphs and lists", () => {
    expect(blocks(REPLY).map((b) => b.kind)).toEqual(["p", "ul", "ol"])
    const list = blocks(REPLY)[1]
    expect(list.kind === "ul" && list.items[1]).toBe("**What I tried:** `line_up`, then `pick`.")
    expect(blocks("## Done\nAll set.").map((b) => b.kind)).toEqual(["h", "p"])
  })

  it("shows bold, italic, code and lists instead of their marks", async () => {
    await act(async () => root.render(<AgentText text={REPLY} />))
    expect(container.textContent).not.toContain("**")
    expect(container.textContent).not.toContain("`")
    expect(container.querySelectorAll("ul > li")).toHaveLength(2)
    expect(container.querySelectorAll("ol > li")).toHaveLength(2)
    expect(container.querySelector("strong")?.textContent).toBe("Where they are:")
    expect(container.querySelector("code")?.textContent).toBe("line_up")
    expect(container.querySelector("em")?.textContent).toBe("again")
  })

  it("never turns a reply into markup", async () => {
    await act(async () => root.render(<AgentText text={'<img src=x onerror="alert(1)"> **hi**'} />))
    expect(container.querySelector("img")).toBeNull()
    expect(container.textContent).toContain('<img src=x onerror="alert(1)">')
  })

  it("leaves a lone star or a product name with underscores alone", async () => {
    await act(async () => root.render(<AgentText text={"5 * 3 at axol_desk and left_arm"} />))
    expect(container.textContent).toBe("5 * 3 at axol_desk and left_arm")
  })
})
