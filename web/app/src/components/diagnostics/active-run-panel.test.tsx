import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it } from "vitest"

import { parsePrompt } from "@/lib/prompt"
import { ActiveRunPanel } from "./diagnostic-actions"
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

describe("parsePrompt", () => {
  it("defaults to Continue", () => {
    expect(parsePrompt("Hold the gripper.")).toEqual({
      text: "Hold the gripper.",
      button: "Continue",
    })
  })

  it("reads a named button", () => {
    expect(parsePrompt("Support both arms. [button: Power-cycle Axol]")).toEqual({
      text: "Support both arms.",
      button: "Power-cycle Axol",
    })
  })
})

describe("ActiveRunPanel", () => {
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

  it("labels the prompt's button", () => {
    act(() =>
      root.render(
        <ActiveRunPanel
          label="Guided zero"
          since={null}
          lines={[]}
          prompt="Support both arms. [button: Power-cycle Axol]"
          busy={false}
          onContinue={() => {}}
          onStop={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("Support both arms.")
    expect(container.textContent).not.toContain("[button:")
    const buttons = [...container.querySelectorAll("button")].map((b) => b.textContent)
    expect(buttons).toContain("Power-cycle Axol ")
  })

  const LONG =
    "Head camera: 24 of 24 spots. Tilt it toward the camera from 2 more sides. " +
    "Hold it higher on your left."

  function buttonNamed(name: string): HTMLButtonElement {
    const found = [...container.querySelectorAll("button")].find((b) =>
      b.textContent?.includes(name)
    )
    if (!found) throw new Error(`no ${name} button`)
    return found
  }

  it("shows the latest line in full and the output on demand", () => {
    act(() =>
      root.render(
        <ActiveRunPanel
          label="Calibrate cameras"
          since={null}
          lines={["Found the table.", "INFO:almond_axol.rt.link:ticks", LONG]}
          prompt={null}
          busy={false}
          onContinue={() => {}}
          onStop={() => {}}
        />
      )
    )
    const latest = container.querySelector("p")
    expect(latest?.textContent).toBe(LONG)
    expect(latest?.className).not.toContain("truncate")
    expect(container.textContent).not.toContain("Found the table.")
    act(() => buttonNamed("Show output").click())
    expect(container.textContent).toContain("Found the table.")
    expect(container.textContent).not.toContain("ticks")
    expect(buttonNamed("Stop")).toBeTruthy()
  })

  it("keeps the result up once the run ends", () => {
    let closed = false
    act(() =>
      root.render(
        <ActiveRunPanel
          label="Calibrate cameras"
          since={null}
          lines={["Recording A saved.", "Left wrist camera: 0.4 px. Failed."]}
          prompt={null}
          busy={false}
          outcome="failed"
          onContinue={() => {}}
          onStop={() => {}}
          onClose={() => {
            closed = true
          }}
        />
      )
    )
    expect(container.textContent).toContain("Failed")
    // The output is open, ending with the run's last line.
    expect(container.textContent).toContain("Left wrist camera: 0.4 px. Failed.")
    expect(container.textContent).toContain("Hide output")
    expect([...container.querySelectorAll("button")].some((b) => b.textContent === " Stop")).toBe(
      false
    )
    act(() => buttonNamed("Close").click())
    expect(closed).toBe(true)
  })

  const guideLine = (guide: unknown) => `@@live ${JSON.stringify({ guide })}`
  const GUIDE = {
    kind: "head",
    aspect: 1.6,
    grid: 4,
    eyes: 2,
    cells: [
      [2, 1, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ],
    // The image's top-right quarter: the robot's right, the operator's left.
    targets: [[1, 0]],
    board: [
      [0.0, 0.0],
      [0.25, 0.0],
      [0.25, 0.25],
    ],
    spots: [3, 14],
    tilts: [1, 4],
  }

  function renderWith(lines: string[], outcome: "finished" | null = null) {
    act(() =>
      root.render(
        <ActiveRunPanel
          label="Calibrate cameras"
          since={null}
          lines={lines}
          prompt={null}
          busy={false}
          outcome={outcome}
          onContinue={() => {}}
          onStop={() => {}}
        />
      )
    )
  }

  it("draws the board guide mirrored, as the operator faces the robot", () => {
    renderWith([guideLine(GUIDE), "Head camera: 3 of 14 spots."])
    const guide = container.querySelector("[data-testid=board-guide]")
    expect(guide).toBeTruthy()
    expect(guide?.textContent).toContain("Spots 3 of 14")
    expect(guide?.textContent).toContain("Tilted sides 1 of 4")
    expect(guide?.textContent).toContain("Move the board here")
    // The image's top-left cell (seen by both eyes) is drawn top right.
    const covered = container.querySelectorAll("[data-cell=covered]")
    expect(covered).toHaveLength(1)
    expect(Number(covered[0].getAttribute("x"))).toBe(120)
    expect(container.querySelectorAll("[data-cell=partial]")).toHaveLength(1)
    // The image's right half is the drawing's left half.
    const target = container.querySelector("[data-target]")
    expect(target?.getAttribute("x")).toBe("0")
    expect(target?.getAttribute("y")).toBe("0")
    // The board at the image's top-left corner is drawn at the top right.
    expect(container.querySelector("[data-board]")?.getAttribute("points")).toBe(
      "160,0 120,0 120,25"
    )
    // The live lines stay out of the output list.
    act(() => buttonNamed("Show output").click())
    expect(container.textContent).not.toContain("@@live")
  })

  it("says when the board isn't seen, and hides the guide once cleared or ended", () => {
    renderWith([guideLine({ ...GUIDE, board: null, targets: [] })])
    expect(container.textContent).toContain("Board not seen")
    expect(container.textContent).not.toContain("Move the board here")
    expect(container.querySelector("[data-board]")).toBeNull()
    renderWith([guideLine(GUIDE), "Enough head camera views.", guideLine(null)])
    expect(container.querySelector("[data-testid=board-guide]")).toBeNull()
    renderWith([guideLine(GUIDE)], "finished")
    expect(container.querySelector("[data-testid=board-guide]")).toBeNull()
  })
})
