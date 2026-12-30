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
    "Head camera: 24 of 24 spots. Tilt it 15 degrees toward the camera from 2 more sides. " +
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
    expect(guide?.textContent).toContain("Seen by one eye")
    // The guide says what the progress line would.
    expect(container.querySelector("p")?.textContent ?? "").not.toContain("Head camera:")
    // An older robot sends no tilt or hold: no dial, no hold text.
    expect(container.querySelector("[data-testid=tilt-dial]")).toBeNull()
    expect(container.querySelector("[data-testid=hold-status]")?.textContent).toBe("")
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

  const NEWER = {
    ...GUIDE,
    areas: [9, 12],
    needs: ["spots", "tilts", "areas"],
    hold: { state: "holding", progress: 0.5 },
    // The board's edge on the image's left is nearest the camera.
    tilt: { angle: 22.5, direction: 180, new: true },
    tilt_min: 15,
    tilt_done: [0],
    time_left: 254,
  }

  it("shows every requirement still missing", () => {
    renderWith([guideLine({ ...NEWER, needs: ["tilts", "areas"], spots: [14, 14] })])
    const needs = [...container.querySelectorAll("[data-need]")].map((n) => [
      n.textContent,
      n.getAttribute("data-need"),
    ])
    expect(needs).toEqual([
      ["Spots 14 of 14", "done"],
      ["Tilted sides 1 of 4", "open"],
      ["Grid squares 9 of 12", "open"],
    ])
    expect(container.textContent).toContain("Time left 4:14")
    expect(container.textContent).toContain("until the dot crosses the ring")
    // Enough squares, but a quarter is still missing.
    renderWith([guideLine({ ...NEWER, areas: [12, 12] })])
    expect(container.textContent).toContain("Board in the amber areas")
    // No tilt hint once the sides are done.
    renderWith([guideLine({ ...NEWER, needs: ["spots"], tilts: [4, 4] })])
    expect(container.textContent).not.toContain("dot crosses the ring")
  })

  it("draws the tilt mirrored, with the sides done", () => {
    renderWith([guideLine(NEWER)])
    const dial = container.querySelector("[data-testid=tilt-dial]")
    expect(dial).toBeTruthy()
    // 22.5 of the dial's 30 degrees, toward the image's left: the operator's right.
    const dot = dial?.querySelector("[data-tilt-now]")
    expect(dot?.getAttribute("data-tilt-now")).toBe("new")
    expect(Number(dot?.getAttribute("cx"))).toBeCloseTo(20.25)
    expect(Number(dot?.getAttribute("cy"))).toBeCloseTo(0)
    expect(dial?.querySelectorAll("[data-tilt-done]")).toHaveLength(1)
    renderWith([guideLine({ ...NEWER, tilt: { angle: 20, direction: 0, new: false } })])
    expect(container.querySelector("[data-tilt-now]")?.getAttribute("data-tilt-now")).toBe("have")
    renderWith([guideLine({ ...NEWER, tilt: { angle: 8, direction: 0, new: false } })])
    expect(container.querySelector("[data-tilt-now]")?.getAttribute("data-tilt-now")).toBe("under")
    renderWith([
      guideLine({ ...NEWER, tilt: null, board: null, hold: { state: "none", progress: 0 } }),
    ])
    expect(container.querySelector("[data-tilt-now]")).toBeNull()
  })

  it("shows how the hold goes on the board outline", () => {
    renderWith([guideLine(NEWER)])
    const status = () => container.querySelector("[data-testid=hold-status]")?.textContent
    const board = () => container.querySelector("[data-board]")?.getAttribute("data-hold")
    expect(board()).toBe("holding")
    expect(status()).toBe("Hold the board still")
    expect(container.querySelector("[data-hold-ring]")?.getAttribute("stroke-dasharray")).toBe(
      "0.5 1"
    )
    renderWith([guideLine({ ...NEWER, hold: { state: "captured", progress: 1 } })])
    expect(board()).toBe("captured")
    expect(status()).toBe("Spot added. Move to a new spot.")
    expect(container.querySelector("[data-hold-ring]")).toBeNull()
    renderWith([guideLine({ ...NEWER, hold: { state: "same", progress: 1 } })])
    expect(board()).toBe("same")
    expect(status()).toBe("You have this spot. Move or turn the board.")
  })

  it("draws a wrist camera's guide as its image, not mirrored", () => {
    const wrist = {
      ...GUIDE,
      kind: "wrist",
      side: "right",
      eyes: 1,
      spots: [4, 16],
      hold: { state: "same", progress: 1 },
    }
    renderWith([guideLine(wrist)])
    const guide = container.querySelector("[data-testid=board-guide]")
    expect(guide?.getAttribute("data-kind")).toBe("wrist")
    expect(guide?.textContent).toContain("Right wrist camera")
    expect(guide?.textContent).toContain("Views 4 of 16")
    expect(guide?.textContent).toContain("Tilted views 1 of 4")
    expect(guide?.textContent).toContain("Aim so the board is here")
    expect(guide?.textContent).not.toContain("Your left")
    expect(container.querySelector("[data-testid=hold-status]")?.textContent).toBe(
      "You have this view. Move or turn the camera."
    )
    // The image's top-left corner stays at the top left.
    expect(container.querySelector("[data-board]")?.getAttribute("points")).toBe("0,0 40,0 40,25")
    // The image's right half is the drawing's right half.
    expect(container.querySelector("[data-target]")?.getAttribute("x")).toBe("80")
    // Held still, the arm holds itself: the operator lets go of it.
    const status = () => container.querySelector("[data-testid=hold-status]")?.textContent
    renderWith([guideLine({ ...wrist, hold: { state: "moving", progress: 0 } })])
    expect(status()).toBe("Hold the camera still")
    renderWith([guideLine({ ...wrist, hold: { state: "holding", progress: 0.2 } })])
    expect(status()).toBe("Let go. The arm holds itself.")
  })

  const TABLE = {
    kind: "table",
    aspect: 1.6,
    board: [
      [0, 0],
      [0.25, 0],
      [0.25, 0.25],
    ],
    previous: [
      [
        [0.5, 0.5],
        [0.75, 0.5],
        [0.75, 0.75],
      ],
    ],
    zone: [
      [0.2, 0.2],
      [0.8, 0.2],
      [0.8, 0.8],
    ],
    checks: [
      { label: "Board seen", ok: true },
      { label: "Flat on the table", ok: true },
      { label: "Moved from the last place", ok: false },
    ],
    ready: false,
  }

  it("draws the table step turned, with the robot at the top", () => {
    renderWith([guideLine(TABLE)])
    const guide = container.querySelector("[data-testid=board-guide]")
    expect(guide?.getAttribute("data-kind")).toBe("table")
    expect(guide?.textContent).toContain("Robot")
    expect(guide?.textContent).toContain("Keep the board here")
    expect(guide?.textContent).toContain("Last place")
    expect(guide?.textContent).toContain("Move the board until every item has a check.")
    const open = container.querySelectorAll("[data-need=open]")
    expect([...open].map((li) => li.textContent)).toEqual(["Moved from the last place"])
    // The image's top-left corner is drawn at the bottom right.
    const board = container.querySelector("[data-board]")
    expect(board?.getAttribute("points")).toBe("160,100 120,100 120,75")
    expect(board?.getAttribute("data-ready")).toBe("no")
    expect(container.querySelectorAll("[data-previous]")).toHaveLength(1)
    renderWith([guideLine({ ...TABLE, ready: true, checks: [{ label: "Board seen", ok: true }] })])
    expect(container.querySelector("[data-board]")?.getAttribute("data-ready")).toBe("yes")
    expect(container.textContent).toContain("The board is in a good place. Press Continue.")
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
