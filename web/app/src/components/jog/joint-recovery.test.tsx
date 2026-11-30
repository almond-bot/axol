import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { JogRecoveryJoint } from "@/lib/jog"
import { JointRecoveryCard } from "./jog-workspace"

// Lets React's act() flush updates outside a test renderer.
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root
let container: HTMLDivElement

beforeEach(() => {
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

const rad = (deg: number) => (deg * Math.PI) / 180

function joint(overrides: Partial<JogRecoveryJoint> = {}): JogRecoveryJoint {
  return {
    arm: "right",
    joint: "wrist_3",
    reading: rad(178.5),
    moved: 0,
    travel: rad(45),
    engaged: false,
    moving: 0,
    blocked: 0,
    blockedBy: null,
    found: false,
    angle: null,
    error: null,
    ...overrides,
  }
}

function render(joints: JogRecoveryJoint[], onTurn = vi.fn()) {
  act(() => root.render(<JointRecoveryCard joints={joints} onTurn={onTurn} />))
  return onTurn
}

const button = (label: string) =>
  container.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`)!

describe("JointRecoveryCard", () => {
  it("shows the joint, its motor reading and that its position is unknown", () => {
    render([joint()])
    const row = container.querySelector('[data-testid="recovery-right-wrist_3"]')!
    expect(row.textContent).toContain("Right wrist 3")
    expect(row.textContent).toContain("Motor 178.5°")
    expect(row.textContent).toContain("Position unknown.")
    expect(container.textContent).toContain("When every joint shows Found")
  })

  it("turns the joint only while a button is held", () => {
    const onTurn = render([joint()])
    const minus = button("Turn right wrist 3 minus")
    act(() => {
      minus.dispatchEvent(new KeyboardEvent("keydown", { bubbles: true, key: " " }))
    })
    expect(onTurn).toHaveBeenLastCalledWith({ arm: "right", joint: "wrist_3", direction: -1 })
    act(() => {
      minus.dispatchEvent(new KeyboardEvent("keyup", { bubbles: true, key: " " }))
    })
    expect(onTurn).toHaveBeenLastCalledWith(null)
  })

  it("blocks the way into the end stop and says to turn the other way", () => {
    render([joint({ blocked: 1, blockedBy: "stop" })])
    expect(button("Turn right wrist 3 plus").disabled).toBe(true)
    expect(button("Turn right wrist 3 minus").disabled).toBe(false)
    expect(container.textContent).toContain("Stopped against the end stop. Turn the other way.")
  })

  it("says when the position is found and how to start the arms", () => {
    render([joint({ reading: rad(160), found: true, angle: rad(70) })])
    expect(container.textContent).toContain("Found at 70°.")
    expect(container.textContent).toContain("Press Stop, then Start to start the arms.")
  })
})
