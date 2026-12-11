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
const JOINTS = ["shoulder_1", "shoulder_2", "shoulder_3", "elbow", "wrist_1", "wrist_2", "wrist_3"]

/** Both arms' joints, the right wrist 3 unknown, with overrides per "arm-joint". */
function joints(overrides: Record<string, Partial<JogRecoveryJoint>> = {}): JogRecoveryJoint[] {
  return (["left", "right"] as const).flatMap((arm) =>
    JOINTS.map((joint): JogRecoveryJoint => {
      const unknown = arm === "right" && joint === "wrist_3"
      return {
        arm,
        joint,
        unknown,
        angle: unknown ? null : rad(10),
        moving: 0,
        blocked: 0,
        blockedBy: null,
        ...(unknown
          ? { reading: rad(178.5), moved: 0, travel: rad(45), found: false, foundAngle: null }
          : {}),
        ...overrides[`${arm}-${joint}`],
      }
    })
  )
}

function render(list: JogRecoveryJoint[], onTurn = vi.fn()) {
  act(() => root.render(<JointRecoveryCard joints={list} onTurn={onTurn} />))
  return onTurn
}

const button = (label: string) =>
  container.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`)!
const row = (id: string) => container.querySelector(`[data-testid="recovery-${id}"]`)

describe("JointRecoveryCard", () => {
  it("opens on the arm with the unknown joint and lists all its joints", () => {
    render(joints())
    expect(container.textContent).toContain("where the right wrist 3 is")
    expect(row("right-shoulder_1")?.textContent).toContain("Right shoulder 1")
    expect(row("right-shoulder_1")?.textContent).toContain("10.0°")
    expect(row("right-wrist_3")?.textContent).toContain("Unknown")
    expect(row("right-wrist_3")?.textContent).toContain("Motor 178.5°")
    expect(row("left-elbow")).toBeNull()
    expect(container.textContent).toContain("When the wrist shows Found")
  })

  it("turns any joint only while a button is held", () => {
    const onTurn = render(joints())
    const minus = button("Turn right elbow minus")
    act(() => {
      minus.dispatchEvent(new KeyboardEvent("keydown", { bubbles: true, key: " " }))
    })
    expect(onTurn).toHaveBeenLastCalledWith({ arm: "right", joint: "elbow", direction: -1 })
    act(() => {
      minus.dispatchEvent(new KeyboardEvent("keyup", { bubbles: true, key: " " }))
    })
    expect(onTurn).toHaveBeenLastCalledWith(null)
  })

  it("switches arms to turn the other arm's joints", () => {
    render(joints())
    const select = container.querySelector<HTMLSelectElement>('select[aria-label="Arm to turn"]')!
    act(() => {
      select.value = "left"
      select.dispatchEvent(new Event("change", { bubbles: true }))
    })
    expect(row("left-elbow")).not.toBeNull()
    expect(row("right-elbow")).toBeNull()
  })

  it("blocks a way that stopped and says to turn the other way", () => {
    render(
      joints({
        "right-wrist_3": { blocked: 1, blockedBy: "stop" },
        "right-elbow": { blocked: -1, blockedBy: "stop" },
      })
    )
    expect(button("Turn right wrist 3 plus").disabled).toBe(true)
    expect(button("Turn right wrist 3 minus").disabled).toBe(false)
    expect(row("right-wrist_3")?.textContent).toContain(
      "Stopped against the end stop. Turn the other way."
    )
    expect(button("Turn right elbow minus").disabled).toBe(true)
    expect(row("right-elbow")?.textContent).toContain("Stopped against something.")
  })

  it("says when the wrist is found and how to go on", () => {
    render(joints({ "right-wrist_3": { reading: rad(160), found: true, foundAngle: rad(70) } }))
    expect(row("right-wrist_3")?.textContent).toContain("Found at 70°")
    expect(container.textContent).toContain("Press Stop, then Start to use Jog as usual.")
  })
})
