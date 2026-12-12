import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it } from "vitest"

import { useHeldRobot, type HostRobot } from "@/lib/held-robot"

// Lets React's act() flush updates outside a test renderer.
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const parcel: HostRobot = { model: "mobile", gripper: "parallel", jelly: "parcel" }

let root: Root
let container: HTMLDivElement
const probe: { shown: HostRobot | null } = { shown: null }

function Probe({
  robot,
  onRender,
}: {
  robot: HostRobot | null
  onRender: (shown: HostRobot | null) => void
}) {
  onRender(useHeldRobot(robot))
  return null
}

function render(robot: HostRobot | null) {
  act(() => root.render(<Probe robot={robot} onRender={(shown) => (probe.shown = shown)} />))
  return probe.shown
}

beforeEach(() => {
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  probe.shown = null
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

describe("useHeldRobot", () => {
  it("keeps the last robot while the host's settings reload", () => {
    expect(render(null)).toBeNull()
    expect(render(parcel)).toEqual(parcel)
    expect(render(null)).toEqual(parcel)
  })

  it("takes a robot the host now reports", () => {
    render(parcel)
    const standard: HostRobot = { ...parcel, jelly: "standard" }
    render(standard)
    expect(render(null)).toEqual(standard)
  })
})
