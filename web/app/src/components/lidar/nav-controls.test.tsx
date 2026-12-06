import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { type NavStatus } from "@/lib/lidar-map"
import { NavControls } from "./nav-controls"

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

function nav(overrides: Partial<NavStatus> = {}): NavStatus {
  return {
    state: "idle",
    message: "Ready.",
    goal: null,
    remaining: 0,
    path: [],
    waypoints: [
      { name: "bench", x: 3, y: 1, yaw: 0 },
      { name: "dock", x: 0, y: 0, yaw: 0 },
    ],
    obstacles: 0,
    driveBlocker: null,
    error: null,
    ...overrides,
  }
}

const button = (name: string) =>
  [...container.querySelectorAll("button")].find((b) => b.textContent === name)

async function render(
  status: NavStatus,
  {
    picking = false,
    send = vi.fn(),
    onPickingChange = vi.fn(),
    draftGoal = null as { x: number; y: number } | null,
    onStartGoal = vi.fn(),
  } = {}
) {
  await act(async () =>
    root.render(
      <NavControls
        nav={status}
        send={send}
        picking={picking}
        onPickingChange={onPickingChange}
        draftGoal={draftGoal}
        onStartGoal={onStartGoal}
      />
    )
  )
  return { send, onPickingChange, onStartGoal }
}

async function type(label: string, value: string) {
  const input = container.querySelector<HTMLInputElement>(`[aria-label="${label}"]`)!
  await act(async () => {
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!
    set.call(input, value)
    input.dispatchEvent(new Event("input", { bubbles: true }))
  })
}

describe("NavControls", () => {
  it("goes to the chosen waypoint and picks goals on the map", async () => {
    const { send, onPickingChange } = await render(nav())
    expect(container.textContent).toContain("Ready.")
    const select = container.querySelector<HTMLSelectElement>('[aria-label="Waypoint"]')!
    await act(async () => {
      select.value = "dock"
      select.dispatchEvent(new Event("change", { bubbles: true }))
    })
    await act(async () => button("Go")!.click())
    expect(send).toHaveBeenCalledWith({ type: "nav-goto", waypoint: "dock" })
    await act(async () => button("Pick goal")!.click())
    expect(onPickingChange).toHaveBeenLastCalledWith(true)
    // Nothing is driving, so there is nothing to stop.
    expect(button("Stop")!.disabled).toBe(true)
  })

  it("stops a drive and says what the robot is doing", async () => {
    const { send, onPickingChange } = await render(
      nav({ state: "blocked", message: "Something is in the way. Waiting (4 s)." }),
      { picking: true }
    )
    expect(container.textContent).toContain("Something is in the way.")
    expect(container.textContent).toContain("Click the map where the robot should go.")
    await act(async () => button("Stop")!.click())
    expect(send).toHaveBeenCalledWith({ type: "nav-stop" })
    expect(onPickingChange).toHaveBeenCalledWith(false)
  })

  it("waits for Start driving after a goal is picked", async () => {
    const { send, onPickingChange, onStartGoal } = await render(nav(), {
      picking: true,
      draftGoal: { x: 1, y: 2 },
    })
    expect(container.textContent).toContain("Click the map to move the goal.")
    expect(container.textContent).not.toContain("Click the map where the robot should go.")
    // Picking alone sends nothing.
    expect(send).not.toHaveBeenCalled()
    await act(async () => button("Start driving")!.click())
    expect(onStartGoal).toHaveBeenCalledTimes(1)
    await act(async () => button("Cancel")!.click())
    expect(onPickingChange).toHaveBeenLastCalledWith(false)
  })

  it("saves and deletes waypoints", async () => {
    const { send } = await render(nav())
    await act(async () => button("Save position")!.click())
    await type("Waypoint name", " kitchen ")
    await act(async () => button("Save")!.click())
    expect(send).toHaveBeenCalledWith({ type: "nav-save-waypoint", name: "kitchen" })
    expect(container.querySelector('[aria-label="Waypoint name"]')).toBeNull()
    await act(async () => button("Delete")!.click())
    expect(send).toHaveBeenCalledWith({ type: "nav-delete-waypoint", name: "bench" })
  })

  it("can't send the robot anywhere while Jog can't drive", async () => {
    await render(
      nav({
        driveBlocker: "Start Jog to drive to a goal.",
        error: "The robot isn't on the map yet.",
        waypoints: [],
      })
    )
    expect(container.textContent).toContain("Start Jog to drive to a goal.")
    expect(container.textContent).toContain("The robot isn't on the map yet.")
    expect(button("Pick goal")!.disabled).toBe(true)
    expect(button("Go")!.disabled).toBe(true)
    expect(button("Delete")!.disabled).toBe(true)
  })

  it("explains the pink squares only when there are some", async () => {
    await render(nav())
    expect(container.textContent).not.toContain("pink squares")
    await render(nav({ obstacles: 3 }))
    expect(container.textContent).toContain(
      "The robot drives around the pink squares. They mark things that aren't on the saved map."
    )
  })
})
