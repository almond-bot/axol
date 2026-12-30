import { act, useEffect } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { type NavController, useNavController } from "@/components/nav/use-nav-controller"
import { type NavCommand, NavReplies, type NavStatus } from "@/lib/nav-protocol"
import { IDLE_NAV } from "@/lib/nav-ui"
import { NavControls } from "./nav-controls"

let container: HTMLDivElement
let root: Root
let ctl: NavController
let replies: NavReplies
let send: ReturnType<typeof vi.fn<(c: NavCommand) => void>>

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  replies = new NavReplies()
  send = vi.fn<(c: NavCommand) => void>()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

function nav(overrides: Partial<NavStatus> = {}): NavStatus {
  return {
    ...IDLE_NAV,
    state: "idle",
    message: "Ready.",
    waypoints: [
      { name: "bench", x: 3, y: 1, yaw: 0 },
      { name: "dock", x: 0, y: 0, yaw: 0 },
    ],
    localization: { state: "ok", match: 0.9 },
    ...overrides,
  }
}

function Harness({ status, onCtl }: { status: NavStatus; onCtl: (c: NavController) => void }) {
  const c = useNavController({ nav: status, send, replies })
  useEffect(() => onCtl(c))
  return <NavControls ctl={c} />
}

async function render(status: NavStatus) {
  await act(async () =>
    root.render(
      <Harness
        status={status}
        onCtl={(c) => {
          ctl = c
        }}
      />
    )
  )
}

const inside = (testId: string | null) =>
  testId ? container.querySelector(`[data-testid="${testId}"]`)! : container

const button = (name: string, testId: string | null = null) =>
  [...inside(testId).querySelectorAll("button")].find((b) => b.textContent === name)

async function click(name: string, testId: string | null = null) {
  const b = button(name, testId)
  if (!b) throw new Error(`No button ${name}`)
  await act(async () => b.click())
}

async function type(label: string, value: string) {
  const input = container.querySelector<HTMLInputElement>(`[aria-label="${label}"]`)!
  await act(async () => {
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!
    set.call(input, value)
    input.dispatchEvent(new Event("input", { bubbles: true }))
  })
}

async function key(init: KeyboardEventInit) {
  await act(async () => window.dispatchEvent(new KeyboardEvent("keydown", init)))
}

const sent = () => send.mock.calls.map((c) => c[0])

/** Answer every preview sent so far with a path of `length` metres. */
async function answerPreviews(length = 3) {
  await act(async () => {
    for (const c of sent()) {
      if (c.type === "nav-preview")
        replies.push({
          type: "nav-preview",
          seq: c.seq,
          ok: true,
          path: [0, 0, length, 0],
          length,
          eta: length * 2,
          message: null,
        })
    }
  })
}

describe("NavControls", () => {
  it("shows a waypoint's path before going there", async () => {
    await render(nav())
    expect(container.textContent).toContain("On the map, 90% match")
    await click("bench", "nav-waypoints")
    expect(sent()).toContainEqual({ type: "nav-preview", seq: 1, target: { waypoint: "bench" } })
    expect(container.textContent).toContain("Planning a path…")
    await answerPreviews(6.3)
    expect(container.textContent).toContain("Path: 6.3 m, about 15 s")
    expect(ctl.layer.previewPath).toEqual([0, 0, 6.3, 0])
    await click("Go", "nav-waypoints")
    expect(sent()).toContainEqual({ type: "nav-goto", targets: [{ waypoint: "bench" }] })
  })

  it("goes to a spot picked on the map only after Go", async () => {
    await render(nav())
    await click("Go here")
    expect(container.textContent).toContain("Click the map where the robot should go.")
    await act(async () => ctl.layer.onPlace({ x: 1, y: 2, yaw: null }, false))
    await act(async () => ctl.layer.onPlace({ x: 1, y: 2, yaw: 0.5 }, true))
    expect(sent()).toEqual([{ type: "nav-preview", seq: 1, target: { x: 1, y: 2, yaw: 0.5 } }])
    expect(button("Go", "nav-spot")!.disabled).toBe(true)
    await answerPreviews()
    await click("Go", "nav-spot")
    expect(sent()).toContainEqual({ type: "nav-goto", targets: [{ x: 1, y: 2, yaw: 0.5 }] })
    expect(ctl.tool).toBe("select")
  })

  it("goes to a spot clicked on the map without pressing Go here", async () => {
    await render(nav())
    expect(container.textContent).toContain("Click the map to drive there.")
    expect(ctl.layer.clickGo).toBe(true)
    await act(async () => ctl.layer.onClickGo(3, 4))
    expect(ctl.tool).toBe("go-here")
    expect(sent()).toEqual([{ type: "nav-preview", seq: 1, target: { x: 3, y: 4 } }])
    await answerPreviews()
    await click("Go", "nav-spot")
    expect(sent()).toContainEqual({ type: "nav-goto", targets: [{ x: 3, y: 4 }] })
    expect(ctl.tool).toBe("select")
  })

  it("adds a waypoint on the map, and Undo takes it back", async () => {
    await render(nav())
    await click("Add waypoint")
    await act(async () => ctl.layer.onPlace({ x: 2, y: 3, yaw: 1 }, true))
    const input = container.querySelector<HTMLInputElement>('[aria-label="New waypoint name"]')!
    expect(input.value).toBe("Waypoint 1")
    await type("New waypoint name", " shelf ")
    await click("Save")
    expect(sent()).toContainEqual({ type: "nav-save-waypoint", name: "shelf", x: 2, y: 3, yaw: 1 })
    expect(container.textContent).toContain("Added shelf.")
    await click("Undo")
    expect(sent()).toContainEqual({ type: "nav-delete-waypoint", name: "shelf" })
    expect(container.querySelector('[data-testid="nav-undo"]')).toBeNull()
  })

  it("saves where the robot is", async () => {
    await render(nav())
    await click("Save position")
    await type("Name for this position", "kitchen")
    await click("Save")
    expect(sent()).toContainEqual({ type: "nav-save-waypoint", name: "kitchen" })
    expect(container.querySelector('[aria-label="Name for this position"]')).toBeNull()
  })

  it("renames, moves and deletes waypoints, with Undo for each", async () => {
    await render(nav())
    await click("bench", "nav-waypoints")
    await type("Waypoint name", "workbench")
    const field = container.querySelector<HTMLInputElement>('[aria-label="Waypoint name"]')!
    await act(async () =>
      field.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }))
    )
    expect(sent()).toContainEqual({
      type: "nav-update-waypoint",
      name: "bench",
      newName: "workbench",
    })
    await key({ key: "z", ctrlKey: true })
    expect(sent()).toContainEqual({
      type: "nav-update-waypoint",
      name: "workbench",
      newName: "bench",
    })

    await act(async () => ctl.layer.onMoveWaypoint("dock", 1, 1, 0.3))
    expect(sent()).toContainEqual({
      type: "nav-update-waypoint",
      name: "dock",
      x: 1,
      y: 1,
      yaw: 0.3,
    })
    await click("Undo")
    expect(sent()).toContainEqual({ type: "nav-update-waypoint", name: "dock", x: 0, y: 0, yaw: 0 })

    await click("Delete", "nav-waypoints")
    expect(sent()).toContainEqual({ type: "nav-delete-waypoint", name: "bench" })
    expect(container.textContent).toContain("Deleted bench.")
    await click("Undo")
    expect(sent()).toContainEqual({ type: "nav-save-waypoint", name: "bench", x: 3, y: 1, yaw: 0 })
  })

  it("builds a route, reorders it, and starts it with Repeat", async () => {
    await render(nav())
    await click("bench", "nav-waypoints")
    await click("Add to route")
    await click("dock", "nav-waypoints")
    await click("Add to route")
    expect(ctl.route).toEqual(["bench", "dock"])
    // The route previews each leg from the stop before it.
    expect(sent()).toContainEqual({
      type: "nav-preview",
      seq: expect.any(Number),
      target: { waypoint: "dock" },
      from: { waypoint: "bench" },
    })
    await answerPreviews(2)
    expect(inside("nav-route").textContent).toContain("Path: 4.0 m")
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[aria-label="Move bench down"]')!.click()
    )
    expect(ctl.route).toEqual(["dock", "bench"])
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[aria-label="Repeat"]')!.click()
    )
    await click("Start route")
    expect(sent()).toContainEqual({
      type: "nav-goto",
      targets: [{ waypoint: "dock" }, { waypoint: "bench" }],
      loop: true,
    })
    await click("Clear route")
    expect(container.querySelector('[data-testid="nav-route"]')).toBeNull()
  })

  it("shows the drive in progress and stops it", async () => {
    await render(
      nav({
        state: "driving",
        goal: "bench",
        remaining: 3.2,
        eta: 7,
        queue: [
          { name: "bench", x: 3, y: 1 },
          { name: "dock", x: 0, y: 0 },
        ],
      })
    )
    expect(container.textContent).toContain("Going to bench")
    expect(container.textContent).toContain("3.2 m left, about 5 s")
    expect(container.textContent).toContain("Stop 1 of 2")
    // The tools are hidden while driving.
    expect(button("Go here")).toBeUndefined()
    await click("Stop", "nav-progress")
    expect(sent()).toContainEqual({ type: "nav-stop" })
  })

  it("offers Retry and Cancel while something is in the way", async () => {
    await render(nav({ state: "blocked", goal: "bench", waited: 6, blockedAt: [1, 0] }))
    expect(container.textContent).toContain("Waiting for 6 s: something is in the way")
    expect(container.textContent).toContain("Marked in red on the map.")
    await click("Retry", "nav-progress")
    expect(sent()).toContainEqual({ type: "nav-retry" })
    await click("Cancel", "nav-progress")
    expect(sent()).toContainEqual({ type: "nav-stop" })
    await render(nav({ state: "failed", message: "Can't reach bench: no way through." }))
    expect(container.textContent).toContain("Can't reach bench: no way through.")
    expect(button("Retry", "nav-progress")).toBeDefined()
  })

  it("says when the robot is lost, with no way to set its position by hand", async () => {
    await render(nav({ localization: { state: "lost", match: null } }))
    expect(container.textContent).toContain("Lost the robot on the map. Still looking…")
    expect(container.textContent).toContain("drive it to another spot on the map")
    expect(button("Go here")!.disabled).toBe(true)
    expect(button("Save position")!.disabled).toBe(true)
    expect(button("Set position")).toBeUndefined()
    expect(ctl.layer.clickGo).toBe(false)
  })

  it("says what to do while it looks for the robot, and nothing once it is found", async () => {
    await render(nav({ localization: { state: "searching", match: 0.4 } }))
    expect(container.textContent).toContain("Finding the robot on the map…")
    expect(container.textContent).toContain("Keep people and carts away from the robot.")
    expect(container.textContent).not.toContain("%")
    expect(button("Go here")!.disabled).toBe(true)
    await render(nav({ localization: { state: "ok", match: 0.95 } }))
    expect(container.textContent).toContain("On the map, 95% match")
    expect(container.textContent).not.toContain("Keep people and carts away")
  })

  it("shows how far the robot got while it moves to find itself", async () => {
    const moving =
      "Still looking: moved 1 time, 0.5 m in all, best match 74%, needs 80%. " +
      "Moving a little to see more."
    await render(
      nav({ localization: { state: "searching", match: null }, finding: true, message: moving })
    )
    expect(container.textContent).toContain(moving)
    expect(container.textContent).not.toContain("Keep people and carts away")
  })

  it("Esc drops the tool and the spot being placed", async () => {
    await render(nav())
    await click("Add waypoint")
    await act(async () => ctl.layer.onPlace({ x: 2, y: 3, yaw: null }, true))
    expect(ctl.naming).toBe(true)
    await key({ key: "Escape" })
    expect(ctl.tool).toBe("select")
    expect(ctl.draft).toBeNull()
    expect(container.querySelector('[aria-label="New waypoint name"]')).toBeNull()
  })

  it("can't send the robot anywhere while it can't drive, and shows errors", async () => {
    await render(
      nav({
        driveBlocker: "Start Teleop to drive to a goal.",
        error: "The robot isn't on the map yet.",
        waypoints: [],
      })
    )
    expect(container.textContent).toContain("Start Teleop to drive to a goal.")
    expect(container.textContent).toContain("No waypoints yet.")
    expect(button("Go here")!.disabled).toBe(true)
    expect(ctl.layer.clickGo).toBe(false)
    expect(container.textContent).not.toContain("Click the map to drive there.")
    expect(container.textContent).toContain("The robot isn't on the map yet.")
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[aria-label="Dismiss"]')!.click()
    )
    expect(container.textContent).not.toContain("The robot isn't on the map yet.")
    await act(async () =>
      replies.push({ type: "nav-error", request: "nav-goto", message: "Pick a clear spot." })
    )
    expect(container.querySelector('[role="alert"]')!.textContent).toContain("Pick a clear spot.")
  })

  it("explains the pink squares only when there are some, and clears them", async () => {
    await render(nav())
    expect(container.textContent).not.toContain("pink squares")
    await render(nav({ obstacles: 3 }))
    expect(container.textContent).toContain(
      "The robot drives around the pink squares. They mark things that aren't on the saved map."
    )
    await click("Clear remembered obstacles")
    expect(sent()).toContainEqual({ type: "nav-clear-obstacles" })
  })

  it("says what changed on the map and undoes it", async () => {
    await render(nav())
    expect(container.querySelector('[data-testid="nav-map-upkeep"]')).toBeNull()
    const upkeep = {
      recording: true,
      pending: { added: 0, removed: 0 },
      last: null,
      busy: false,
      error: null,
    }
    await render(nav({ mapUpkeep: upkeep }))
    expect(container.textContent).toContain("Keeping the map up to date. No changes saved yet.")
    expect(button("Undo map change")).toBeUndefined()
    await render(
      nav({
        mapUpkeep: {
          ...upkeep,
          pending: { added: 4, removed: 0 },
          last: { time: 1_765_000_000, kind: "update", added: 40, removed: 36, canUndo: true },
        },
      })
    )
    const line = container.querySelector('[data-testid="nav-map-upkeep"]')!.textContent
    expect(line).toContain("40 cells added, 36 removed.")
    expect(line).toContain("More changes are saved when the robot is parked.")
    await click("Undo map change")
    expect(sent()).toContainEqual({ type: "nav-undo-map-change" })
  })
})
