import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { type LidarMapStatus, type MapSave } from "@/lib/lidar-map"
import { type NavStatus, type NavTour } from "@/lib/nav-protocol"
import { IDLE_NAV } from "@/lib/nav-ui"
import { MapToolbar } from "./map-toolbar"

let container: HTMLDivElement
let root: Root
let maps: string[]

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  maps = ["office"]
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify({ maps }), { status: 200 }))
  )
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  vi.unstubAllGlobals()
})

function status(save: MapSave | null = null): LidarMapStatus {
  return {
    source: null,
    updating: false,
    epoch: 1,
    error: null,
    state: "mapping",
    points: 5000,
    distance: 3,
    full: false,
    canSave: true,
    save,
    nav: null,
  }
}

const options = () => [...container.querySelectorAll("option")].map((o) => o.textContent ?? "")
const button = (name: string) =>
  [...container.querySelectorAll("button")].find((b) => b.textContent === name)

async function render(mapStatus: LidarMapStatus, send = vi.fn()) {
  await act(async () => root.render(<MapToolbar enabled mapStatus={mapStatus} send={send} />))
  return send
}

describe("MapToolbar", () => {
  it("saves the live map under the name typed", async () => {
    const send = await render(status())
    expect(options()).toEqual(["Live map", "Saved: office"])
    await act(async () => button("Save map")!.click())
    const input = container.querySelector<HTMLInputElement>('[aria-label="Map name"]')!
    await act(async () => {
      const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!
      set.call(input, " lab ")
      input.dispatchEvent(new Event("input", { bubbles: true }))
    })
    await act(async () => button("Save")!.click())
    expect(send).toHaveBeenCalledWith({ type: "save-map", name: "lab", overwrite: false })
  })

  it("lists a map once it is saved, and closes the name form", async () => {
    await render(status())
    await act(async () => button("Save map")!.click())
    expect(container.querySelector('[aria-label="Map name"]')).not.toBeNull()
    maps = ["office", "lab"]
    await render(status({ state: "saved", name: "lab", error: null }))
    expect(options()).toEqual(["Live map", "Saved: office", "Saved: lab"])
    expect(container.querySelector('[aria-label="Map name"]')).toBeNull()
    expect(container.textContent).toContain("Saved as lab.")
  })

  it("offers to replace a map with the same name", async () => {
    await render(status())
    await act(async () => button("Save map")!.click())
    await render(
      status({ state: "exists", name: "office", error: "There is already a map named office." })
    )
    expect(container.textContent).toContain("There is already a map named office.")
    expect(button("Replace it")).toBeDefined()
  })

  it("has no save on a saved map", async () => {
    await render({ ...status(), source: "office", state: "ok", canSave: false })
    expect(button("Save map")).toBeUndefined()
    expect(button("Find robot")).toBeDefined()
  })

  it("updates a saved map and saves it under its own name", async () => {
    const send = await render({ ...status(), source: "office", state: "ok", canSave: false })
    await act(async () => button("Update map")!.click())
    expect(send).toHaveBeenCalledWith({ type: "update-map", update: true, tour: true })

    const updating = { ...status(), source: "office", updating: true, state: "updating" as const }
    await render(updating, send)
    expect(button("Update map")).toBeUndefined()
    expect(button("Start over")).toBeDefined()
    await act(async () => button("Save map")!.click())
    const input = container.querySelector<HTMLInputElement>('[aria-label="Map name"]')!
    expect(input.value).toBe("office")
    expect(container.textContent).toContain("Use the same name to replace the map.")
    await act(async () => button("Save")!.click())
    expect(send).toHaveBeenCalledWith({ type: "save-map", name: "office", overwrite: false })

    await render(
      {
        ...updating,
        save: { state: "exists", name: "office", error: "There is already a map named office." },
      },
      send
    )
    await act(async () => button("Replace it")!.click())
    expect(send).toHaveBeenCalledWith({ type: "save-map", name: "office", overwrite: true })

    // Saved: back on the saved map, which says so.
    await render(
      {
        ...status({ state: "saved", name: "office", error: null }),
        source: "office",
        state: "ok",
        canSave: false,
      },
      send
    )
    expect(container.textContent).toContain("Saved as office.")
    expect(container.textContent).not.toContain("pick it in the map list")
    expect(button("Update map")).toBeDefined()
  })

  it("drops an update", async () => {
    const send = await render({
      ...status(),
      source: "office",
      updating: true,
      state: "updating",
    })
    await act(async () => button("Cancel update")!.click())
    expect(send).toHaveBeenCalledWith({ type: "update-map", update: false })
  })

  describe("the tour of a map being updated", () => {
    const tour = (t: Partial<NavTour>): NavTour => ({
      state: "driving",
      message: "",
      total: 4,
      done: 1,
      skipped: 0,
      next: 1,
      viewpoints: [],
      notes: [],
      coverage: 0.97,
      ...t,
    })
    const updating = (nav: Partial<NavStatus> | null): LidarMapStatus => ({
      ...status(),
      source: "office",
      updating: true,
      state: "updating",
      nav: nav === null ? null : { ...IDLE_NAV, state: "driving", ...nav },
    })
    const panel = () => container.querySelector('[data-testid="map-tour"]')?.textContent ?? ""

    it("shows progress and stops the tour", async () => {
      const send = await render(updating({ tour: tour({}) }))
      expect(panel()).toContain("Touring the map: viewpoint 2 of 4")
      expect(panel()).toContain("1 visited")
      const bar = container.querySelector('[role="progressbar"]')!
      expect(bar.getAttribute("aria-valuenow")).toBe("25")
      await act(async () => button("Stop tour")!.click())
      expect(send).toHaveBeenCalledWith({ type: "nav-tour-stop" })
      // Something in the way: it says so.
      await render(
        updating({
          state: "blocked",
          message: "Something is in the way. Waiting (4 s).",
          tour: tour({ skipped: 1, notes: ["Skipped viewpoint 2: the robot can't reach it."] }),
        }),
        send
      )
      expect(panel()).toContain("Something is in the way. Waiting (4 s).")
      expect(panel()).toContain("Skipped viewpoint 2: the robot can't reach it.")
    })

    it("prompts to save when the tour is done", async () => {
      await render(updating({ tour: tour({ state: "done", done: 3, skipped: 1, next: null }) }))
      expect(panel()).toContain("Tour done. Visited 3 of 4 viewpoints.")
      expect(panel()).toContain("Press Save map to keep the changes.")
      expect(button("Stop tour")).toBeUndefined()
      expect(button("Start tour")).toBeUndefined()
      expect(button("Save map")).toBeDefined()
    })

    it("says why the tour didn't start and offers it again", async () => {
      const send = await render(
        updating({
          tour: tour({ state: "unavailable", message: "Turn on Motors so the robot can drive." }),
        })
      )
      expect(panel()).toContain("The tour didn't start. Turn on Motors so the robot can drive.")
      expect(panel()).toContain("Drive Jelly by hand past what changed, then press Save map.")
      await act(async () => button("Start tour")!.click())
      expect(send).toHaveBeenCalledWith({ type: "nav-tour-start" })

      await render(updating({ tour: tour({ state: "stopped", message: "Tour stopped." }) }), send)
      expect(panel()).toContain("Tour stopped.")
      expect(button("Start tour")).toBeDefined()
      expect(button("Return to start")).toBeUndefined()

      await render(updating({ tour: tour({ state: "waiting" }) }), send)
      expect(panel()).toContain("Finding the robot on the map.")
      expect(button("Stop tour")).toBeDefined()
    })

    it("drives back to the start, and offers it after a stop", async () => {
      const send = await render(updating({ tour: tour({ state: "returning", next: null }) }))
      expect(panel()).toContain("Returning to start")
      expect(button("Stop tour")).toBeDefined()
      await render(
        updating({
          tour: tour({
            state: "stopped",
            message: "Couldn't drive back to the start: no path leads there.",
            canReturn: true,
          }),
        }),
        send
      )
      expect(panel()).toContain("Couldn't drive back to the start")
      await act(async () => button("Return to start")!.click())
      expect(send).toHaveBeenCalledWith({ type: "nav-tour-return" })
    })

    it("warns that a map without a saved route can be toured anywhere", async () => {
      await render(updating({ tour: tour({ onRoute: false }) }))
      expect(panel()).toContain("This map has no saved route")
      await render(updating({ tour: tour({ onRoute: true }) }))
      expect(panel()).not.toContain("This map has no saved route")
    })

    it("offers a tour when none runs, and none on a robot that can't tour", async () => {
      await render(updating({ tour: null }))
      expect(panel()).toContain("Press Start tour")
      expect(button("Start tour")).toBeDefined()
      await render(updating(null))
      expect(container.querySelector('[data-testid="map-tour"]')).toBeNull()
    })
  })

  it("deletes a saved map after the operator confirms", async () => {
    maps = ["office", "lab"]
    const confirm = vi.fn(() => true)
    vi.stubGlobal("confirm", confirm)
    await render(status())
    await act(async () => button("Delete map")!.click())
    const select = container.querySelector<HTMLSelectElement>('[aria-label="Map to delete"]')!
    expect([...select.options].map((o) => o.value)).toEqual(["office", "lab"])
    const fetchMock = vi.fn(
      async () => new Response(JSON.stringify({ maps: ["lab"] }), { status: 200 })
    )
    vi.stubGlobal("fetch", fetchMock)
    await act(async () => button("Delete")!.click())
    expect(confirm).toHaveBeenCalledWith("Delete the map office? This can't be undone.")
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    expect(url).toMatch(/\/api\/lidar\/maps\/office$/)
    expect(init.method).toBe("DELETE")
    expect(options()).toEqual(["Live map", "Saved: lab"])
    expect(container.querySelector('[aria-label="Map to delete"]')).toBeNull()
  })

  it("keeps the map when the operator cancels the confirm", async () => {
    vi.stubGlobal(
      "confirm",
      vi.fn(() => false)
    )
    await render(status())
    await act(async () => button("Delete map")!.click())
    const fetchMock = vi.fn()
    vi.stubGlobal("fetch", fetchMock)
    await act(async () => button("Delete")!.click())
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it("won't offer the map in use and shows why a delete failed", async () => {
    maps = ["office", "lab"]
    vi.stubGlobal(
      "confirm",
      vi.fn(() => true)
    )
    await render({ ...status(), source: "office", state: "ok" })
    await act(async () => button("Delete map")!.click())
    const select = container.querySelector<HTMLSelectElement>('[aria-label="Map to delete"]')!
    expect([...select.options].map((o) => o.value)).toEqual(["lab"])
    expect(container.textContent).toContain("To delete office, choose Live map first.")
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async () =>
          new Response(JSON.stringify({ error: "The robot is using the map lab." }), {
            status: 409,
          })
      )
    )
    await act(async () => button("Delete")!.click())
    expect(container.textContent).toContain("The robot is using the map lab.")
  })

  it("says which saved map the robot was found on", async () => {
    await render({
      ...status(),
      source: "office",
      state: "ok",
      found: { name: "office", match: 0.93 },
    })
    expect(container.textContent).toContain("Found the robot on the saved map office.")
    await render({ ...status(), found: { name: "office", match: 0.93 } })
    expect(container.textContent).not.toContain("Found the robot")
  })
})
