import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { type LidarMapStatus, type MapSave } from "@/lib/lidar-map"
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
    expect(send).toHaveBeenCalledWith({ type: "update-map", update: true })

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
})
