import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it } from "vitest"

import { type LidarMapStatus } from "@/lib/lidar-map"
import { MapGuide } from "./map-guide"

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

function status(o: Partial<LidarMapStatus>): LidarMapStatus {
  return {
    source: null,
    updating: false,
    epoch: 1,
    error: null,
    state: "ok",
    points: 0,
    distance: 0,
    full: false,
    canSave: false,
    save: null,
    nav: null,
    ...o,
  }
}

async function render(s: LidarMapStatus | null) {
  await act(async () => root.render(<MapGuide mapStatus={s} />))
  return container.textContent ?? ""
}

describe("MapGuide", () => {
  it("says what to do next with the map", async () => {
    expect(await render(null)).toBe("")
    expect(await render(status({}))).toContain("To drive to places, choose a saved map in Map.")
    expect(await render(status({ points: 500 }))).toContain("then press Save map")
    expect(await render(status({ source: "office", updating: true }))).toContain(
      "Drive slowly past what changed."
    )
    expect(await render(status({ source: "office" }))).toBe("")
  })
})
