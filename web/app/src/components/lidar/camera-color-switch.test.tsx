import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { type LidarColorStatus } from "@/lib/lidar"
import { CameraColorSwitch } from "./camera-color-switch"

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

const toggle = () => container.querySelector<HTMLButtonElement>('[aria-label="Camera color"]')!

function render(checked: boolean, status: LidarColorStatus | null, onChange = vi.fn()) {
  act(() =>
    root.render(<CameraColorSwitch checked={checked} onChange={onChange} status={status} />)
  )
  return onChange
}

describe("CameraColorSwitch", () => {
  it("turns camera colors on", () => {
    const onChange = render(false, null)
    expect(toggle().getAttribute("aria-checked")).toBe("false")
    expect(container.textContent).toBe("Camera color")
    act(() => toggle().click())
    expect(onChange).toHaveBeenCalledWith(true)
  })

  it("shows how coloring is going while on", () => {
    render(true, null)
    expect(container.textContent).toContain("Waiting for the overhead camera")
    render(true, { state: "live", message: null })
    expect(container.textContent).toContain("Live")
  })

  it("says why there are no colors", () => {
    const onChange = render(true, {
      state: "unavailable",
      message: "Camera color needs a stereo overhead camera.",
    })
    const line = [...container.querySelectorAll("span")].find((s) =>
      s.textContent?.includes("stereo")
    )!
    expect(line.className).toContain("text-amber-300")
    act(() => toggle().click())
    expect(onChange).toHaveBeenCalledWith(false)
  })
})
