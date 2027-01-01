import { act, useRef, useState } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { Feed } from "@/lib/camera-feeds"
import { loadPanelLayout, savePanelLayout, type PanelLayout } from "@/lib/floating-panels"

vi.mock("@/components/camera-feeds", () => ({ FeedVideo: () => <video /> }))

import { CameraPanels } from "./camera-panels"

let container: HTMLDivElement
let root: Root
const VIEW = { width: 1000, height: 600 }

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  localStorage.clear()
  HTMLElement.prototype.setPointerCapture = () => {}
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

// The head camera arrives as a side-by-side stereo track, as on the robot.
const feeds = ["overhead", "left_arm"].map((name): Feed => ({
  name,
  stream: {} as MediaStream,
  leftHalf: name === "overhead",
}))

/** The panels in a view of known size, with the layout kept as the page keeps it. */
function View({ onDown, notices }: { onDown: () => void; notices?: Record<string, string> }) {
  const ref = useRef<HTMLDivElement>(null)
  const [layout, setLayout] = useState<PanelLayout>(loadPanelLayout)
  return (
    <div
      ref={(el) => {
        ref.current = el
        if (el)
          el.getBoundingClientRect = () =>
            ({ ...VIEW, left: 0, top: 0, right: VIEW.width, bottom: VIEW.height }) as DOMRect
      }}
      onPointerDown={onDown}
    >
      <CameraPanels
        feeds={feeds}
        layout={layout}
        onLayout={(next) => {
          setLayout(next)
          savePanelLayout(next)
        }}
        container={ref}
        notices={notices}
      />
    </div>
  )
}

const panel = (name: string) =>
  container.querySelector<HTMLElement>(`[data-testid="camera-panel-${name}"]`)

function pointer(el: Element, type: string, x: number, y: number) {
  el.dispatchEvent(new MouseEvent(type, { bubbles: true, clientX: x, clientY: y, button: 0 }))
}

describe("CameraPanels", () => {
  it("places, drags, resizes and hides a panel, and remembers it", async () => {
    const onDown = vi.fn()
    await act(async () => root.render(<View onDown={onDown} />))
    // Each feed gets a default place down the left edge.
    expect(panel("overhead")).not.toBeNull()
    expect(panel("left_arm")).not.toBeNull()
    expect(panel("overhead")!.style.left).toBe("8px")

    // Drag the head camera far right: it stops at the edge.
    const head = panel("overhead")!
    const width = parseFloat(head.style.width)
    await act(async () => pointer(head, "pointerdown", 50, 80))
    await act(async () => pointer(head, "pointermove", 5050, 80))
    await act(async () => pointer(head, "pointerup", 5050, 80))
    expect(parseFloat(panel("overhead")!.style.left)).toBeCloseTo(VIEW.width - 8 - width)
    expect(loadPanelLayout().overhead.fx).toBe(1)
    // The press never reached the 3D view under the panel.
    expect(onDown).not.toHaveBeenCalled()

    // Resize from the corner: wider, same aspect.
    const grip = container.querySelector('[aria-label="Resize Head camera"]')!
    await act(async () => pointer(grip, "pointerdown", 0, 0))
    await act(async () => pointer(grip, "pointermove", -60, 0))
    await act(async () => pointer(grip, "pointerup", -60, 0))
    expect(loadPanelLayout().overhead.w).toBeCloseTo(width - 60)

    // Hide it: the other panel stays.
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[aria-label="Hide Head camera"]')!.click()
    )
    expect(panel("overhead")).toBeNull()
    expect(panel("left_arm")).not.toBeNull()
    expect(loadPanelLayout().overhead.hidden).toBe(true)

    // A fresh page puts it back where it was, hidden.
    act(() => root.unmount())
    root = createRoot(container)
    await act(async () => root.render(<View onDown={onDown} />))
    expect(panel("overhead")).toBeNull()
    expect(parseFloat(panel("left_arm")!.style.left)).toBe(8)
  })

  it("shows only the left eye of a side-by-side stereo track", async () => {
    await act(async () => root.render(<View onDown={() => {}} />))
    const video = (name: string) =>
      panel(name)!.querySelector<HTMLElement>('[data-testid="camera-panel-video"]')!
    // The double-width track is pinned left, so the panel crops to the left eye.
    expect(video("overhead").className).toContain("justify-start")
    expect(video("left_arm").className).toContain("justify-center")
  })

  it("says over a frozen video that its camera is reconnecting", async () => {
    await act(async () =>
      root.render(<View onDown={() => {}} notices={{ left_arm: "Reconnecting…" }} />)
    )
    const notice = (name: string) =>
      container.querySelector(`[data-testid="camera-panel-notice-${name}"]`)
    expect(notice("left_arm")?.textContent).toBe("Reconnecting…")
    expect(notice("overhead")).toBeNull()
    await act(async () => root.render(<View onDown={() => {}} notices={{}} />))
    expect(notice("left_arm")).toBeNull()
  })
})
