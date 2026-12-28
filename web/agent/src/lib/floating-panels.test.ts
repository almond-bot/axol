import { afterEach, describe, expect, it } from "vitest"
import {
  MIN_PANEL_W,
  PANELS_KEY,
  PANEL_MARGIN,
  anyPanelShown,
  defaultPlace,
  dragPanel,
  loadPanelLayout,
  placeOf,
  resizePanel,
  resolvePanel,
  savePanelLayout,
  toggleAllPanels,
  type PanelRect,
} from "./floating-panels"

const VIEW = { width: 1000, height: 600 }
const ASPECT = 1.6

function inside(rect: PanelRect, bounds = VIEW) {
  expect(rect.left).toBeGreaterThanOrEqual(PANEL_MARGIN - 1e-9)
  expect(rect.top).toBeGreaterThanOrEqual(PANEL_MARGIN - 1e-9)
  expect(rect.left + rect.width).toBeLessThanOrEqual(bounds.width - PANEL_MARGIN + 1e-9)
  expect(rect.top + rect.height).toBeLessThanOrEqual(bounds.height - PANEL_MARGIN + 1e-9)
}

describe("panel placement", () => {
  it("round-trips a rect through its stored place", () => {
    const rect = { left: 300, top: 200, width: 240, height: 150 }
    const back = resolvePanel(placeOf(rect, VIEW), VIEW, ASPECT)
    expect(back.left).toBeCloseTo(300)
    expect(back.top).toBeCloseTo(200)
    expect(back.width).toBe(240)
    expect(back.height).toBe(150)
  })

  it("keeps a panel against its edge when the view grows to full screen", () => {
    const right = placeOf(
      { left: 1000 - PANEL_MARGIN - 240, top: 8, width: 240, height: 150 },
      VIEW
    )
    expect(right.fx).toBe(1)
    const big = { width: 1920, height: 1080 }
    const rect = resolvePanel(right, big, ASPECT)
    expect(rect.left + rect.width).toBeCloseTo(big.width - PANEL_MARGIN)
    inside(rect, big)
  })

  it("shrinks a panel that is too big for a smaller view", () => {
    const rect = resolvePanel({ fx: 0.5, fy: 0.5, w: 1200, hidden: false }, VIEW, ASPECT)
    inside(rect)
    expect(rect.width / rect.height).toBeCloseTo(ASPECT)
  })
})

describe("dragging", () => {
  const start = { left: 100, top: 100, width: 240, height: 150 }

  it("moves with the pointer", () => {
    expect(dragPanel(start, 50, -20, VIEW)).toEqual({ ...start, left: 150, top: 80 })
  })

  it("stops at the view's edges", () => {
    const far = dragPanel(start, 5000, 5000, VIEW)
    expect(far.left).toBe(VIEW.width - PANEL_MARGIN - 240)
    expect(far.top).toBe(VIEW.height - PANEL_MARGIN - 150)
    const back = dragPanel(start, -5000, -5000, VIEW)
    expect(back.left).toBe(PANEL_MARGIN)
    expect(back.top).toBe(PANEL_MARGIN)
  })
})

describe("resizing", () => {
  const start = { left: 100, top: 100, width: 240, height: 150 }

  it("grows from the corner and keeps the aspect and the top-left corner", () => {
    const rect = resizePanel(start, 80, 0, VIEW, ASPECT)
    expect(rect).toMatchObject({ left: 100, top: 100, width: 320 })
    expect(rect.height).toBeCloseTo(200)
    // A mostly downward drag follows the height.
    expect(resizePanel(start, 0, 50, VIEW, ASPECT).width).toBeCloseTo(240 + 50 * ASPECT)
  })

  it("never shrinks below the smallest size", () => {
    expect(resizePanel(start, -1000, 0, VIEW, ASPECT).width).toBe(MIN_PANEL_W)
  })

  it("stops at the view's right and bottom edges", () => {
    const rect = resizePanel(start, 5000, 5000, VIEW, ASPECT)
    inside(rect)
    // The bottom edge is the tighter one here.
    expect(rect.top + rect.height).toBeCloseTo(VIEW.height - PANEL_MARGIN)
  })
})

describe("default places", () => {
  it("stacks new panels down the left edge, inside the view", () => {
    const rects = [0, 1, 2].map((i) => resolvePanel(defaultPlace(i, VIEW, ASPECT), VIEW, ASPECT))
    rects.forEach((r) => {
      expect(r.left).toBe(PANEL_MARGIN)
      inside(r)
    })
    expect(rects[1].top).toBeGreaterThan(rects[0].top + rects[0].height - 1e-9)
  })

  it("starts three panels apart in the little a phone's view leaves them", () => {
    for (const view of [
      { width: 344, height: 190 },
      { width: 374, height: 300 },
      { width: 460, height: 280 },
    ]) {
      const rects = [0, 1, 2].map((i) =>
        resolvePanel(defaultPlace(i, view, ASPECT, PANEL_MARGIN), view, ASPECT)
      )
      rects.forEach((r, i) => {
        inside(r, view)
        for (const o of rects.slice(i + 1)) {
          const apart =
            r.left + r.width <= o.left + 1e-6 ||
            o.left + o.width <= r.left + 1e-6 ||
            r.top + r.height <= o.top + 1e-6 ||
            o.top + o.height <= r.top + 1e-6
          expect(apart).toBe(true)
        }
      })
    }
  })
})

describe("persistence and hiding", () => {
  afterEach(() => localStorage.clear())

  it("remembers each panel's place and drops what doesn't parse", () => {
    savePanelLayout({ overhead: { fx: 0.2, fy: 1, w: 300, hidden: false } })
    expect(loadPanelLayout()).toEqual({ overhead: { fx: 0.2, fy: 1, w: 300, hidden: false } })
    localStorage.setItem(
      PANELS_KEY,
      JSON.stringify({ overhead: { fx: 3, fy: -1, w: 200, hidden: true }, left_arm: { fx: "a" } })
    )
    expect(loadPanelLayout()).toEqual({ overhead: { fx: 1, fy: 0, w: 200, hidden: true } })
    localStorage.setItem(PANELS_KEY, "not json")
    expect(loadPanelLayout()).toEqual({})
  })

  it("hides them all, then brings every one back, hidden ones too", () => {
    const place = (_name: string, i: number) => defaultPlace(i, VIEW, ASPECT)
    const names = ["overhead", "left_arm", "right_arm"]
    const start = {
      overhead: { fx: 0, fy: 0, w: 200, hidden: false },
      left_arm: { fx: 0, fy: 1, w: 200, hidden: true },
    }
    expect(anyPanelShown(start, names)).toBe(true)
    const hidden = toggleAllPanels(start, names, place)
    expect(anyPanelShown(hidden, names)).toBe(false)
    expect(hidden.overhead).toMatchObject({ fx: 0, fy: 0, w: 200 })
    const shown = toggleAllPanels(hidden, names, place)
    expect(names.every((n) => shown[n].hidden === false)).toBe(true)
  })
})
