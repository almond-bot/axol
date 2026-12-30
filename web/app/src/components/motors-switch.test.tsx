import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { MotorsState } from "@/lib/supervisor"
import { MotorsSwitch } from "./motors-switch"

// Lets React's act() flush updates outside a test renderer.
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root
let container: HTMLDivElement

const motors = (over: Partial<MotorsState> = {}): MotorsState => ({
  on: false,
  changing: null,
  error: null,
  switchable: true,
  ...over,
})

beforeEach(() => {
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

const toggle = () => container.querySelector<HTMLButtonElement>('[role="switch"]')!

describe("MotorsSwitch", () => {
  it("turns the motors on and says they are off until then", () => {
    const onChange = vi.fn()
    act(() => root.render(<MotorsSwitch motors={motors()} onChange={onChange} />))
    expect(toggle().getAttribute("aria-checked")).toBe("false")
    expect(container.textContent).toContain("Turn on Motors to move the arms.")
    act(() => toggle().click())
    expect(onChange).toHaveBeenCalledWith(true)
  })

  it("turns the motors off, and waits while a switch is on its way", () => {
    const onChange = vi.fn()
    act(() => root.render(<MotorsSwitch motors={motors({ on: true })} onChange={onChange} />))
    expect(toggle().getAttribute("aria-checked")).toBe("true")
    act(() => toggle().click())
    expect(onChange).toHaveBeenCalledWith(false)

    act(() =>
      root.render(
        <MotorsSwitch motors={motors({ on: true, changing: "off" })} onChange={onChange} />
      )
    )
    expect(toggle().disabled).toBe(true)
    expect(container.textContent).toContain("The arms move to rest, then the motors turn off.")

    act(() => root.render(<MotorsSwitch motors={motors()} busy onChange={onChange} />))
    expect(toggle().disabled).toBe(true)
  })

  it("shows why the last switch did not happen", () => {
    act(() =>
      root.render(
        <MotorsSwitch
          motors={motors({ on: true, error: "Some arm motors did not turn off." })}
          onChange={() => {}}
        />
      )
    )
    expect(container.querySelector('[role="alert"]')?.textContent).toBe(
      "Some arm motors did not turn off."
    )
  })
})
