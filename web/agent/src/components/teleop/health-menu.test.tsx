// @vitest-environment jsdom
import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it } from "vitest"

import type { JellyBattery, MotorHealth, RobotStatus } from "@/lib/supervisor"
import { HealthMenu } from "./health-menu"

const motor = (patch: Partial<MotorHealth> = {}): MotorHealth => ({
  arm: "left",
  joint: "ELBOW",
  reachable: null,
  status: "OK",
  temperature: 40,
  voltage: 24,
  ...patch,
})

const robot = (motors: MotorHealth[]): RobotStatus => ({
  state: "busy",
  connected: true,
  error: null,
  lastPing: 1,
  motors,
  motorCount: motors.length,
  reachableCount: 0,
})

const battery: JellyBattery = {
  voltage: 26.4,
  percent: 72,
  charging: false,
  underLoad: false,
  ageSeconds: 1,
  live: true,
  source: "bms",
}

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

const render = (props: Partial<Parameters<typeof HealthMenu>[0]> = {}) =>
  act(async () => root.render(<HealthMenu robot={null} jelly={null} battery={null} {...props} />))
const label = () => container.querySelector('[data-testid="health-label"]')?.textContent
const open = () => act(async () => container.querySelector("button")!.click())

describe("HealthMenu", () => {
  it("shows the motors' state and the hottest one on the toolbar", async () => {
    await render({
      robot: robot([motor({ temperature: 38 }), motor({ arm: "right", temperature: 47.2 })]),
    })
    expect(label()).toBe("Motors OK47 °C")
    await open()
    expect(container.textContent).toContain("Left")
    expect(container.textContent).toContain("Right")
    expect(container.textContent).toContain("38 °C")
    expect(container.querySelector('[role="alert"]')).toBeNull()
  })

  it("shows each joint's angle and temperature while Teleop runs", async () => {
    // A run owns the bus: nobody pings the motors, and they still report.
    await render({
      robot: robot([
        motor({ joint: "SHOULDER_1", position: Math.PI / 2, temperature: 41, voltage: 26.4 }),
        motor({ arm: "right", joint: "SHOULDER_1", position: -0.349, temperature: 39 }),
      ]),
    })
    await open()
    const table = container.querySelector('[data-testid="arms-table"]')!
    expect(table.textContent).toContain("Shoulder 1")
    expect(table.textContent).toContain("90°")
    expect(table.textContent).toContain("-20°")
    expect(table.textContent).toContain("41 °C")
    expect(table.textContent).toContain("26.4 V")
    // A working motor needs no state word next to it.
    expect(table.textContent).not.toContain("OK")
    expect(table.textContent).not.toContain("Off")
  })

  it("says what is wrong in the joint's own row", async () => {
    await render({
      robot: robot([
        motor({ joint: "ELBOW", reachable: false, status: null, temperature: null }),
        motor({ arm: "right", joint: "ELBOW", position: 1 }),
      ]),
    })
    await open()
    const table = container.querySelector('[data-testid="arms-table"]')!
    expect(table.textContent).toContain("No reply")
    expect(table.textContent).toContain("57°")
  })

  it("lists each fault first", async () => {
    await render({
      robot: robot([
        motor({ joint: "WRIST_1", status: "OVER_TEMPERATURE", temperature: 81 }),
        motor({ arm: "right" }),
      ]),
    })
    expect(label()).toBe("1 fault")
    await open()
    expect(container.querySelector('[role="alert"]')?.textContent).toBe(
      "Left wrist 1: Motor too hot"
    )
  })

  it("becomes an icon on a narrow toolbar, but keeps the words of a fault or a warning", async () => {
    const classes = () => container.querySelector('[data-testid="health-label"]')!.className
    await render({ robot: robot([motor()]) })
    expect(classes()).toContain("bar-icons:sr-only")
    await render({ robot: null })
    expect(classes()).toContain("bar-icons:sr-only")
    await render({ robot: robot([motor({ temperature: 72 })]) })
    expect(label()).toContain("Motors warm")
    expect(classes()).not.toContain("sr-only")
    await render({ robot: robot([motor({ status: "OVER_TEMPERATURE" })]) })
    expect(label()).toBe("1 fault")
    expect(classes()).not.toContain("sr-only")
  })

  it("says so when no motor has a reading, instead of empty rows", async () => {
    await render({
      robot: robot([motor({ status: null, temperature: null, voltage: null })]),
    })
    expect(label()).toBe("No motor data")
    await open()
    expect(container.querySelector('[data-testid="no-motor-data"]')).not.toBeNull()
    expect(container.textContent).not.toContain("Elbow")
  })

  it("shows the battery where there is one", async () => {
    await render({ robot: robot([motor()]), battery })
    await open()
    expect(container.textContent).toContain("Battery")
    expect(container.textContent).toContain("72%")
    expect(container.textContent).toContain("26.4 V")
  })
})
