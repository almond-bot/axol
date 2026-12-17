import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it } from "vitest"

import { SessionSettings } from "./session-settings"

class FakeSocket extends EventTarget {
  readyState = WebSocket.OPEN
  sent: unknown[] = []
  send(text: string) {
    this.sent.push(JSON.parse(text))
  }
  push(msg: object) {
    this.dispatchEvent(new MessageEvent("message", { data: JSON.stringify(msg) }))
  }
}

const reach = {
  key: "position_multiplier",
  label: "Reach",
  type: "number",
  help: "Hand-to-arm scale",
  options: [],
  min: 0.5,
  max: 2,
  step: 0.1,
  unit: "x",
}

let root: Root
let container: HTMLDivElement

describe("SessionSettings", () => {
  beforeEach(() => {
    ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    localStorage.clear()
    container = document.createElement("div")
    document.body.appendChild(container)
    root = createRoot(container)
  })
  afterEach(() => {
    act(() => root.unmount())
    container.remove()
  })

  it("renders nothing without a socket or before the server announces settings", async () => {
    await act(async () => root.render(<SessionSettings socket={null} />))
    expect(container.innerHTML).toBe("")
    const ws = new FakeSocket()
    await act(async () => root.render(<SessionSettings socket={ws as unknown as WebSocket} />))
    expect(container.innerHTML).toBe("")
  })

  it("shows the announced settings and sends changes", async () => {
    const ws = new FakeSocket()
    await act(async () => root.render(<SessionSettings socket={ws as unknown as WebSocket} />))
    await act(async () =>
      ws.push({
        type: "settings",
        value: { schema: [reach], values: { position_multiplier: 1.9 } },
      })
    )
    expect(container.textContent).toContain("Session settings")
    // Folded to its header until opened.
    expect(container.textContent).not.toContain("1.9 x")
    await act(async () => container.querySelector<HTMLButtonElement>("[aria-expanded]")!.click())
    expect(container.textContent).toContain("Reach")
    expect(container.textContent).toContain("1.9 x")

    const up = container.querySelector<HTMLButtonElement>('[aria-label="Reach up"]')!
    await act(async () => up.click())
    expect(ws.sent.at(-1)).toEqual({ type: "set", key: "position_multiplier", value: 2 })

    // At the top of the range the up button is disabled.
    await act(async () =>
      ws.push({ type: "settings", value: { schema: [reach], values: { position_multiplier: 2 } } })
    )
    expect(container.querySelector<HTMLButtonElement>('[aria-label="Reach up"]')!.disabled).toBe(
      true
    )
  })

  it("files settings under group tabs and hides box settings while Box mode is off", async () => {
    const boxMode = {
      ...reach,
      key: "box_mode",
      label: "Box mode",
      type: "boolean",
      group: "Box mode",
    }
    const lead = {
      ...reach,
      key: "box_lead_hand",
      label: "Box lead hand",
      type: "select",
      options: ["right", "left"],
      group: "Box mode",
      requires: "box_mode",
    }
    const haptics = {
      ...reach,
      key: "haptics",
      label: "Haptics",
      type: "boolean",
      group: "Haptics",
    }
    const schema = [boxMode, lead, haptics, reach]
    const ws = new FakeSocket()
    await act(async () => root.render(<SessionSettings socket={ws as unknown as WebSocket} />))
    const announce = (values: object) =>
      act(async () => ws.push({ type: "settings", value: { schema, values } }))
    await announce({
      box_mode: false,
      box_lead_hand: "right",
      haptics: true,
      position_multiplier: 1,
    })
    await act(async () => container.querySelector<HTMLButtonElement>("[aria-expanded]")!.click())

    const tabs = () => [...container.querySelectorAll('[role="tab"]')].map((t) => t.textContent)
    expect(tabs()).toEqual(["Arms", "Haptics", "Box mode"])
    // Arms shows first; other groups' rows stay out of the way.
    expect(container.textContent).toContain("Reach")
    expect(container.textContent).not.toContain("Box lead hand")

    const boxTab = [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
      (t) => t.textContent === "Box mode"
    )!
    await act(async () => boxTab.click())
    expect(container.textContent).toContain("Box mode")
    expect(container.textContent).not.toContain("Box lead hand")

    await announce({
      box_mode: true,
      box_lead_hand: "right",
      haptics: true,
      position_multiplier: 1,
    })
    expect(container.textContent).toContain("Box lead hand")
    expect(container.textContent).not.toContain("Reach")
  })

  it("offers only the settings it is asked to show", async () => {
    const force = { ...reach, key: "gripper_torque", label: "Grip force" }
    const ws = new FakeSocket()
    await act(async () =>
      root.render(
        <SessionSettings
          socket={ws as unknown as WebSocket}
          embedded
          show={(def) => def.key !== "position_multiplier"}
        />
      )
    )
    await act(async () =>
      ws.push({
        type: "settings",
        value: { schema: [reach, force], values: { position_multiplier: 1, gripper_torque: 1 } },
      })
    )
    expect(container.textContent).toContain("Grip force")
    expect(container.textContent).not.toContain("Reach")
  })
})
