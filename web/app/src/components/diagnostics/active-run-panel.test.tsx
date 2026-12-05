import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it } from "vitest"

import { parsePrompt } from "@/lib/prompt"
import { ActiveRunPanel } from "./diagnostic-actions"
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

describe("parsePrompt", () => {
  it("defaults to Continue", () => {
    expect(parsePrompt("Hold the gripper.")).toEqual({
      text: "Hold the gripper.",
      button: "Continue",
    })
  })

  it("reads a named button", () => {
    expect(parsePrompt("Support both arms. [button: Power-cycle Axol]")).toEqual({
      text: "Support both arms.",
      button: "Power-cycle Axol",
    })
  })
})

describe("ActiveRunPanel", () => {
  let container: HTMLDivElement
  let root: Root

  beforeEach(() => {
    container = document.createElement("div")
    document.body.appendChild(container)
    root = createRoot(container)
  })

  afterEach(() => {
    act(() => root.unmount())
    container.remove()
  })

  it("labels the prompt's button", () => {
    act(() =>
      root.render(
        <ActiveRunPanel
          label="Guided zero"
          since={null}
          lines={[]}
          prompt="Support both arms. [button: Power-cycle Axol]"
          busy={false}
          onContinue={() => {}}
          onStop={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("Support both arms.")
    expect(container.textContent).not.toContain("[button:")
    const buttons = [...container.querySelectorAll("button")].map((b) => b.textContent)
    expect(buttons).toContain("Power-cycle Axol ")
  })

  const LONG =
    "Head camera: 24 of 24 spots. Tilt it toward the camera from 2 more sides. " +
    "Hold it farther out on the robot's right."

  function buttonNamed(name: string): HTMLButtonElement {
    const found = [...container.querySelectorAll("button")].find((b) =>
      b.textContent?.includes(name)
    )
    if (!found) throw new Error(`no ${name} button`)
    return found
  }

  it("shows the latest line in full and the output on demand", () => {
    act(() =>
      root.render(
        <ActiveRunPanel
          label="Calibrate cameras"
          since={null}
          lines={["Found the table.", "INFO:almond_axol.rt.link:ticks", LONG]}
          prompt={null}
          busy={false}
          onContinue={() => {}}
          onStop={() => {}}
        />
      )
    )
    const latest = container.querySelector("p")
    expect(latest?.textContent).toBe(LONG)
    expect(latest?.className).not.toContain("truncate")
    expect(container.textContent).not.toContain("Found the table.")
    act(() => buttonNamed("Show output").click())
    expect(container.textContent).toContain("Found the table.")
    expect(container.textContent).not.toContain("ticks")
    expect(buttonNamed("Stop")).toBeTruthy()
  })

  it("keeps the result up once the run ends", () => {
    let closed = false
    act(() =>
      root.render(
        <ActiveRunPanel
          label="Calibrate cameras"
          since={null}
          lines={["Recording A saved.", "Left wrist camera: 0.4 px. Failed."]}
          prompt={null}
          busy={false}
          outcome="failed"
          onContinue={() => {}}
          onStop={() => {}}
          onClose={() => {
            closed = true
          }}
        />
      )
    )
    expect(container.textContent).toContain("Failed")
    // The output is open, ending with the run's last line.
    expect(container.textContent).toContain("Left wrist camera: 0.4 px. Failed.")
    expect(container.textContent).toContain("Hide output")
    expect([...container.querySelectorAll("button")].some((b) => b.textContent === " Stop")).toBe(
      false
    )
    act(() => buttonNamed("Close").click())
    expect(closed).toBe(true)
  })
})
