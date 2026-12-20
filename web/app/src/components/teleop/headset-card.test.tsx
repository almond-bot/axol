import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { ArmOwner, HeadsetState } from "@/lib/jog"
import { HeadsetCard } from "./headset-card"

const usb = vi.hoisted(() => ({
  state: "none",
  proximity: vi.fn(async () => ({ ok: true })),
}))

vi.mock("@/lib/supervisor", () => ({
  fetchUsbStatus: async () => ({
    installed: true,
    serial: null,
    state: usb.state,
    reverseActive: false,
    ready: false,
  }),
  setQuestProximityDisabled: usb.proximity,
}))
vi.mock("@/components/ui/toast", () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn() }),
}))

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  usb.state = "none"
  usb.proximity.mockClear()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

const headset = (patch: Partial<HeadsetState> = {}): HeadsetState => ({
  connected: true,
  engaged: { left: false, right: false },
  owner: "none",
  poseAgeMs: 20,
  view: "full",
  ...patch,
})

async function render(state: HeadsetState | null, owner: ArmOwner = "none", running = true) {
  await act(async () =>
    root.render(<HeadsetCard headset={state} owner={owner} running={running} />)
  )
}

const text = (id: string) => container.querySelector(`[data-testid="${id}"]`)?.textContent
const button = (name: string) =>
  [...container.querySelectorAll("button")].find((b) => b.textContent?.includes(name))

describe("HeadsetCard", () => {
  it("says what to do before a run and with no headset", async () => {
    await render(null, "none", false)
    expect(text("headset-status")).toBe("Not started")
    expect(text("headset-next")).toBe("Press Start, then drive from this page or the headset.")
    expect(text("owner-left")).toBeUndefined()

    await render(null)
    expect(text("headset-status")).toBe("Not connected")
    expect(text("owner-left")).toBe("Left: Free")
  })

  it("shows the page owning both arms", async () => {
    await render(headset(), "page")
    expect(text("headset-status")).toBe("Connected")
    expect(text("owner-left")).toBe("Left: This page")
    expect(text("owner-right")).toBe("Right: This page")
    expect(text("headset-next")).toBe("To drive the arms, hold both grips.")
  })

  it("shows which arm the headset drives and how to take control back", async () => {
    await render(
      headset({ owner: "headset", engaged: { left: true, right: false }, view: "controllers" }),
      "headset"
    )
    expect(text("headset-status")).toBe("Driving left arm")
    expect(text("owner-left")).toBe("Left: Headset")
    expect(text("owner-right")).toBe("Right: Held by headset")
    expect(text("headset-next")).toBe("To use this page, release both grips.")
  })

  it("opens the off-head help when the headset falls asleep, with Keep awake", async () => {
    usb.state = "device"
    await render(headset())
    expect(button("Keep awake")).toBeUndefined()
    await render(headset({ poseAgeMs: 9000 }))
    expect(text("headset-status")).toBe("Not sending")
    const keep = button("Keep awake")!
    expect(keep.disabled).toBe(false)
    await act(async () => keep.click())
    expect(usb.proximity).toHaveBeenCalledWith(true)
  })

  it("asks for the USB cable before Keep awake can work", async () => {
    await render(headset())
    await act(async () => button("Headset off your head")!.click())
    expect(button("Keep awake")!.disabled).toBe(true)
    expect(container.textContent).toContain("plug the headset into the Host Computer")
  })
})
